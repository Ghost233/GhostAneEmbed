#include "gemma_mlx_converter.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "json_dom.h"
#include "wemm_weights.h"
#include "gemma_audio_converter.h"
#include "gemma_vision_converter.h"

namespace ghostane {
namespace {

namespace fs = std::filesystem;

bool regular_file(const std::string &path) {
  std::error_code ec;
  return fs::is_regular_file(fs::path(path), ec);
}

bool dir_exists(const std::string &path) {
  std::error_code ec;
  return fs::is_directory(fs::path(path), ec);
}

std::string read_text_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return {};
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

bool fail(std::string *error, const std::string &message) {
  if (error != nullptr) *error = message;
  return false;
}

const std::vector<std::string> &quantizable_modules() {
  static const std::vector<std::string> modules = [] {
    std::vector<std::string> out = {"language_model.embed_tokens", "language_model.embedding_projection",
                                    "language_model.ple.per_layer_model_projection"};
    static const char *kLayerSuffixes[] = {
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "ple_block.per_layer_input_gate",
        "ple_block.per_layer_projection"};
    for (int layer = 0; layer < 24; ++layer) {
      for (const char *suffix : kLayerSuffixes) {
        out.push_back("language_model.layers." + std::to_string(layer) + "." + suffix);
      }
    }
    return out;
  }();
  return modules;
}

bool supported_bits(int bits) { return bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8; }
bool supported_group_size(int group_size) { return group_size == 32 || group_size == 64 || group_size == 128; }

bool json_integer(const Json &object, const char *key, const std::string &context, long long *out, std::string *error) {
  const Json *value = object.find(key);
  if (value == nullptr) {
    return fail(error, context + "." + key + " is missing (expected integer)");
  }
  if (!value->is_number()) {
    return fail(error, context + "." + key + " must be an integer");
  }
  const double number = value->as_number();
  if (!std::isfinite(number) || std::floor(number) != number || number < -9007199254740992.0 ||
      number > 9007199254740992.0) {
    return fail(error, context + "." + key + " must be an integer");
  }
  *out = static_cast<long long>(number);
  return true;
}

// Parses one {group_size, bits, mode[, global_scale]} rule (top-level defaults
// or a per-module override object). mode defaults to "affine" when omitted,
// matching mlx.nn.QuantizedLinear.to_quantized. Supports affine (2/3/4/5/6/8
// bits, group_size 32/64/128), mxfp4 (bits=4, group_size=32), mxfp8 (bits=8,
// group_size=32) and nvfp4 (bits=4, group_size=16, optional global_scale=true
// for a per-module F32 scalar <module>.global_scale tensor).
bool parse_quantization_rule(const Json &object, const std::string &context, bool allow_unknown_extra, int *bits,
                             int *group_size, std::string *mode, bool *global_scale, std::string *error) {
  if (!object.is_object()) return fail(error, context + " must be a JSON object");
  std::string mode_value = "affine";
  if (const Json *mode_field = object.find("mode"); mode_field != nullptr) {
    if (!mode_field->is_string()) {
      return fail(error, context + ".mode must be a string (\"affine\", \"mxfp4\", \"mxfp8\" or \"nvfp4\")");
    }
    mode_value = mode_field->as_string();
  }
  const bool affine_mode = mode_value == "affine";
  const bool mxfp4_mode = mode_value == "mxfp4";
  const bool mxfp8_mode = mode_value == "mxfp8";
  const bool nvfp4_mode = mode_value == "nvfp4";
  if (!affine_mode && !mxfp4_mode && !mxfp8_mode && !nvfp4_mode) {
    return fail(error, "unsupported MLX quantization mode '" + mode_value + "' in " + context +
                           " (supported modes: affine, mxfp4, mxfp8, nvfp4)");
  }
  bool global_scale_value = false;
  if (const Json *global_scale_field = object.find("global_scale"); global_scale_field != nullptr) {
    if (!global_scale_field->is_bool()) {
      return fail(error, context + ".global_scale must be a boolean (true only with mode nvfp4)");
    }
    global_scale_value = global_scale_field->as_bool();
  }
  if (global_scale_value && !nvfp4_mode) {
    return fail(error, context + ".global_scale=true is only supported for MLX nvfp4 mode (mode is '" + mode_value +
                           "')");
  }
  long long bits_value = 0;
  long long group_value = 0;
  if (!json_integer(object, "bits", context, &bits_value, error)) return false;
  if (!json_integer(object, "group_size", context, &group_value, error)) return false;
  if (affine_mode) {
    if (!supported_bits(static_cast<int>(bits_value))) {
      return fail(error, "unsupported MLX affine bits=" + std::to_string(bits_value) + " in " + context +
                             " (supported bits: 2, 3, 4, 5, 6, 8)");
    }
    if (!supported_group_size(static_cast<int>(group_value))) {
      return fail(error, "unsupported MLX affine group_size=" + std::to_string(group_value) + " in " + context +
                             " (supported group_size: 32, 64, 128)");
    }
  } else if (mxfp4_mode) {
    if (bits_value != 4) {
      return fail(error, "unsupported MLX mxfp4 bits=" + std::to_string(bits_value) + " in " + context +
                             " (mxfp4 requires bits=4, got bits=" + std::to_string(bits_value) + ")");
    }
    if (group_value != 32) {
      return fail(error, "unsupported MLX mxfp4 group_size=" + std::to_string(group_value) + " in " + context +
                             " (mxfp4 requires group_size=32, got group_size=" + std::to_string(group_value) + ")");
    }
  } else if (mxfp8_mode) {
    if (bits_value != 8) {
      return fail(error, "unsupported MLX mxfp8 bits=" + std::to_string(bits_value) + " in " + context +
                             " (mxfp8 requires bits=8, got bits=" + std::to_string(bits_value) + ")");
    }
    if (group_value != 32) {
      return fail(error, "unsupported MLX mxfp8 group_size=" + std::to_string(group_value) + " in " + context +
                             " (mxfp8 requires group_size=32, got group_size=" + std::to_string(group_value) + ")");
    }
  } else {
    if (bits_value != 4) {
      return fail(error, "unsupported MLX nvfp4 bits=" + std::to_string(bits_value) + " in " + context +
                             " (nvfp4 requires bits=4, got bits=" + std::to_string(bits_value) + ")");
    }
    if (group_value != 16) {
      return fail(error, "unsupported MLX nvfp4 group_size=" + std::to_string(group_value) + " in " + context +
                             " (nvfp4 requires group_size=16, got group_size=" + std::to_string(group_value) + ")");
    }
  }
  if (!allow_unknown_extra) {
    for (const auto &entry : object.as_object()) {
      if (entry.first != "bits" && entry.first != "group_size" && entry.first != "mode" &&
          entry.first != "global_scale") {
        return fail(error, context + " has unsupported field '" + entry.first +
                               "' (expected bits, group_size, mode, global_scale)");
      }
    }
  }
  *bits = static_cast<int>(bits_value);
  *group_size = static_cast<int>(group_value);
  *mode = mode_value;
  *global_scale = global_scale_value;
  return true;
}

bool vision_namespace_key(const std::string &key) {
  return key.rfind("vision_tower.", 0) == 0 || key.rfind("embed_vision.", 0) == 0;
}

bool audio_namespace_key(const std::string &key) {
  return key.rfind("audio_tower.", 0) == 0 || key.rfind("embed_audio.", 0) == 0;
}

std::vector<std::string> quantizable_media_modules(const std::vector<GemmaVisionTensorSpec> &specs) {
  std::vector<std::string> out;
  for (const GemmaVisionTensorSpec &spec : specs) {
    if (spec.shape.size() != 2) continue;
    static const std::string suffix = ".weight";
    if (spec.name.size() > suffix.size() &&
        spec.name.compare(spec.name.size() - suffix.size(), suffix.size(), suffix) == 0) {
      out.push_back(spec.name.substr(0, spec.name.size() - suffix.size()));
    }
  }
  return out;
}

const std::vector<std::string> &vision_quantizable_modules() {
  static const std::vector<std::string> modules =
      quantizable_media_modules(gemma_vision_required_tensor_specs());
  return modules;
}

const std::vector<std::string> &audio_quantizable_modules() {
  static const std::vector<std::string> modules = [] {
    std::vector<std::string> out;
    for (const GemmaAudioTensorSpec &spec : gemma_audio_required_tensor_specs()) {
      if (spec.shape.size() != 2) continue;
      static const std::string suffix = ".weight";
      if (spec.name.size() > suffix.size() &&
          spec.name.compare(spec.name.size() - suffix.size(), suffix.size(), suffix) == 0) {
        out.push_back(spec.name.substr(0, spec.name.size() - suffix.size()));
      }
    }
    return out;
  }();
  return modules;
}

bool apply_module_override(const std::string &key, const Json &value, const std::string &context,
                           std::vector<GemmaMlxModuleQuantization> *modules, bool *found, std::string *error) {
  *found = false;
  for (GemmaMlxModuleQuantization &entry : *modules) {
    if (entry.module != key) continue;
    *found = true;
    entry.listed = true;
    if (value.is_bool()) {
      if (!value.as_bool()) {
        entry.quantized = false;
        entry.bits = 0;
        entry.group_size = 0;
        entry.global_scale = false;
      }
    } else if (value.is_object()) {
      int bits = 0;
      int group_size = 0;
      std::string mode;
      bool global_scale = false;
      if (!parse_quantization_rule(value, context, false, &bits, &group_size, &mode, &global_scale, error)) {
        return false;
      }
      entry.quantized = true;
      entry.bits = bits;
      entry.group_size = group_size;
      entry.mode = mode;
      entry.global_scale = global_scale;
    } else {
      return fail(error, context + " must be false, true, or an object with group_size, bits and mode");
    }
    return true;
  }
  return true;
}

float float16_bits_to_float(std::uint16_t bits) {
  const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
  const std::uint32_t exponent = (bits >> 10) & 0x1fu;
  const std::uint32_t mantissa = bits & 0x3ffu;
  std::uint32_t out_bits = 0;
  if (exponent == 0) {
    if (mantissa == 0) {
      out_bits = sign;
    } else {
      std::uint32_t m = mantissa;
      int exp = -14;
      while ((m & 0x400u) == 0) {
        m <<= 1;
        --exp;
      }
      m &= 0x3ffu;
      out_bits = sign | (static_cast<std::uint32_t>(exp + 127) << 23) | (m << 13);
    }
  } else if (exponent == 0x1fu) {
    out_bits = sign | 0x7f800000u | (mantissa << 13);
  } else {
    out_bits = sign | ((exponent - 15 + 127) << 23) | (mantissa << 13);
  }
  float value = 0.0f;
  std::memcpy(&value, &out_bits, sizeof(value));
  return value;
}

std::string shape_string(const std::vector<std::int64_t> &shape) {
  std::string out = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i != 0) out += ", ";
    out += std::to_string(shape[i]);
  }
  return out + "]";
}

Json shape_json(const std::vector<std::int64_t> &shape) {
  Json out = Json::array();
  for (const std::int64_t dim : shape) out.push(Json(static_cast<long long>(dim)));
  return out;
}

std::size_t quantization_element_bytes(GemmaMlxFloatEncoding encoding) {
  return encoding == GemmaMlxFloatEncoding::kF32 ? 4 : 2;
}

bool float_encoding_for_dtype(const std::string &dtype, GemmaMlxFloatEncoding *out) {
  if (dtype == "F32") {
    *out = GemmaMlxFloatEncoding::kF32;
  } else if (dtype == "F16") {
    *out = GemmaMlxFloatEncoding::kF16;
  } else if (dtype == "BF16") {
    *out = GemmaMlxFloatEncoding::kBF16;
  } else {
    return false;
  }
  return true;
}

const GemmaMlxModuleQuantization *find_module(const GemmaMlxQuantizationPlan &plan, const std::string &module) {
  const std::vector<GemmaMlxModuleQuantization> *lists[] = {&plan.modules, &plan.vision_tower.modules,
                                                           &plan.audio_tower.modules};
  for (const std::vector<GemmaMlxModuleQuantization> *list : lists) {
    for (const GemmaMlxModuleQuantization &entry : *list) {
      if (entry.module == module) return &entry;
    }
  }
  return nullptr;
}

bool plan_has_mxfp(const GemmaMlxQuantizationPlan &plan) {
  for (const GemmaMlxModuleQuantization &entry : plan.modules) {
    if (entry.quantized && (entry.mode == "mxfp4" || entry.mode == "mxfp8")) return true;
  }
  return false;
}

bool plan_has_nvfp4(const GemmaMlxQuantizationPlan &plan) {
  for (const GemmaMlxModuleQuantization &entry : plan.modules) {
    if (entry.quantized && entry.mode == "nvfp4") return true;
  }
  return false;
}

std::string plan_label(const GemmaMlxQuantizationPlan &plan) {
  if (plan_has_nvfp4(plan)) return "MLX NVFP4";
  return plan_has_mxfp(plan) ? "MLX MXFP" : "MLX affine";
}

std::string module_context(const GemmaMlxModuleQuantization *rule, const std::string &module) {
  const std::string mode = rule != nullptr && !rule->mode.empty() ? rule->mode : "affine";
  return "MLX " + mode + " module '" + module + "'";
}

std::string scheme_key(const GemmaMlxModuleQuantization &entry) {
  if (entry.mode == "affine") {
    return std::to_string(entry.bits) + "bit-g" + std::to_string(entry.group_size);
  }
  return entry.mode + "-g" + std::to_string(entry.group_size);
}

class MlxQuantizedWeightSource final : public GemmaWeightSource {
 public:
  MlxQuantizedWeightSource(const SafetensorsFile &file, const GemmaMlxQuantizationPlan &plan)
      : file_(file), plan_(plan) {}

  bool describe(const std::string &name, const std::vector<std::int64_t> &expected_shape,
                GemmaTensorDescriptor *out, std::string *error) const override {
    const std::string suffix = ".weight";
    std::string module;
    if (name.size() > suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
      module = name.substr(0, name.size() - suffix.size());
    }
    const GemmaMlxModuleQuantization *rule = module.empty() ? nullptr : find_module(plan_, module);
    if (rule != nullptr && rule->quantized) {
      return describe_quantized(*rule, name, expected_shape, out, error);
    }
    return describe_high_precision(rule, module, name, expected_shape, out, error);
  }

  bool read_raw(const std::string &name, const std::vector<std::int64_t> &expected_shape,
                std::vector<std::uint8_t> *bytes, GemmaTensorDescriptor *out,
                std::string *error) const override {
    if (!describe(name, expected_shape, out, error)) return false;
    const std::string suffix = ".weight";
    const std::string module = name.substr(0, name.size() - suffix.size());
    const GemmaMlxModuleQuantization *rule = find_module(plan_, module);
    if (rule == nullptr || !rule->quantized) {
      try {
        const SafetensorsFile::RawTensorView view = file_.raw_view(name);
        bytes->assign(view.data, view.data + view.bytes);
      } catch (const std::exception &e) {
        return fail(error, "cannot read MLX tensor '" + name + "': " + e.what());
      }
      return true;
    }
    const std::int64_t rows = expected_shape[0];
    const std::int64_t cols = expected_shape[1];
    if (rule->mode == "mxfp4" || rule->mode == "mxfp8") {
      try {
        (void)file_.info(module + ".weight");
        (void)file_.info(module + ".scales");
      } catch (const std::exception &e) {
        return fail(error, "cannot read MLX " + rule->mode + " module '" + module + "': " + e.what());
      }
      const SafetensorsFile::RawTensorView weight_view = file_.raw_view(module + ".weight");
      const SafetensorsFile::RawTensorView scales_view = file_.raw_view(module + ".scales");
      std::vector<float> values;
      if (!gemma_mlx_decode_mxfp(module, rule->mode, rule->bits, rule->group_size, rows, cols, weight_view.data,
                                 weight_view.bytes, scales_view.data, scales_view.bytes, &values, error)) {
        return false;
      }
      bytes->resize(values.size() * sizeof(float));
      std::memcpy(bytes->data(), values.data(), bytes->size());
      out->dtype = "F32";
      out->shape = expected_shape;
      return true;
    }
    if (rule->mode == "nvfp4") {
      try {
        (void)file_.info(module + ".weight");
        (void)file_.info(module + ".scales");
        if (rule->global_scale) (void)file_.info(module + ".global_scale");
      } catch (const std::exception &e) {
        return fail(error, "cannot read MLX nvfp4 module '" + module + "': " + e.what());
      }
      const SafetensorsFile::RawTensorView weight_view = file_.raw_view(module + ".weight");
      const SafetensorsFile::RawTensorView scales_view = file_.raw_view(module + ".scales");
      float global_scale_value = 0.0f;
      const float *global_scale = nullptr;
      if (rule->global_scale) {
        const SafetensorsFile::RawTensorView global_scale_view = file_.raw_view(module + ".global_scale");
        if (global_scale_view.bytes != sizeof(float)) {
          return fail(error, "MLX nvfp4 tensor '" + module + ".global_scale' byte size mismatch: expected 4, got " +
                                 std::to_string(global_scale_view.bytes));
        }
        std::memcpy(&global_scale_value, global_scale_view.data, sizeof(float));
        global_scale = &global_scale_value;
      }
      std::vector<float> values;
      if (!gemma_mlx_decode_nvfp4(module, rule->bits, rule->group_size, rows, cols, weight_view.data,
                                  weight_view.bytes, scales_view.data, scales_view.bytes, global_scale, &values,
                                  error)) {
        return false;
      }
      bytes->resize(values.size() * sizeof(float));
      std::memcpy(bytes->data(), values.data(), bytes->size());
      out->dtype = "F32";
      out->shape = expected_shape;
      return true;
    }
    SafetensorInfo weight_info;
    SafetensorInfo scales_info;
    SafetensorInfo biases_info;
    try {
      weight_info = file_.info(module + ".weight");
      scales_info = file_.info(module + ".scales");
      biases_info = file_.info(module + ".biases");
    } catch (const std::exception &e) {
      return fail(error, "cannot read MLX affine module '" + module + "': " + e.what());
    }
    GemmaMlxFloatEncoding encoding = GemmaMlxFloatEncoding::kF32;
    if (!float_encoding_for_dtype(scales_info.dtype, &encoding)) {
      return fail(error, "MLX affine tensor '" + module + ".scales' has dtype '" + scales_info.dtype +
                             "' (expected F32, F16 or BF16)");
    }
    const SafetensorsFile::RawTensorView weight_view = file_.raw_view(module + ".weight");
    const SafetensorsFile::RawTensorView scales_view = file_.raw_view(module + ".scales");
    const SafetensorsFile::RawTensorView biases_view = file_.raw_view(module + ".biases");
    std::vector<float> values;
    if (!gemma_mlx_decode_affine(module, rule->bits, rule->group_size, rows, cols, weight_view.data,
                                 weight_view.bytes, scales_view.data, scales_view.bytes, biases_view.data,
                                 biases_view.bytes, encoding, &values, error)) {
      return false;
    }
    bytes->resize(values.size() * sizeof(float));
    std::memcpy(bytes->data(), values.data(), bytes->size());
    out->dtype = "F32";
    out->shape = expected_shape;
    return true;
  }

 private:
  bool describe_quantized(const GemmaMlxModuleQuantization &rule, const std::string &name,
                          const std::vector<std::int64_t> &expected_shape, GemmaTensorDescriptor *out,
                          std::string *error) const {
    if (rule.mode == "nvfp4") {
      return describe_nvfp4_quantized(rule, name, expected_shape, out, error);
    }
    if (rule.mode != "affine") {
      return describe_mxfp_quantized(rule, name, expected_shape, out, error);
    }
    const std::string &module = rule.module;
    const std::string context = "MLX affine module '" + module + "'";
    const std::string settings = "bits=" + std::to_string(rule.bits) + ", group_size=" +
                                 std::to_string(rule.group_size);
    if (expected_shape.size() != 2) {
      return fail(error, context + " quantized weight '" + name + "' must be 2-D, canonical shape is " +
                             shape_string(expected_shape));
    }
    const std::int64_t rows = expected_shape[0];
    const std::int64_t cols = expected_shape[1];
    if (rows <= 0 || cols <= 0) {
      return fail(error, context + " has invalid canonical shape " + shape_string(expected_shape));
    }
    if (cols % rule.group_size != 0) {
      return fail(error, context + " input dimension " + std::to_string(cols) +
                             " is not divisible by group_size=" + std::to_string(rule.group_size) + " (" + settings +
                             ")");
    }
    if ((cols * rule.bits) % 32 != 0) {
      return fail(error, context + " packed width is not a whole number of U32 words (" + settings + ")");
    }
    const std::int64_t groups = cols / rule.group_size;
    const std::int64_t packed_cols = cols * rule.bits / 32;
    const std::vector<std::int64_t> weight_shape = {rows, packed_cols};
    const std::vector<std::int64_t> stats_shape = {rows, groups};

    auto require = [&](const char *suffix_name, const std::string &tensor_name,
                       const std::vector<std::int64_t> &shape, bool check_dtype) -> const SafetensorInfo * {
      if (!file_.contains(tensor_name)) {
        (void)fail(error, context + " is missing tensor '" + tensor_name + "' (" +
                              std::string(suffix_name) + " required for " + settings + ")");
        return nullptr;
      }
      const SafetensorInfo &info = file_.info(tensor_name);
      if (check_dtype) {
        GemmaMlxFloatEncoding encoding;
        if (!float_encoding_for_dtype(info.dtype, &encoding)) {
          (void)fail(error, "MLX affine tensor '" + tensor_name + "' has dtype '" + info.dtype +
                                "' (expected F32, F16 or BF16)");
          return nullptr;
        }
      } else if (info.dtype != "U32") {
        (void)fail(error, "MLX affine tensor '" + tensor_name + "' has dtype '" + info.dtype +
                              "' (expected U32 packed uint32 for " + settings + ")");
        return nullptr;
      }
      if (info.shape != shape) {
        (void)fail(error, "MLX affine tensor '" + tensor_name + "' has shape " + shape_string(info.shape) +
                              ", expected " + shape_string(shape) + " for " + settings);
        return nullptr;
      }
      return &info;
    };
    const SafetensorInfo *weight = require("packed U32 weight", module + ".weight", weight_shape, false);
    if (weight == nullptr) return false;
    const SafetensorInfo *scales = require("scales", module + ".scales", stats_shape, true);
    if (scales == nullptr) return false;
    const SafetensorInfo *biases = require("biases", module + ".biases", stats_shape, true);
    if (biases == nullptr) return false;
    if (scales->dtype != biases->dtype) {
      return fail(error, "MLX affine tensors '" + module + ".scales' and '" + module + ".biases' have different dtypes '" +
                             scales->dtype + "' and '" + biases->dtype + "'");
    }
    const std::uint64_t expected_weight_bytes = static_cast<std::uint64_t>(rows) * packed_cols * 4ull;
    const std::uint64_t expected_stats_bytes =
        static_cast<std::uint64_t>(rows) * groups * (scales->dtype == "F32" ? 4ull : 2ull);
    if (weight->nbytes != expected_weight_bytes) {
      return fail(error, "MLX affine tensor '" + module + ".weight' byte size " + std::to_string(weight->nbytes) +
                             " does not match expected " + std::to_string(expected_weight_bytes) + " (" + settings + ")");
    }
    if (scales->nbytes != expected_stats_bytes || biases->nbytes != expected_stats_bytes) {
      return fail(error, "MLX affine scales/biases byte size does not match expected " +
                             std::to_string(expected_stats_bytes) + " for module '" + module + "' (" + settings + ")");
    }
    if (file_.contains(module + ".global_scale")) {
      return fail(error, "MLX affine module '" + module + "' has unexpected tensor '" + module +
                             ".global_scale' (global_scale is only supported for nvfp4 mode)");
    }
    out->dtype = "F32";
    out->shape = expected_shape;
    return true;
  }

  bool describe_mxfp_quantized(const GemmaMlxModuleQuantization &rule, const std::string &name,
                               const std::vector<std::int64_t> &expected_shape, GemmaTensorDescriptor *out,
                               std::string *error) const {
    const std::string &module = rule.module;
    const std::string mode = rule.mode;
    const std::string context = "MLX " + mode + " module '" + module + "'";
    const std::string settings = "bits=" + std::to_string(rule.bits) + ", group_size=" +
                                 std::to_string(rule.group_size) + ", UE8M0 shared scale, no biases";
    if (expected_shape.size() != 2) {
      return fail(error, context + " quantized weight '" + name + "' must be 2-D, canonical shape is " +
                             shape_string(expected_shape));
    }
    const std::int64_t rows = expected_shape[0];
    const std::int64_t cols = expected_shape[1];
    if (rows <= 0 || cols <= 0) {
      return fail(error, context + " has invalid canonical shape " + shape_string(expected_shape));
    }
    if (cols % rule.group_size != 0) {
      return fail(error, context + " input dimension " + std::to_string(cols) +
                             " is not divisible by group_size=" + std::to_string(rule.group_size) + " (" + settings +
                             ")");
    }
    if ((cols * rule.bits) % 32 != 0) {
      return fail(error, context + " packed width is not a whole number of U32 words (" + settings + ")");
    }
    const std::int64_t groups = cols / rule.group_size;
    const std::int64_t packed_cols = cols * rule.bits / 32;
    const std::vector<std::int64_t> weight_shape = {rows, packed_cols};
    const std::vector<std::int64_t> scales_shape = {rows, groups};

    auto require = [&](const char *description, const std::string &tensor_name,
                       const std::vector<std::int64_t> &shape, bool is_weight) -> const SafetensorInfo * {
      if (!file_.contains(tensor_name)) {
        (void)fail(error, context + " is missing tensor '" + tensor_name + "' (" +
                              std::string(description) + " required for " + settings + ")");
        return nullptr;
      }
      const SafetensorInfo &info = file_.info(tensor_name);
      if (is_weight) {
        if (info.dtype != "U32") {
          (void)fail(error, "MLX " + mode + " tensor '" + tensor_name + "' has dtype '" + info.dtype +
                                "' (expected U32 packed uint32 for " + settings + ")");
          return nullptr;
        }
      } else if (info.dtype != "U8") {
        (void)fail(error, "MLX " + mode + " tensor '" + tensor_name + "' has dtype '" + info.dtype +
                              "' (expected U8 UE8M0 shared exponent scale bytes for " + settings + ")");
        return nullptr;
      }
      if (info.shape != shape) {
        (void)fail(error, "MLX " + mode + " tensor '" + tensor_name + "' has shape " + shape_string(info.shape) +
                              ", expected " + shape_string(shape) + " for " + settings);
        return nullptr;
      }
      return &info;
    };
    const SafetensorInfo *weight = require("packed U32 weight", module + ".weight", weight_shape, true);
    if (weight == nullptr) return false;
    const SafetensorInfo *scales = require("E8M0 shared-exponent scales", module + ".scales", scales_shape, false);
    if (scales == nullptr) return false;
    if (file_.contains(module + ".biases")) {
      return fail(error, "MLX " + mode + " module '" + module + "' has unexpected tensor '" + module +
                             ".biases' (MXFP modes carry no biases)");
    }
    if (file_.contains(module + ".global_scale")) {
      return fail(error, "MLX " + mode + " module '" + module + "' has unexpected tensor '" + module +
                             ".global_scale' (global_scale is only supported for nvfp4 mode)");
    }
    const std::uint64_t expected_weight_bytes = static_cast<std::uint64_t>(rows) * packed_cols * 4ull;
    const std::uint64_t expected_scales_bytes = static_cast<std::uint64_t>(rows) * groups;
    if (weight->nbytes != expected_weight_bytes) {
      return fail(error, "MLX " + mode + " tensor '" + module + ".weight' byte size " +
                             std::to_string(weight->nbytes) + " does not match expected " +
                             std::to_string(expected_weight_bytes) + " (" + settings + ")");
    }
    if (scales->nbytes != expected_scales_bytes) {
      return fail(error, "MLX " + mode + " tensor '" + module + ".scales' byte size " +
                             std::to_string(scales->nbytes) + " does not match expected " +
                             std::to_string(expected_scales_bytes) + " (" + settings + ")");
    }
    out->dtype = "F32";
    out->shape = expected_shape;
    return true;
  }

  bool describe_nvfp4_quantized(const GemmaMlxModuleQuantization &rule, const std::string &name,
                                const std::vector<std::int64_t> &expected_shape, GemmaTensorDescriptor *out,
                                std::string *error) const {
    const std::string &module = rule.module;
    const std::string context = "MLX nvfp4 module '" + module + "'";
    const std::string settings = "bits=" + std::to_string(rule.bits) + ", group_size=" +
                                 std::to_string(rule.group_size) + ", FP8 E4M3FN group scales, no biases";
    if (expected_shape.size() != 2) {
      return fail(error, context + " quantized weight '" + name + "' must be 2-D, canonical shape is " +
                             shape_string(expected_shape));
    }
    const std::int64_t rows = expected_shape[0];
    const std::int64_t cols = expected_shape[1];
    if (rows <= 0 || cols <= 0) {
      return fail(error, context + " has invalid canonical shape " + shape_string(expected_shape));
    }
    if (cols % rule.group_size != 0) {
      return fail(error, context + " input dimension " + std::to_string(cols) +
                             " is not divisible by group_size=" + std::to_string(rule.group_size) + " (" + settings +
                             ")");
    }
    if ((cols * rule.bits) % 32 != 0) {
      return fail(error, context + " packed width is not a whole number of U32 words (" + settings + ")");
    }
    const std::int64_t groups = cols / rule.group_size;
    const std::int64_t packed_cols = cols * rule.bits / 32;
    const std::vector<std::int64_t> weight_shape = {rows, packed_cols};
    const std::vector<std::int64_t> scales_shape = {rows, groups};

    const std::string weight_name = module + ".weight";
    if (!file_.contains(weight_name)) {
      return fail(error, context + " is missing tensor '" + weight_name +
                             "' (packed U32 weight required for " + settings + ")");
    }
    const SafetensorInfo &weight = file_.info(weight_name);
    if (weight.dtype != "U32") {
      return fail(error, "MLX nvfp4 tensor '" + weight_name + "' has dtype '" + weight.dtype +
                             "' (expected U32 packed uint32 for " + settings + ")");
    }
    if (weight.shape != weight_shape) {
      return fail(error, "MLX nvfp4 tensor '" + weight_name + "' has shape " + shape_string(weight.shape) +
                             ", expected " + shape_string(weight_shape) + " for " + settings);
    }

    const std::string scales_name = module + ".scales";
    if (!file_.contains(scales_name)) {
      return fail(error, context + " is missing tensor '" + scales_name +
                             "' (U8 FP8 E4M3FN group scale bytes required for " + settings + ")");
    }
    const SafetensorInfo &scales = file_.info(scales_name);
    if (scales.dtype != "U8") {
      return fail(error, "MLX nvfp4 tensor '" + scales_name + "' has dtype '" + scales.dtype +
                             "' (expected U8 FP8 E4M3FN group scale bytes for " + settings + ")");
    }
    if (scales.shape != scales_shape) {
      return fail(error, "MLX nvfp4 tensor '" + scales_name + "' has shape " + shape_string(scales.shape) +
                             ", expected " + shape_string(scales_shape) + " for " + settings);
    }

    if (file_.contains(module + ".biases")) {
      return fail(error, "MLX nvfp4 module '" + module + "' has unexpected tensor '" + module +
                             ".biases' (nvfp4 mode carries no biases)");
    }
    const std::string global_scale_name = module + ".global_scale";
    if (rule.global_scale) {
      if (!file_.contains(global_scale_name)) {
        return fail(error, context + " is missing tensor '" + global_scale_name +
                               "' (F32 scalar global_scale required for " + settings + " with global_scale=true)");
      }
      const SafetensorInfo &global_scale = file_.info(global_scale_name);
      if (global_scale.dtype != "F32") {
        return fail(error, "MLX nvfp4 tensor '" + global_scale_name + "' has dtype '" + global_scale.dtype +
                               "' (expected F32 scalar global_scale for " + settings + ")");
      }
      if (!global_scale.shape.empty() || global_scale.nbytes != sizeof(float)) {
        return fail(error, "MLX nvfp4 tensor '" + global_scale_name + "' has shape " +
                               shape_string(global_scale.shape) + " and byte size " +
                               std::to_string(global_scale.nbytes) +
                               ", expected [] scalar F32 (4 bytes) for global_scale (" + settings + ")");
      }
      const SafetensorsFile::RawTensorView view = file_.raw_view(global_scale_name);
      float value = 0.0f;
      std::memcpy(&value, view.data, sizeof(float));
      if (!std::isfinite(value) || value <= 0.0f) {
        char text[32];
        std::snprintf(text, sizeof(text), "%.9g", static_cast<double>(value));
        return fail(error, "MLX nvfp4 tensor '" + global_scale_name +
                               "' must be a finite positive float32 scalar (got " + text + ")");
      }
    } else if (file_.contains(global_scale_name)) {
      return fail(error, "MLX nvfp4 module '" + module + "' has unexpected tensor '" + global_scale_name +
                             "' (config.quantization does not enable global_scale for this module)");
    }

    const std::uint64_t expected_weight_bytes = static_cast<std::uint64_t>(rows) * packed_cols * 4ull;
    const std::uint64_t expected_scales_bytes = static_cast<std::uint64_t>(rows) * groups;
    if (weight.nbytes != expected_weight_bytes) {
      return fail(error, "MLX nvfp4 tensor '" + weight_name + "' byte size " + std::to_string(weight.nbytes) +
                             " does not match expected " + std::to_string(expected_weight_bytes) + " (" + settings +
                             ")");
    }
    if (scales.nbytes != expected_scales_bytes) {
      return fail(error, "MLX nvfp4 tensor '" + scales_name + "' byte size " + std::to_string(scales.nbytes) +
                             " does not match expected " + std::to_string(expected_scales_bytes) + " (" + settings +
                             ")");
    }
    out->dtype = "F32";
    out->shape = expected_shape;
    return true;
  }

  bool describe_high_precision(const GemmaMlxModuleQuantization *rule, const std::string &module,
                               const std::string &name, const std::vector<std::int64_t> &expected_shape,
                               GemmaTensorDescriptor *out, std::string *error) const {
    const std::string label = plan_label(plan_);
    if (rule != nullptr) {
      for (const char *suffix : {".scales", ".biases", ".global_scale"}) {
        const std::string stray = module + suffix;
        if (file_.contains(stray)) {
          return fail(error, module_context(rule, module) +
                                 "' is not quantized by config.quantization but model.safetensors contains tensor '" +
                                 stray + "'");
        }
      }
    }
    if (!file_.contains(name)) {
      return fail(error, label + " model.safetensors is missing tensor '" + name + "'");
    }
    const SafetensorInfo &info = file_.info(name);
    if (info.dtype != "BF16" && info.dtype != "F32" && info.dtype != "F16") {
      if (info.dtype == "U32" && rule != nullptr) {
        return fail(error, label + " tensor '" + name +
                               "' has packed U32 dtype but config.quantization does not enable quantization for module '" +
                               module + "'");
      }
      return fail(error, label + " tensor '" + name + "' has unsupported dtype '" + info.dtype +
                             "' (expected U32 packed weight with config.quantization, or BF16/F32/F16 high-precision weight)");
    }
    if (info.shape != expected_shape) {
      return fail(error, label + " tensor '" + name + "' has shape " + shape_string(info.shape) + ", expected " +
                             shape_string(expected_shape));
    }
    out->dtype = info.dtype;
    out->shape = info.shape;
    return true;
  }

  const SafetensorsFile &file_;
  const GemmaMlxQuantizationPlan &plan_;
};

Json build_source_details(const GemmaMlxQuantizationPlan &plan, const SafetensorsFile &file) {
  const bool has_mxfp = plan_has_mxfp(plan);
  const bool has_nvfp4 = plan_has_nvfp4(plan);
  Json details = Json::object();
  details.set("format", Json(has_nvfp4 ? "mlx-nvfp4" : (has_mxfp ? "mlx-mxfp" : "mlx-affine")));
  details.set("mode", Json(plan.mode));
  details.set("source_dtype", Json(plan.source_dtype));
  Json default_rule = Json::object();
  default_rule.set("bits", Json(plan.default_bits));
  default_rule.set("group_size", Json(plan.default_group_size));
  default_rule.set("mode", Json(plan.mode));
  if (plan.mode == "nvfp4") default_rule.set("global_scale", Json(plan.default_global_scale));
  details.set("default_rule", std::move(default_rule));
  std::map<std::string, int> scheme_counts;
  Json modules = Json::array();
  Json high_precision = Json::array();
  int quantized_count = 0;
  int affine_quantized = 0;
  int mxfp_quantized = 0;
  int nvfp4_quantized = 0;
  int nvfp4_global_scale_modules = 0;
  for (const GemmaMlxModuleQuantization &entry : plan.modules) {
    if (!entry.quantized) {
      Json item = Json::object();
      item.set("module", Json(entry.module));
      item.set("listed_override", Json(entry.listed));
      if (file.contains(entry.module + ".weight")) {
        const SafetensorInfo &info = file.info(entry.module + ".weight");
        item.set("weight_dtype", Json(info.dtype));
        item.set("weight_shape", shape_json(info.shape));
      }
      high_precision.push(std::move(item));
      continue;
    }
    ++quantized_count;
    ++scheme_counts[scheme_key(entry)];
    const bool affine = entry.mode == "affine";
    const bool nvfp4 = entry.mode == "nvfp4";
    if (affine) {
      ++affine_quantized;
    } else if (nvfp4) {
      ++nvfp4_quantized;
      if (entry.global_scale) ++nvfp4_global_scale_modules;
    } else {
      ++mxfp_quantized;
    }
    Json item = Json::object();
    item.set("module", Json(entry.module));
    item.set("bits", Json(entry.bits));
    item.set("group_size", Json(entry.group_size));
    item.set("mode", Json(entry.mode));
    item.set("listed_override", Json(entry.listed));
    const SafetensorInfo &weight = file.info(entry.module + ".weight");
    item.set("weight_dtype", Json(weight.dtype));
    item.set("weight_shape", shape_json(weight.shape));
    const SafetensorInfo &scales = file.info(entry.module + ".scales");
    item.set("scales_dtype", Json(scales.dtype));
    item.set("scales_shape", shape_json(scales.shape));
    if (affine) {
      const SafetensorInfo &biases = file.info(entry.module + ".biases");
      item.set("biases_dtype", Json(biases.dtype));
      item.set("biases_shape", shape_json(biases.shape));
    } else if (nvfp4) {
      item.set("scale_encoding", Json("e4m3fn"));
      item.set("has_biases", Json(false));
      item.set("has_global_scale", Json(entry.global_scale));
      if (entry.global_scale) {
        const SafetensorInfo &global_scale = file.info(entry.module + ".global_scale");
        item.set("global_scale_dtype", Json(global_scale.dtype));
        item.set("global_scale_shape", shape_json(global_scale.shape));
      }
    } else {
      item.set("scale_encoding", Json("ue8m0"));
      item.set("has_biases", Json(false));
    }
    modules.push(std::move(item));
  }
  Json schemes = Json::object();
  for (const auto &entry : scheme_counts) schemes.set(entry.first, Json(entry.second));
  details.set("schemes", std::move(schemes));
  details.set("quantized_modules", Json(quantized_count));
  details.set("affine_quantized_modules", Json(affine_quantized));
  details.set("mxfp_quantized_modules", Json(mxfp_quantized));
  details.set("nvfp4_quantized_modules", Json(nvfp4_quantized));
  details.set("nvfp4_global_scale_modules", Json(nvfp4_global_scale_modules));
  details.set("unquantized_quantizable_modules", Json(static_cast<long long>(high_precision.as_array().size())));
  details.set("canonical_text_tensors", Json(413));
  const long long text_model_tensors =
      413 + 2 * affine_quantized + mxfp_quantized + nvfp4_quantized + nvfp4_global_scale_modules;
  long long media_tensors = 0;
  for (const std::string &name : file.tensor_names()) {
    if (vision_namespace_key(name) || audio_namespace_key(name)) ++media_tensors;
  }
  details.set("text_model_tensors", Json(text_model_tensors));
  details.set("media_tensors", Json(media_tensors));
  details.set("model_tensors", Json(text_model_tensors + media_tensors));
  if (plan.vision_tower.present || plan.audio_tower.present) {
    Json towers = Json::object();
    if (plan.vision_tower.present) {
      Json t = Json::object();
      t.set("source_dtype", Json(plan.vision_tower.source_dtype));
      t.set("quantized_modules", Json(static_cast<long long>(plan.vision_tower.quantized_modules())));
      t.set("high_precision_modules", Json(static_cast<long long>(plan.vision_tower.high_precision_modules())));
      towers.set("vision", std::move(t));
    }
    if (plan.audio_tower.present) {
      Json t = Json::object();
      t.set("source_dtype", Json(plan.audio_tower.source_dtype));
      t.set("quantized_modules", Json(static_cast<long long>(plan.audio_tower.quantized_modules())));
      t.set("high_precision_modules", Json(static_cast<long long>(plan.audio_tower.high_precision_modules())));
      towers.set("audio", std::move(t));
    }
    details.set("towers", std::move(towers));
  }
  details.set("modules", std::move(modules));
  details.set("high_precision_modules", std::move(high_precision));
  const std::string note =
      has_nvfp4
          ? (has_mxfp || affine_quantized > 0
                 ? "NVFP4 weights are decoded on the CPU in FP32 (FP4 E2M1 elements times one FP8 E4M3FN group scale per group_size=16 columns, optionally times an F32 global_scale/(448*6), no biases); MXFP weights use OCP E2M1/E4M3 elements times one UE8M0 shared exponent per group_size=32 columns; affine weights use q*scale+bias; the shared T14/T15 Core ML writer encodes them without linking or invoking Python/MLX"
                 : "NVFP4 weights are decoded on the CPU in FP32 (FP4 E2M1 elements times one FP8 E4M3FN group scale per group_size=16 columns, optionally times an F32 global_scale/(448*6), no biases); the shared T14/T15 Core ML writer encodes them without linking or invoking Python/MLX")
          : (has_mxfp
                 ? "MXFP weights are decoded on the CPU in FP32 (OCP E2M1/E4M3 elements times one UE8M0 shared exponent scale per group_size=32 columns, no biases); affine weights use q*scale+bias; the shared T14/T15 Core ML writer encodes them without linking or invoking Python/MLX"
                 : "dequantized affine weights are decoded on the CPU in FP32 then encoded by the shared T14/T15 Core ML writer; no Python/MLX runtime is linked or invoked");
  details.set("note", Json(note));
  return details;
}

// OCP E2M1: sign bit 3, exponent bits 2..1, mantissa bit 0. All 16 codes
// are finite; code 0x8 is -0.0 and code 0x0 is +0.0.
constexpr float kE2M1Values[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

// OCP E4M3FN: sign bit 7, exponent bits 6..3, mantissa bits 2..0, bias 7,
// no infinities, 0x7F and 0xFF are NaN. Shared by MXFP E4M3 element weights
// and NVFP4 E4M3FN group scales.
const std::array<float, 256> &e4m3fn_values() {
  static const std::array<float, 256> table = [] {
    std::array<float, 256> values{};
    for (int code = 0; code < 256; ++code) {
      const bool negative = (code & 0x80) != 0;
      const int exponent = (code >> 3) & 0x0F;
      const int mantissa = code & 0x07;
      if (exponent == 0x0F && mantissa == 0x07) {
        values[static_cast<std::size_t>(code)] = std::numeric_limits<float>::quiet_NaN();
        continue;
      }
      double magnitude = 0.0;
      if (exponent == 0) {
        magnitude = (static_cast<double>(mantissa) / 8.0) * (1.0 / 64.0);
      } else {
        magnitude = (1.0 + static_cast<double>(mantissa) / 8.0) * std::ldexp(1.0, exponent - 7);
      }
      values[static_cast<std::size_t>(code)] = static_cast<float>(negative ? -magnitude : magnitude);
    }
    return values;
  }();
  return table;
}

bool load_quantization_plan(const std::string &model_dir, Json *config_out, GemmaMlxQuantizationPlan *plan,
                            std::string *error) {
  const std::string config_path = model_dir + "/config.json";
  const std::string text = read_text_file(config_path);
  if (text.empty()) return fail(error, "cannot read '" + config_path + "'");
  Json config;
  try {
    config = Json::parse(text);
  } catch (const JsonError &e) {
    return fail(error, "config.json is not valid JSON: " + std::string(e.what()));
  }
  if (!config.is_object()) return fail(error, "config.json must be a JSON object");
  std::string plan_error;
  if (!gemma_mlx_parse_quantization(config, plan, &plan_error)) return fail(error, plan_error);
  if (config_out != nullptr) *config_out = std::move(config);
  if (error != nullptr) error->clear();
  return true;
}

}  // namespace

std::size_t GemmaMlxQuantizationPlan::quantized_modules() const {
  std::size_t count = 0;
  for (const GemmaMlxModuleQuantization &entry : modules) {
    if (entry.quantized) ++count;
  }
  return count;
}

std::size_t GemmaMlxTowerQuantization::quantized_modules() const {
  std::size_t count = 0;
  for (const GemmaMlxModuleQuantization &entry : modules) {
    if (entry.quantized) ++count;
  }
  return count;
}

bool gemma_mlx_parse_quantization(const Json &config, GemmaMlxQuantizationPlan *out, std::string *error) {
  if (!config.is_object()) return fail(error, "config must be a JSON object");
  const Json *quantization = config.find("quantization");
  const Json *alias = config.find("quantization_config");
  if (quantization != nullptr && alias != nullptr) {
    if (!quantization->is_object() || !alias->is_object()) {
      return fail(error, "config.quantization and config.quantization_config must be JSON objects");
    }
    if (quantization->dump(-1) != alias->dump(-1)) {
      return fail(error, "config.quantization and config.quantization_config disagree");
    }
  }
  if (quantization == nullptr) quantization = alias;
  if (quantization == nullptr) {
    return fail(error, "config.json is missing MLX quantization settings ('quantization' or 'quantization_config' object)");
  }
  if (!quantization->is_object()) return fail(error, "config.quantization must be a JSON object");

  GemmaMlxQuantizationPlan plan;
  if (!parse_quantization_rule(*quantization, "config.quantization", true, &plan.default_bits,
                               &plan.default_group_size, &plan.mode, &plan.default_global_scale, error)) {
    return false;
  }
  for (const std::string &module : quantizable_modules()) {
    GemmaMlxModuleQuantization entry;
    entry.module = module;
    entry.quantized = true;
    entry.bits = plan.default_bits;
    entry.group_size = plan.default_group_size;
    entry.mode = plan.mode;
    entry.global_scale = plan.default_global_scale;
    plan.modules.push_back(std::move(entry));
  }
  auto initialize_tower = [&](GemmaMlxTowerQuantization *tower, const char *name,
                              const std::vector<std::string> &modules) {
    tower->tower = name;
    tower->modules.clear();
    for (const std::string &module : modules) {
      GemmaMlxModuleQuantization entry;
      entry.module = module;
      entry.quantized = true;
      entry.bits = plan.default_bits;
      entry.group_size = plan.default_group_size;
      entry.mode = plan.mode;
      entry.global_scale = plan.default_global_scale;
      tower->modules.push_back(std::move(entry));
    }
  };
  initialize_tower(&plan.vision_tower, "vision", vision_quantizable_modules());
  initialize_tower(&plan.audio_tower, "audio", audio_quantizable_modules());
  for (const auto &item : quantization->as_object()) {
    const std::string &key = item.first;
    if (key == "group_size" || key == "bits" || key == "mode" || key == "global_scale") continue;
    if (key == "quant_method") {
      if (!item.second.is_string() || (item.second.as_string() != "mlx" && item.second.as_string() != "affine")) {
        return fail(error, "config.quantization.quant_method must be \"mlx\" or \"affine\"");
      }
      continue;
    }
    const std::string context = "config.quantization." + key;
    bool found = false;
    if (!apply_module_override(key, item.second, context, &plan.modules, &found, error)) return false;
    if (found) continue;
    if (!apply_module_override(key, item.second, context, &plan.vision_tower.modules, &found, error)) {
      return false;
    }
    if (found) continue;
    if (!apply_module_override(key, item.second, context, &plan.audio_tower.modules, &found, error)) {
      return false;
    }
    if (found) continue;
    if (vision_namespace_key(key)) {
      return fail(error, "unsupported config.quantization module key '" + key +
                             "': not an EmbeddingGemma 2 vision-tower quantizable module");
    }
    if (audio_namespace_key(key)) {
      return fail(error, "unsupported config.quantization module key '" + key +
                             "': not an EmbeddingGemma 2 audio-tower quantizable module");
    }
    return fail(error, "unsupported config.quantization module key '" + key +
                           "': not an EmbeddingGemma 2 text-trunk quantizable module");
  }
  if (plan.quantized_modules() == 0) {
    return fail(error, "config.quantization marks no EmbeddingGemma 2 text-trunk module as quantized");
  }
  std::set<std::tuple<std::string, int, int>> schemes;
  bool any_mxfp = false;
  bool any_nvfp4 = false;
  for (const GemmaMlxModuleQuantization &entry : plan.modules) {
    if (!entry.quantized) continue;
    schemes.insert({entry.mode, entry.bits, entry.group_size});
    if (entry.mode == "mxfp4" || entry.mode == "mxfp8") any_mxfp = true;
    if (entry.mode == "nvfp4") any_nvfp4 = true;
  }
  if (schemes.size() == 1) {
    const auto &scheme = *schemes.begin();
    const std::string &mode = std::get<0>(scheme);
    const int bits = std::get<1>(scheme);
    const int group_size = std::get<2>(scheme);
    if (mode == "affine") {
      plan.source_dtype = "mlx-affine-" + std::to_string(bits) + "bit-g" + std::to_string(group_size);
    } else {
      plan.source_dtype = "mlx-" + mode + "-g" + std::to_string(group_size);
    }
  } else if (any_nvfp4) {
    plan.source_dtype = "mlx-nvfp4-mixed";
  } else {
    plan.source_dtype = any_mxfp ? "mlx-mxfp-mixed" : "mlx-affine-mixed";
  }
  if (out != nullptr) *out = std::move(plan);
  if (error != nullptr) error->clear();
  return true;
}

namespace {

std::string classify_tower_source_dtype(const SafetensorsFile &file, const GemmaMlxTowerQuantization &tower) {
  std::set<std::tuple<std::string, int, int>> schemes;
  bool any_mxfp = false;
  bool any_nvfp4 = false;
  for (const GemmaMlxModuleQuantization &entry : tower.modules) {
    if (!entry.quantized) continue;
    schemes.insert({entry.mode, entry.bits, entry.group_size});
    if (entry.mode == "mxfp4" || entry.mode == "mxfp8") any_mxfp = true;
    if (entry.mode == "nvfp4") any_nvfp4 = true;
  }
  if (!schemes.empty()) {
    if (schemes.size() == 1) {
      const auto &scheme = *schemes.begin();
      const std::string &mode = std::get<0>(scheme);
      const int bits = std::get<1>(scheme);
      const int group_size = std::get<2>(scheme);
      if (mode == "affine") {
        return "mlx-affine-" + std::to_string(bits) + "bit-g" + std::to_string(group_size);
      }
      return "mlx-" + mode + "-g" + std::to_string(group_size);
    }
    if (any_nvfp4) return "mlx-nvfp4-mixed";
    return any_mxfp ? "mlx-mxfp-mixed" : "mlx-affine-mixed";
  }
  std::set<std::string> dtypes;
  for (const GemmaMlxModuleQuantization &entry : tower.modules) {
    const std::string weight = entry.module + ".weight";
    if (!file.contains(weight)) continue;
    const SafetensorInfo &info = file.info(weight);
    if (info.dtype == "BF16" || info.dtype == "F32" || info.dtype == "F16") dtypes.insert(info.dtype);
  }
  if (dtypes.size() == 1) {
    const std::string &dtype = *dtypes.begin();
    if (dtype == "BF16") return "mlx-bf16";
    if (dtype == "F32") return "mlx-f32";
    return "mlx-f16";
  }
  if (dtypes.size() > 1) return "mlx-high-precision-mixed";
  return "unknown";
}

bool resolve_media_tower(const SafetensorsFile &file, const std::vector<std::string> &names,
                         GemmaMlxTowerQuantization *tower, bool vision, std::string *error) {
  auto is_tower_tensor = [&](const std::string &name) {
    if (vision) return vision_namespace_key(name);
    return audio_namespace_key(name);
  };
  tower->present = false;
  tower->high_precision_observed = 0;
  for (const std::string &name : names) {
    if (is_tower_tensor(name)) {
      tower->present = true;
      break;
    }
  }
  if (!tower->present) {
    for (const GemmaMlxModuleQuantization &entry : tower->modules) {
      if (!entry.listed) continue;
      return fail(error, "config.quantization lists " + tower->tower + "-tower module '" + entry.module +
                             "' but model.safetensors contains no " +
                             (vision ? "vision_tower/embed_vision" : "audio_tower/embed_audio") + " tensors");
    }
    for (GemmaMlxModuleQuantization &entry : tower->modules) {
      if (entry.listed) continue;
      entry.quantized = false;
      entry.bits = 0;
      entry.group_size = 0;
      entry.global_scale = false;
    }
    tower->source_dtype.clear();
    return true;
  }
  for (GemmaMlxModuleQuantization &entry : tower->modules) {
    const std::string weight = entry.module + ".weight";
    const bool weight_exists = file.contains(weight);
    if (!entry.listed) {
      if (weight_exists && file.info(weight).dtype == "U32") {
        entry.quantized = true;
      } else {
        entry.quantized = false;
        entry.bits = 0;
        entry.group_size = 0;
        entry.global_scale = false;
      }
    }
    if (weight_exists && !entry.quantized) {
      const std::string &dtype = file.info(weight).dtype;
      if (dtype == "BF16" || dtype == "F32" || dtype == "F16") ++tower->high_precision_observed;
    }
  }
  tower->source_dtype = classify_tower_source_dtype(file, *tower);
  return true;
}

std::size_t shape_elements(const std::vector<std::int64_t> &shape) {
  std::size_t out = 1;
  for (std::int64_t dim : shape) {
    if (dim < 0) return 0;
    out *= static_cast<std::size_t>(dim);
  }
  return out;
}

}  // namespace

bool gemma_mlx_resolve_media_plan(const SafetensorsFile &file, GemmaMlxQuantizationPlan *plan,
                                  std::string *error) {
  if (plan == nullptr) return fail(error, "MLX media plan output is null");
  try {
    const std::vector<std::string> names = file.tensor_names();
    if (!resolve_media_tower(file, names, &plan->vision_tower, true, error)) return false;
    if (!resolve_media_tower(file, names, &plan->audio_tower, false, error)) return false;
    if (error != nullptr) error->clear();
    return true;
  } catch (const std::exception &e) {
    return fail(error, "cannot inspect MLX media tensors: " + std::string(e.what()));
  }
}

bool gemma_mlx_load_media_plan(const std::string &model_dir, Json *config_out,
                               GemmaMlxQuantizationPlan *plan_out, std::string *error) {
  if (plan_out == nullptr) return fail(error, "MLX media plan output is null");
  try {
    Json config;
    GemmaMlxQuantizationPlan plan;
    if (!load_quantization_plan(model_dir, &config, &plan, error)) return false;
    const std::string weights_path = model_dir + "/model.safetensors";
    if (!regular_file(weights_path)) {
      return fail(error, "'" + model_dir + "': MLX source is missing 'model.safetensors'");
    }
    const SafetensorsFile file = SafetensorsFile::open_readonly(weights_path);
    if (!gemma_mlx_resolve_media_plan(file, &plan, error)) return false;
    if (config_out != nullptr) *config_out = std::move(config);
    *plan_out = std::move(plan);
    if (error != nullptr) error->clear();
    return true;
  } catch (const std::exception &e) {
    return fail(error, "cannot load MLX media plan from '" + model_dir + "': " + std::string(e.what()));
  }
}

bool gemma_mlx_describe_tensor(const SafetensorsFile &file, const GemmaMlxQuantizationPlan &plan,
                               const std::string &name, const std::vector<std::int64_t> &expected_shape,
                               std::string *effective_dtype, std::string *error) {
  try {
    const MlxQuantizedWeightSource source(file, plan);
    GemmaTensorDescriptor descriptor;
    if (!source.describe(name, expected_shape, &descriptor, error)) return false;
    if (effective_dtype != nullptr) *effective_dtype = descriptor.dtype;
    if (error != nullptr) error->clear();
    return true;
  } catch (const std::exception &e) {
    return fail(error, "cannot describe MLX tensor '" + name + "': " + std::string(e.what()));
  }
}

bool gemma_mlx_read_tensor_fp32(const SafetensorsFile &file, const GemmaMlxQuantizationPlan &plan,
                                const std::string &name, const std::vector<std::int64_t> &expected_shape,
                                std::vector<float> *values, std::string *error) {
  if (values == nullptr) return fail(error, "MLX tensor read output is null");
  try {
    const std::string suffix = ".weight";
    const bool is_weight = name.size() > suffix.size() &&
                           name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
    const std::string module = is_weight ? name.substr(0, name.size() - suffix.size()) : std::string();
    const GemmaMlxModuleQuantization *rule = is_weight ? find_module(plan, module) : nullptr;
    const std::size_t expected_count = shape_elements(expected_shape);
    if (is_weight) {
      std::string dtype;
      if (!gemma_mlx_describe_tensor(file, plan, name, expected_shape, &dtype, error)) return false;
      if (rule != nullptr && rule->quantized) {
        const MlxQuantizedWeightSource source(file, plan);
        std::vector<std::uint8_t> bytes;
        GemmaTensorDescriptor descriptor;
        if (!source.read_raw(name, expected_shape, &bytes, &descriptor, error)) return false;
        if (descriptor.dtype != "F32" || bytes.size() != expected_count * sizeof(float)) {
          return fail(error, "MLX quantized tensor '" + name + "' produced an unexpected decoded buffer");
        }
        values->resize(expected_count);
        if (expected_count != 0) std::memcpy(values->data(), bytes.data(), bytes.size());
        if (error != nullptr) error->clear();
        return true;
      }
      try {
        *values = file.to_float32(name);
      } catch (const std::exception &e) {
        return fail(error, "cannot decode tensor '" + name + "': " + e.what());
      }
      if (values->size() != expected_count) {
        return fail(error, "tensor '" + name + "' decoded element count mismatch");
      }
      if (error != nullptr) error->clear();
      return true;
    }
    if (!file.contains(name)) {
      return fail(error, "MLX model.safetensors is missing tensor '" + name + "'");
    }
    const SafetensorInfo &info = file.info(name);
    if (info.dtype != "BF16" && info.dtype != "F32" && info.dtype != "F16") {
      return fail(error, "MLX tensor '" + name + "' has unsupported dtype '" + info.dtype +
                             "' (expected BF16, F32 or F16 high-precision tensor)");
    }
    if (info.shape != expected_shape) {
      return fail(error, "MLX tensor '" + name + "' shape mismatch: found " + shape_string(info.shape) +
                             ", expected " + shape_string(expected_shape));
    }
    try {
      *values = file.to_float32(name);
    } catch (const std::exception &e) {
      return fail(error, "cannot decode tensor '" + name + "': " + e.what());
    }
    if (values->size() != expected_count) {
      return fail(error, "tensor '" + name + "' decoded element count mismatch");
    }
    if (error != nullptr) error->clear();
    return true;
  } catch (const std::exception &e) {
    return fail(error, "cannot read MLX tensor '" + name + "': " + std::string(e.what()));
  }
}

bool gemma_mlx_read_tensor_fp16(const SafetensorsFile &file, const GemmaMlxQuantizationPlan &plan,
                                const std::string &name, const std::vector<std::int64_t> &expected_shape,
                                std::vector<std::uint16_t> *bits, GemmaWeightStats *stats, std::string *error) {
  std::vector<float> values;
  if (!gemma_mlx_read_tensor_fp32(file, plan, name, expected_shape, &values, error)) return false;
  const std::string suffix = ".weight";
  const bool is_weight = name.size() > suffix.size() &&
                         name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
  const std::string module = is_weight ? name.substr(0, name.size() - suffix.size()) : std::string();
  const GemmaMlxModuleQuantization *rule = is_weight ? find_module(plan, module) : nullptr;
  std::string source_dtype = "F32";
  if (!(rule != nullptr && rule->quantized)) {
    source_dtype = file.info(name).dtype;
  }
  return encode_gemma_fp16_tensor(name, source_dtype, values, bits, stats, error);
}


bool gemma_mlx_validate_media_quantization_values(const SafetensorsFile &file,
                                                  const GemmaMlxQuantizationPlan &plan, bool vision,
                                                  std::string *error) {
  const GemmaMlxTowerQuantization &tower = vision ? plan.vision_tower : plan.audio_tower;
  try {
    for (const GemmaMlxModuleQuantization &entry : tower.modules) {
      if (!entry.quantized) continue;
      if (entry.mode == "affine") {
        for (const char *suffix : {".scales", ".biases"}) {
          const std::string name = entry.module + suffix;
          if (!file.contains(name)) continue;
          const SafetensorInfo &info = file.info(name);
          const SafetensorsFile::RawTensorView view = file.raw_view(name);
          const std::size_t element_bytes = info.dtype == "F32" ? 4 : 2;
          if (view.bytes % element_bytes != 0) {
            return fail(error, "MLX affine tensor '" + name + "' byte size is not a whole number of elements");
          }
          const std::size_t count = view.bytes / element_bytes;
          for (std::size_t i = 0; i < count; ++i) {
            float value = 0.0f;
            if (info.dtype == "F32") {
              std::memcpy(&value, view.data + i * 4, 4);
            } else if (info.dtype == "BF16") {
              const std::uint16_t bits = static_cast<std::uint16_t>(
                  view.data[i * 2] | (static_cast<std::uint16_t>(view.data[i * 2 + 1]) << 8));
              const std::uint32_t widened = static_cast<std::uint32_t>(bits) << 16;
              std::memcpy(&value, &widened, 4);
            } else {
              const std::uint16_t bits = static_cast<std::uint16_t>(
                  view.data[i * 2] | (static_cast<std::uint16_t>(view.data[i * 2 + 1]) << 8));
              value = float16_bits_to_float(bits);
            }
            if (!std::isfinite(value)) {
              return fail(error, "MLX affine tensor '" + name + "' contains non-finite value(s)");
            }
          }
        }
      } else {
        const std::string name = entry.module + ".scales";
        if (!file.contains(name)) continue;
        const SafetensorsFile::RawTensorView view = file.raw_view(name);
        for (std::size_t i = 0; i < view.bytes; ++i) {
          const std::uint8_t code = view.data[i];
          if (entry.mode == "nvfp4") {
            if (code == 0x7F || code == 0xFF) {
              return fail(error, "MLX nvfp4 tensor '" + name + "' contains invalid E4M3FN NaN scale code 0x" +
                                     (code == 0x7F ? std::string("7F") : std::string("FF")));
            }
          } else if (code == 0xFF) {
            return fail(error,
                        "MLX " + entry.mode + " tensor '" + name + "' contains invalid E8M0 NaN scale code 0xFF");
          }
        }
      }
    }
    if (error != nullptr) error->clear();
    return true;
  } catch (const std::exception &e) {
    return fail(error, "cannot validate MLX media quantization values: " + std::string(e.what()));
  }
}

bool gemma_mlx_decode_affine(const std::string &module, int bits, int group_size, std::int64_t rows,
                             std::int64_t cols, const std::uint8_t *packed_weight,
                             std::size_t packed_weight_bytes, const std::uint8_t *scales,
                             std::size_t scales_bytes, const std::uint8_t *biases,
                             std::size_t biases_bytes, GemmaMlxFloatEncoding float_encoding,
                             std::vector<float> *out, std::string *error) {
  const std::string label = "MLX affine module '" + module + "'";
  if (!supported_bits(bits)) {
    return fail(error, label + " has unsupported bits=" + std::to_string(bits) +
                           " (supported bits: 2, 3, 4, 5, 6, 8)");
  }
  if (!supported_group_size(group_size)) {
    return fail(error, label + " has unsupported group_size=" + std::to_string(group_size) +
                           " (supported group_size: 32, 64, 128)");
  }
  if (rows <= 0 || cols <= 0 || cols % group_size != 0 || (cols * bits) % 32 != 0) {
    return fail(error, label + " has invalid shape [" + std::to_string(rows) + ", " + std::to_string(cols) +
                           "]: cols is not divisible by group_size=" + std::to_string(group_size) + " or packed width is not whole U32 words");
  }
  const std::size_t row_bytes = static_cast<std::size_t>(cols) * static_cast<std::size_t>(bits) / 8u;
  const std::size_t expected_weight_bytes = static_cast<std::size_t>(rows) * row_bytes;
  if (packed_weight_bytes != expected_weight_bytes || packed_weight == nullptr) {
    return fail(error, "MLX affine tensor '" + module + ".weight' packed weight byte size mismatch: expected " +
                           std::to_string(expected_weight_bytes) + ", got " + std::to_string(packed_weight_bytes));
  }
  const std::size_t groups = static_cast<std::size_t>(cols / group_size);
  const std::size_t stats_elements = static_cast<std::size_t>(rows) * groups;
  const std::size_t element_bytes = quantization_element_bytes(float_encoding);
  const std::size_t expected_stats_bytes = stats_elements * element_bytes;
  if (scales_bytes != expected_stats_bytes || scales == nullptr) {
    return fail(error, "MLX affine tensor '" + module + ".scales' byte size mismatch: expected " +
                           std::to_string(expected_stats_bytes) + ", got " + std::to_string(scales_bytes));
  }
  if (biases_bytes != expected_stats_bytes || biases == nullptr) {
    return fail(error, "MLX affine tensor '" + module + ".biases' byte size mismatch: expected " +
                           std::to_string(expected_stats_bytes) + ", got " + std::to_string(biases_bytes));
  }
  auto decode_stats = [&](const std::uint8_t *raw, const char *suffix_name, std::vector<float> *values) -> bool {
    values->resize(stats_elements);
    for (std::size_t i = 0; i < stats_elements; ++i) {
      float value = 0.0f;
      if (float_encoding == GemmaMlxFloatEncoding::kF32) {
        std::uint32_t raw_bits = 0;
        std::memcpy(&raw_bits, raw + i * 4, 4);
        std::memcpy(&value, &raw_bits, 4);
      } else if (float_encoding == GemmaMlxFloatEncoding::kBF16) {
        const std::uint16_t raw_bits = static_cast<std::uint16_t>(raw[i * 2] | (static_cast<std::uint16_t>(raw[i * 2 + 1]) << 8));
        const std::uint32_t widened = static_cast<std::uint32_t>(raw_bits) << 16;
        std::memcpy(&value, &widened, 4);
      } else {
        const std::uint16_t raw_bits = static_cast<std::uint16_t>(raw[i * 2] | (static_cast<std::uint16_t>(raw[i * 2 + 1]) << 8));
        value = float16_bits_to_float(raw_bits);
      }
      if (!std::isfinite(value)) {
        return fail(error, "MLX affine tensor '" + module + suffix_name + "' contains non-finite value(s)");
      }
      (*values)[i] = value;
    }
    return true;
  };
  std::vector<float> scale_values;
  std::vector<float> bias_values;
  if (!decode_stats(scales, ".scales", &scale_values)) return false;
  if (!decode_stats(biases, ".biases", &bias_values)) return false;

  const std::uint32_t mask = bits == 8 ? 0xffu : ((1u << bits) - 1u);
  out->assign(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols), 0.0f);
  for (std::int64_t row = 0; row < rows; ++row) {
    const std::uint8_t *row_data = packed_weight + static_cast<std::size_t>(row) * row_bytes;
    const float *row_scales = scale_values.data() + static_cast<std::size_t>(row) * groups;
    const float *row_biases = bias_values.data() + static_cast<std::size_t>(row) * groups;
    for (std::size_t group = 0; group < groups; ++group) {
      const float scale = row_scales[group];
      const float bias = row_biases[group];
      for (int e = 0; e < group_size; ++e) {
        const std::size_t col = group * static_cast<std::size_t>(group_size) + static_cast<std::size_t>(e);
        const std::size_t bit_position = col * static_cast<std::size_t>(bits);
        const std::size_t byte_index = bit_position >> 3;
        const unsigned bit_offset = static_cast<unsigned>(bit_position & 7u);
        std::uint32_t q = 0;
        if (bit_offset + static_cast<unsigned>(bits) <= 8u) {
          q = (static_cast<std::uint32_t>(row_data[byte_index]) >> bit_offset) & mask;
        } else {
          const std::uint32_t lo = row_data[byte_index];
          const std::uint32_t hi = byte_index + 1 < row_bytes ? row_data[byte_index + 1] : 0u;
          q = ((lo | (hi << 8)) >> bit_offset) & mask;
        }
        (*out)[static_cast<std::size_t>(row) * static_cast<std::size_t>(cols) + col] =
            static_cast<float>(q) * scale + bias;
      }
    }
  }
  if (error != nullptr) error->clear();
  return true;
}

bool gemma_mlx_decode_mxfp(const std::string &module, const std::string &mode, int bits, int group_size,
                           std::int64_t rows, std::int64_t cols, const std::uint8_t *packed_weight,
                           std::size_t packed_weight_bytes, const std::uint8_t *scales,
                           std::size_t scales_bytes, std::vector<float> *out, std::string *error) {
  if (mode != "mxfp4" && mode != "mxfp8") {
    return fail(error, "MLX MXFP module '" + module + "' has unsupported mode '" + mode +
                           "' (supported modes: mxfp4, mxfp8)");
  }
  const bool mxfp4 = mode == "mxfp4";
  const int required_bits = mxfp4 ? 4 : 8;
  if (bits != required_bits) {
    return fail(error, "MLX " + mode + " module '" + module + "' requires bits=" + std::to_string(required_bits) +
                           " (got bits=" + std::to_string(bits) + ")");
  }
  if (group_size != 32) {
    return fail(error, "MLX " + mode + " module '" + module +
                           "' requires group_size=32 (got group_size=" + std::to_string(group_size) + ")");
  }
  if (rows <= 0 || cols <= 0 || cols % 32 != 0) {
    return fail(error, "MLX " + mode + " module '" + module + "' has invalid shape " +
                           shape_string({rows, cols}) + ": input dimension " + std::to_string(cols) +
                           " is not divisible by group_size=32");
  }
  const std::string weight_tensor = module + ".weight";
  const std::string scales_tensor = module + ".scales";
  const std::size_t row_count = static_cast<std::size_t>(rows);
  const std::size_t col_count = static_cast<std::size_t>(cols);
  const std::size_t groups = col_count / 32u;
  const std::size_t row_bytes = mxfp4 ? col_count / 2u : col_count;
  const std::size_t expected_weight_bytes = row_count * row_bytes;
  if (packed_weight == nullptr || packed_weight_bytes != expected_weight_bytes) {
    return fail(error, "MLX " + mode + " tensor '" + weight_tensor + "' packed byte size mismatch: expected " +
                           std::to_string(expected_weight_bytes) + ", got " + std::to_string(packed_weight_bytes));
  }
  const std::size_t scale_elements = row_count * groups;
  if (scales == nullptr || scales_bytes != scale_elements) {
    return fail(error, "MLX " + mode + " tensor '" + scales_tensor + "' byte size mismatch: expected " +
                           std::to_string(scale_elements) + ", got " + std::to_string(scales_bytes));
  }


  auto scale_from_e8m0 = [](std::uint8_t code) -> float {
    // UE8M0 biased exponent: byte s means 2^(s-127) for s in [0,254]. s=0 is
    // float32 subnormal 2^-127 (bits 0x00400000), matching OCP and MLX CPU.
    const std::uint32_t raw_bits = code == 0 ? 0x00400000u : (static_cast<std::uint32_t>(code) << 23);
    float value = 0.0f;
    std::memcpy(&value, &raw_bits, sizeof(value));
    return value;
  };

  out->assign(row_count * col_count, 0.0f);
  for (std::size_t row = 0; row < row_count; ++row) {
    const std::uint8_t *row_weight = packed_weight + row * row_bytes;
    const std::uint8_t *row_scales = scales + row * groups;
    float *row_out = out->data() + row * col_count;
    for (std::size_t group = 0; group < groups; ++group) {
      const std::uint8_t scale_code = row_scales[group];
      if (scale_code == 0xFF) {
        return fail(error, "MLX " + mode + " tensor '" + scales_tensor +
                               "' contains invalid E8M0 NaN scale code 0xFF at row " + std::to_string(row) +
                               " group " + std::to_string(group));
      }
      const float scale = scale_from_e8m0(scale_code);
      for (std::size_t within = 0; within < 32u; ++within) {
        const std::size_t col = group * 32u + within;
        unsigned code = 0;
        float element = 0.0f;
        if (mxfp4) {
          const std::uint8_t packed = row_weight[col / 2u];
          code = (col % 2u == 0) ? (packed & 0x0Fu) : (packed >> 4);
          element = kE2M1Values[code];
        } else {
          code = row_weight[col];
          if (code == 0x7F || code == 0xFF) {
            char code_text[8];
            std::snprintf(code_text, sizeof(code_text), "0x%02X", code);
            return fail(error, "MLX " + mode + " tensor '" + weight_tensor +
                                   "' contains invalid E4M3 NaN code " + code_text + " at row " +
                                   std::to_string(row) + " col " + std::to_string(col));
          }
          element = e4m3fn_values()[code];
        }
        const float value = element * scale;
        if (!std::isfinite(value)) {
          char code_text[8];
          char scale_text[8];
          std::snprintf(code_text, sizeof(code_text), "0x%02X", code);
          std::snprintf(scale_text, sizeof(scale_text), "0x%02X", static_cast<unsigned>(scale_code));
          return fail(error, "MLX " + mode + " tensor '" + weight_tensor +
                                 "' decodes to non-finite float32 at row " + std::to_string(row) + " col " +
                                 std::to_string(col) + " (element code " + code_text + ", E8M0 scale " +
                                 scale_text + ")");
        }
        row_out[col] = value;
      }
    }
  }
  if (error != nullptr) error->clear();
  return true;
}

bool gemma_mlx_decode_nvfp4(const std::string &module, int bits, int group_size, std::int64_t rows,
                            std::int64_t cols, const std::uint8_t *packed_weight,
                            std::size_t packed_weight_bytes, const std::uint8_t *scales,
                            std::size_t scales_bytes, const float *global_scale,
                            std::vector<float> *out, std::string *error) {
  if (bits != 4) {
    return fail(error, "MLX nvfp4 module '" + module + "' requires bits=4 (got bits=" + std::to_string(bits) + ")");
  }
  if (group_size != 16) {
    return fail(error, "MLX nvfp4 module '" + module + "' requires group_size=16 (got group_size=" +
                           std::to_string(group_size) + ")");
  }
  if (rows <= 0 || cols <= 0 || cols % 16 != 0) {
    return fail(error, "MLX nvfp4 module '" + module + "' has invalid shape " + shape_string({rows, cols}) +
                           ": input dimension " + std::to_string(cols) +
                           " is not divisible by group_size=16");
  }
  const std::string weight_tensor = module + ".weight";
  const std::string scales_tensor = module + ".scales";
  const std::size_t row_count = static_cast<std::size_t>(rows);
  const std::size_t col_count = static_cast<std::size_t>(cols);
  const std::size_t groups = col_count / 16u;
  const std::size_t row_bytes = col_count / 2u;
  const std::size_t expected_weight_bytes = row_count * row_bytes;
  if (packed_weight == nullptr || packed_weight_bytes != expected_weight_bytes) {
    return fail(error, "MLX nvfp4 tensor '" + weight_tensor + "' packed byte size mismatch: expected " +
                           std::to_string(expected_weight_bytes) + ", got " +
                           std::to_string(packed_weight_bytes));
  }
  const std::size_t scale_elements = row_count * groups;
  if (scales == nullptr || scales_bytes != scale_elements) {
    return fail(error, "MLX nvfp4 tensor '" + scales_tensor + "' byte size mismatch: expected " +
                           std::to_string(scale_elements) + ", got " + std::to_string(scales_bytes));
  }
  double global_factor = 1.0;
  if (global_scale != nullptr) {
    const float value = *global_scale;
    if (!std::isfinite(value) || value <= 0.0f) {
      char text[32];
      std::snprintf(text, sizeof(text), "%.9g", static_cast<double>(value));
      return fail(error, "MLX nvfp4 tensor '" + module + ".global_scale' must be a finite positive float32 scalar (got " +
                             text + ")");
    }
    // MLX NVFP4 global_scale convention (mlx-lm quantize_model/global_scale):
    // the per-tensor amax scales the FP8 E4M3FN group scales relative to
    // F8E4M3_MAX (448) * F4E2M1_MAX (6).
    global_factor = static_cast<double>(value) / (448.0 * 6.0);
  }


  out->assign(row_count * col_count, 0.0f);
  for (std::size_t row = 0; row < row_count; ++row) {
    const std::uint8_t *row_weight = packed_weight + row * row_bytes;
    const std::uint8_t *row_scales = scales + row * groups;
    float *row_out = out->data() + row * col_count;
    for (std::size_t group = 0; group < groups; ++group) {
      const std::uint8_t scale_code = row_scales[group];
      if (scale_code == 0x7F || scale_code == 0xFF) {
        char code_text[8];
        std::snprintf(code_text, sizeof(code_text), "0x%02X", static_cast<unsigned>(scale_code));
        return fail(error, "MLX nvfp4 tensor '" + scales_tensor + "' contains invalid E4M3FN NaN scale code " +
                               code_text + " at row " + std::to_string(row) + " group " + std::to_string(group));
      }
      const double scale = static_cast<double>(e4m3fn_values()[scale_code]);
      for (std::size_t within = 0; within < 16u; ++within) {
        const std::size_t col = group * 16u + within;
        const std::uint8_t packed = row_weight[col / 2u];
        const unsigned code = (col % 2u == 0) ? (packed & 0x0Fu) : (packed >> 4);
        const double value = static_cast<double>(kE2M1Values[code]) * scale * global_factor;
        const float decoded = static_cast<float>(value);
        if (!std::isfinite(decoded)) {
          char code_text[8];
          char scale_text[8];
          std::snprintf(code_text, sizeof(code_text), "0x%02X", code);
          std::snprintf(scale_text, sizeof(scale_text), "0x%02X", static_cast<unsigned>(scale_code));
          return fail(error, "MLX nvfp4 tensor '" + weight_tensor +
                                 "' decodes to non-finite float32 at row " + std::to_string(row) + " col " +
                                 std::to_string(col) + " (element code " + code_text + ", E4M3FN scale " +
                                 scale_text + (global_scale != nullptr ? ", with global_scale" : "") + ")");
        }
        row_out[col] = decoded;
      }
    }
  }
  if (error != nullptr) error->clear();
  return true;
}

bool looks_like_gemma_mlx_directory(const std::string &model_dir) {
  if (!dir_exists(model_dir)) return false;
  if (dir_exists(model_dir + "/EmbeddingGemma2Text.mlpackage")) return false;
  const std::string config_path = model_dir + "/config.json";
  if (!regular_file(config_path)) return false;
  Json config;
  try {
    config = Json::parse(read_text_file(config_path));
  } catch (const std::exception &) {
    return false;
  }
  if (!config.is_object()) return false;
  const Json *quantization = config.find("quantization");
  const Json *alias = config.find("quantization_config");
  const bool has_quantization = (quantization != nullptr && quantization->is_object()) ||
                                (alias != nullptr && alias->is_object());
  if (!has_quantization) return false;
  if (const Json *model_type = config.find("model_type"); model_type != nullptr && model_type->is_string()) {
    const std::string &value = model_type->as_string();
    if (value == "embedding_gemma2" || value == "embeddinggemma2") return true;
  }
  if (const Json *architectures = config.find("architectures"); architectures != nullptr && architectures->is_array()) {
    for (const Json &item : architectures->as_array()) {
      if (item.is_string() && item.as_string() == "EmbeddingGemma2Model") return true;
    }
  }
  return false;
}

bool validate_gemma_mlx_directory(const std::string &model_dir, std::string *error) {
  if (!dir_exists(model_dir)) return fail(error, "'" + model_dir + "' is not a directory");
  if (!regular_file(model_dir + "/config.json")) {
    return fail(error, "'" + model_dir + "': MLX quantized source is missing 'config.json'");
  }
  Json config;
  GemmaMlxQuantizationPlan plan;
  std::string plan_error;
  if (!load_quantization_plan(model_dir, &config, &plan, &plan_error)) {
    return fail(error, "'" + model_dir + "': " + plan_error);
  }
  const std::string label = plan_label(plan);
  for (const char *name : {"model.safetensors", "tokenizer.json"}) {
    if (!regular_file(model_dir + "/" + name)) {
      return fail(error, "'" + model_dir + "': " + label + " source is missing '" + std::string(name) + "'");
    }
  }
  try {
    const SafetensorsFile file = SafetensorsFile::open_readonly(model_dir + "/model.safetensors");
    const MlxQuantizedWeightSource source(file, plan);
    std::string validation_error;
    if (!validate_gemma_weight_source(config, source, &validation_error)) {
      return fail(error, "'" + model_dir + "/model.safetensors': " + validation_error);
    }
    GemmaMlxQuantizationPlan resolved_plan = plan;
    std::string media_plan_error;
    if (!gemma_mlx_resolve_media_plan(file, &resolved_plan, &media_plan_error)) {
      return fail(error, "'" + model_dir + "': " + media_plan_error);
    }
    if (resolved_plan.vision_tower.present) {
      std::string vision_error;
      if (!validate_gemma_vision_mlx_source(model_dir, resolved_plan, &vision_error)) {
        return fail(error, "'" + model_dir + "': " + vision_error);
      }
    }
    if (resolved_plan.audio_tower.present) {
      std::string audio_error;
      if (!validate_gemma_audio_mlx_source(model_dir, resolved_plan, &audio_error)) {
        return fail(error, "'" + model_dir + "': " + audio_error);
      }
    }
  } catch (const std::exception &e) {
    return fail(error, "'" + model_dir + "/model.safetensors': " + e.what());
  }
  if (error != nullptr) error->clear();
  return true;
}

bool gemma_mlx_source_dtype(const std::string &model_dir, std::string *source_dtype, std::string *error) {
  GemmaMlxQuantizationPlan plan;
  std::string plan_error;
  if (!load_quantization_plan(model_dir, nullptr, &plan, &plan_error)) {
    return fail(error, "'" + model_dir + "': " + plan_error);
  }
  if (source_dtype != nullptr) *source_dtype = plan.source_dtype;
  if (error != nullptr) error->clear();
  return true;
}

bool generate_gemma_mlx_coreml_package(const std::string &model_dir, const std::string &output_dir,
                                      const CoreMlSourceFingerprint *source_fingerprint,
                                      GemmaPackageReport *report, std::string *error) {
  std::string failure_prefix = "Gemma MLX affine conversion failed: ";
  try {
    if (!dir_exists(model_dir)) throw std::runtime_error("'" + model_dir + "' is not a directory");
    if (!regular_file(model_dir + "/config.json")) {
      throw std::runtime_error("MLX quantized source is missing 'config.json'");
    }
    Json config;
    GemmaMlxQuantizationPlan plan;
    std::string plan_error;
    if (!load_quantization_plan(model_dir, &config, &plan, &plan_error)) throw std::runtime_error(plan_error);
    const std::string label = plan_label(plan);
    failure_prefix = "Gemma " + label + " conversion failed: ";
    for (const char *name : {"model.safetensors", "tokenizer.json"}) {
      if (!regular_file(model_dir + "/" + name)) {
        throw std::runtime_error(label + " source is missing '" + std::string(name) + "'");
      }
    }
    const SafetensorsFile file = SafetensorsFile::open_readonly(model_dir + "/model.safetensors");
    GemmaMlxQuantizationPlan resolved_plan = plan;
    std::string media_plan_error;
    if (!gemma_mlx_resolve_media_plan(file, &resolved_plan, &media_plan_error)) {
      throw std::runtime_error(media_plan_error);
    }
    const MlxQuantizedWeightSource source(file, resolved_plan);
    std::string validation_error;
    if (!validate_gemma_weight_source(config, source, &validation_error)) {
      throw std::runtime_error(validation_error);
    }
    GemmaPackageOptions options;
    options.source_kind = plan_has_nvfp4(plan)
                              ? "mlx-nvfp4-directory"
                              : (plan_has_mxfp(plan) ? "mlx-mxfp-directory" : "mlx-affine-directory");
    options.source_dtype = plan.source_dtype;
    options.tokenizer_source_path = model_dir + "/tokenizer.json";
    options.source_details = build_source_details(resolved_plan, file);
    return generate_gemma_package_from_source(config, source, options, output_dir, source_fingerprint, report, error);
  } catch (const std::exception &e) {
    if (error != nullptr) *error = failure_prefix + e.what();
    return false;
  }
}

bool generate_gemma_mlx_text_bucket_package(const std::string &model_dir, const std::string &output_dir,
                                            int bucket_tokens, int slots, const std::string &function_name,
                                            const std::string &package_dir_name,
                                            const CoreMlSourceFingerprint *source_fingerprint,
                                            GemmaPackageReport *report, std::string *error) {
  if (bucket_tokens <= 0 || slots <= 0 || function_name.empty() || package_dir_name.empty()) {
    return fail(error, "invalid MLX text bucket package parameters");
  }
  std::string failure_prefix = "Gemma MLX affine conversion failed: ";
  try {
    if (!dir_exists(model_dir)) throw std::runtime_error("'" + model_dir + "' is not a directory");
    Json config;
    GemmaMlxQuantizationPlan plan;
    std::string plan_error;
    if (!load_quantization_plan(model_dir, &config, &plan, &plan_error)) throw std::runtime_error(plan_error);
    const std::string label = plan_label(plan);
    failure_prefix = "Gemma " + label + " conversion failed: ";
    for (const char *name : {"model.safetensors", "tokenizer.json"}) {
      if (!regular_file(model_dir + "/" + name)) {
        throw std::runtime_error(label + " source is missing '" + std::string(name) + "'");
      }
    }
    const SafetensorsFile file = SafetensorsFile::open_readonly(model_dir + "/model.safetensors");
    GemmaMlxQuantizationPlan resolved_plan = plan;
    std::string media_plan_error;
    if (!gemma_mlx_resolve_media_plan(file, &resolved_plan, &media_plan_error)) {
      throw std::runtime_error(media_plan_error);
    }
    const MlxQuantizedWeightSource source(file, resolved_plan);
    std::string validation_error;
    if (!validate_gemma_weight_source(config, source, &validation_error)) {
      throw std::runtime_error(validation_error);
    }
    GemmaPackageOptions options;
    options.source_kind = plan_has_nvfp4(plan)
                              ? "mlx-nvfp4-directory"
                              : (plan_has_mxfp(plan) ? "mlx-mxfp-directory" : "mlx-affine-directory");
    options.source_dtype = plan.source_dtype;
    options.tokenizer_source_path = model_dir + "/tokenizer.json";
    options.source_details = build_source_details(resolved_plan, file);
    options.bucket_tokens = bucket_tokens;
    options.slots = slots;
    options.function_name = function_name;
    options.package_dir_name = package_dir_name;
    return generate_gemma_package_from_source(config, source, options, output_dir, source_fingerprint, report, error);
  } catch (const std::exception &e) {
    if (error != nullptr) *error = failure_prefix + e.what();
    return false;
  }
}

}  // namespace ghostane
