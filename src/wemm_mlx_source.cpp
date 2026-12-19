#include "wemm_mlx_source.h"

#include <algorithm>
#include <cmath>
#include <cstring>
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

#include "gemma_mlx_converter.h"
#include "wemm_gguf_source.h"
#include "wemm_model.h"

namespace ghostane {
namespace {

bool fail(std::string *error, const std::string &message) {
  if (error != nullptr) *error = message;
  return false;
}

std::string read_text_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return {};
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

bool supported_bits(int bits) { return bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8; }
bool supported_group_size(int group_size) { return group_size == 32 || group_size == 64 || group_size == 128; }

bool json_integer(const Json &object, const char *key, const std::string &context, long long *out,
                  std::string *error) {
  const Json *value = object.find(key);
  if (value == nullptr) return fail(error, context + "." + key + " is missing (expected integer)");
  if (!value->is_number()) return fail(error, context + "." + key + " must be an integer");
  const double number = value->as_number();
  if (!std::isfinite(number) || std::floor(number) != number || number < -9007199254740992.0 ||
      number > 9007199254740992.0) {
    return fail(error, context + "." + key + " must be an integer");
  }
  *out = static_cast<long long>(number);
  return true;
}

// Parses one {group_size, bits, mode[, global_scale]} rule (top-level defaults
// or a per-module override object). mode defaults to "affine". Supported
// modes: affine (bits 2/3/4/5/6/8, group_size 32/64/128), mxfp4 (bits=4,
// group_size=32), mxfp8 (bits=8, group_size=32) and nvfp4 (bits=4,
// group_size=16, optional global_scale=true for a per-module F32 scalar
// <module>.global_scale tensor).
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

std::string shape_string(const std::vector<std::int64_t> &shape) {
  std::string out = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i != 0) out += ", ";
    out += std::to_string(shape[i]);
  }
  return out + "]";
}

bool float_encoding_for_dtype(const std::string &dtype, GemmaMlxFloatEncoding *out) {
  if (dtype == "F32") {
    *out = GemmaMlxFloatEncoding::kF32;
    return true;
  }
  if (dtype == "F16") {
    *out = GemmaMlxFloatEncoding::kF16;
    return true;
  }
  if (dtype == "BF16") {
    *out = GemmaMlxFloatEncoding::kBF16;
    return true;
  }
  return false;
}

std::size_t float_element_bytes(GemmaMlxFloatEncoding encoding) {
  return encoding == GemmaMlxFloatEncoding::kF32 ? 4 : 2;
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

bool stats_finite(const std::uint8_t *raw, std::size_t elements, GemmaMlxFloatEncoding encoding) {
  for (std::size_t i = 0; i < elements; ++i) {
    float value = 0.0f;
    if (encoding == GemmaMlxFloatEncoding::kF32) {
      std::uint32_t bits = 0;
      std::memcpy(&bits, raw + i * 4, 4);
      std::memcpy(&value, &bits, 4);
    } else if (encoding == GemmaMlxFloatEncoding::kBF16) {
      const std::uint16_t bits = static_cast<std::uint16_t>(raw[i * 2] | (raw[i * 2 + 1] << 8));
      const std::uint32_t widened = static_cast<std::uint32_t>(bits) << 16;
      std::memcpy(&value, &widened, 4);
    } else {
      const std::uint16_t bits = static_cast<std::uint16_t>(raw[i * 2] | (raw[i * 2 + 1] << 8));
      value = float16_bits_to_float(bits);
    }
    if (!std::isfinite(value)) return false;
  }
  return true;
}

bool derive_quantizable_modules(const Json &config, std::vector<std::string> *modules, std::string *error) {
  const Json *text = config.find("text_config");
  if (text == nullptr || !text->is_object()) {
    return fail(error, "config.text_config must be an object to derive WeMM text-trunk quantizable modules");
  }
  const Json *layer_types = text->find("layer_types");
  if (layer_types == nullptr || !layer_types->is_array() || layer_types->as_array().empty()) {
    return fail(error, "config.text_config.layer_types must be a non-empty array to derive WeMM text-trunk modules");
  }
  modules->clear();
  modules->push_back("model.language_model.embed_tokens");
  int layer = 0;
  for (const Json &type_value : layer_types->as_array()) {
    if (!type_value.is_string()) {
      return fail(error, "config.text_config.layer_types[" + std::to_string(layer) + "] must be a string");
    }
    const std::string &type = type_value.as_string();
    const std::string base = "model.language_model.layers." + std::to_string(layer) + ".";
    static const char *kLinearSuffixes[] = {"linear_attn.in_proj_qkv", "linear_attn.in_proj_z",
                                             "linear_attn.in_proj_b", "linear_attn.in_proj_a",
                                             "linear_attn.out_proj"};
    static const char *kAttentionSuffixes[] = {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                                               "self_attn.o_proj"};
    static const char *kMlpSuffixes[] = {"mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"};
    if (type == "linear_attention") {
      for (const char *suffix : kLinearSuffixes) modules->push_back(base + suffix);
    } else if (type == "full_attention") {
      for (const char *suffix : kAttentionSuffixes) modules->push_back(base + suffix);
    } else {
      return fail(error, "unsupported config.text_config.layer_types[" + std::to_string(layer) + "] '" + type +
                             "' (expected linear_attention or full_attention)");
    }
    for (const char *suffix : kMlpSuffixes) modules->push_back(base + suffix);
    ++layer;
  }
  return true;
}


struct MxfpLayout {
  std::int64_t rows = 0;
  std::int64_t cols = 0;
  std::int64_t groups = 0;
  std::size_t weight_row_bytes = 0;
  std::size_t scale_row_bytes = 0;
  std::string weight_name;
  std::string scales_name;
};

// Shared structural inspection for one MXFP4/MXFP8 module: validates mode,
// bits, group_size, required U32 packed weight + U8 UE8M0 scales dtypes,
// shapes and byte sizes, rejects unexpected biases/global_scale tensors, and
// optionally checks the inferred logical shape against expected_shape. The
// actual OCP element decoding and non-finite checks stay in the shared T18a
// gemma_mlx_decode_mxfp kernel.
bool resolve_mxfp_layout(const SafetensorsFile &file, const std::string &module,
                         const WemmMlxModuleQuantization &rule,
                         const std::vector<std::int64_t> *expected_shape, MxfpLayout *out,
                         std::string *error) {
  if (rule.mode != "mxfp4" && rule.mode != "mxfp8") {
    return fail(error, "MLX MXFP module '" + module + "' has unsupported mode '" + rule.mode + "'");
  }
  const bool mxfp4 = rule.mode == "mxfp4";
  const int required_bits = mxfp4 ? 4 : 8;
  const std::string context = "MLX " + rule.mode + " module '" + module + "'";
  const std::string settings = "mode=" + rule.mode + ", bits=" + std::to_string(rule.bits) +
                               ", group_size=" + std::to_string(rule.group_size);
  if (rule.bits != required_bits) {
    return fail(error, "MLX " + rule.mode + " module '" + module + "' requires bits=" +
                           std::to_string(required_bits) + " (got bits=" + std::to_string(rule.bits) + ")");
  }
  if (rule.group_size != 32) {
    return fail(error, "MLX " + rule.mode + " module '" + module +
                           "' requires group_size=32 (got group_size=" + std::to_string(rule.group_size) + ")");
  }
  const std::string weight_name = module + ".weight";
  const std::string scales_name = module + ".scales";
  if (!file.contains(weight_name)) {
    return fail(error, context + " is missing tensor '" + weight_name + "' (packed U32 weight required for " +
                           settings + ")");
  }
  if (!file.contains(scales_name)) {
    return fail(error, context + " is missing tensor '" + scales_name +
                           "' (U8 UE8M0 shared scales required for " + settings + ")");
  }
  const SafetensorInfo &weight = file.info(weight_name);
  if (weight.dtype != "U32") {
    return fail(error, "MLX " + rule.mode + " tensor '" + weight_name + "' has dtype '" + weight.dtype +
                           "' (expected U32 packed uint32 for " + settings + ")");
  }
  if (weight.shape.size() != 2 || weight.shape[0] <= 0 || weight.shape[1] <= 0) {
    return fail(error, "MLX " + rule.mode + " tensor '" + weight_name + "' has shape " +
                           shape_string(weight.shape) + ", expected 2-D packed [rows, cols*bits/32] for " +
                           settings);
  }
  const std::int64_t rows = weight.shape[0];
  const std::int64_t packed_cols = weight.shape[1];
  if ((packed_cols * 32) % rule.bits != 0) {
    return fail(error, "MLX " + rule.mode + " tensor '" + weight_name +
                           "' packed width is not a whole number of elements for " + settings);
  }
  const std::int64_t cols = packed_cols * 32 / rule.bits;
  if (cols <= 0 || cols % 32 != 0) {
    return fail(error, "MLX " + rule.mode + " module '" + module + "' input dimension " +
                           std::to_string(cols) + " is not divisible by group_size=32 (" + settings + ")");
  }
  if (expected_shape != nullptr) {
    if (expected_shape->size() != 2 || rows != (*expected_shape)[0] || cols != (*expected_shape)[1]) {
      return fail(error, "MLX " + rule.mode + " tensor '" + weight_name + "' has shape " +
                             shape_string(weight.shape) + " (logical [" + std::to_string(rows) + ", " +
                             std::to_string(cols) + "]), expected logical " + shape_string(*expected_shape) +
                             " for " + settings);
    }
  }
  const std::int64_t groups = cols / 32;
  const std::uint64_t expected_weight_bytes = static_cast<std::uint64_t>(rows) * packed_cols * 4ull;
  if (weight.nbytes != expected_weight_bytes) {
    return fail(error, "MLX " + rule.mode + " tensor '" + weight_name + "' byte size " +
                           std::to_string(weight.nbytes) + " does not match expected " +
                           std::to_string(expected_weight_bytes) + " (" + settings + ")");
  }
  const SafetensorInfo &scales = file.info(scales_name);
  if (scales.dtype != "U8") {
    return fail(error, "MLX " + rule.mode + " tensor '" + scales_name + "' has dtype '" + scales.dtype +
                           "' (expected U8 UE8M0 shared scale for " + settings + ")");
  }
  const std::vector<std::int64_t> scale_shape = {rows, groups};
  if (scales.shape != scale_shape) {
    return fail(error, "MLX " + rule.mode + " tensor '" + scales_name + "' has shape " +
                           shape_string(scales.shape) + ", expected " + shape_string(scale_shape) + " for " +
                           settings);
  }
  const std::uint64_t expected_scales_bytes = static_cast<std::uint64_t>(rows) * groups;
  if (scales.nbytes != expected_scales_bytes) {
    return fail(error, "MLX " + rule.mode + " tensor '" + scales_name + "' byte size " +
                           std::to_string(scales.nbytes) + " does not match expected " +
                           std::to_string(expected_scales_bytes) + " (" + settings + ")");
  }
  for (const char *suffix : {".biases", ".global_scale"}) {
    const std::string unexpected = module + suffix;
    if (file.contains(unexpected)) {
      return fail(error, "MLX " + rule.mode + " module '" + module + "' has unexpected tensor '" +
                             unexpected + "' (MXFP modes carry no biases or global_scale; " + settings + ")");
    }
  }
  if (out != nullptr) {
    MxfpLayout layout;
    layout.rows = rows;
    layout.cols = cols;
    layout.groups = groups;
    layout.weight_row_bytes = static_cast<std::size_t>(packed_cols) * 4u;
    layout.scale_row_bytes = static_cast<std::size_t>(groups);
    layout.weight_name = weight_name;
    layout.scales_name = scales_name;
    *out = std::move(layout);
  }
  return true;
}



struct Nvfp4Layout {
  std::int64_t rows = 0;
  std::int64_t cols = 0;
  std::int64_t groups = 0;
  std::size_t weight_row_bytes = 0;
  std::size_t scale_row_bytes = 0;
  std::string weight_name;
  std::string scales_name;
  std::string global_scale_name;
  bool has_global_scale = false;
  float global_scale_value = 0.0f;
};

// Shared structural inspection for one NVFP4 module: validates mode, bits=4,
// group_size=16, required U32 packed weight + U8 FP8 E4M3FN group scales
// dtypes/shapes/byte sizes, rejects biases, enforces the optional scalar F32
// <module>.global_scale tensor exactly when the rule enables global_scale
// (finite and positive), and optionally checks the inferred logical shape
// against expected_shape. The actual E2M1/E4M3FN/global_scale decoding and
// non-finite checks stay in the shared T18b gemma_mlx_decode_nvfp4 kernel.
bool resolve_nvfp4_layout(const SafetensorsFile &file, const std::string &module,
                          const WemmMlxModuleQuantization &rule,
                          const std::vector<std::int64_t> *expected_shape, Nvfp4Layout *out,
                          std::string *error) {
  if (rule.mode != "nvfp4") {
    return fail(error, "MLX NVFP4 module '" + module + "' has unsupported mode '" + rule.mode + "'");
  }
  const std::string context = "MLX nvfp4 module '" + module + "'";
  const std::string settings = "mode=nvfp4, bits=" + std::to_string(rule.bits) +
                               ", group_size=" + std::to_string(rule.group_size);
  if (rule.bits != 4) {
    return fail(error, "MLX nvfp4 module '" + module + "' requires bits=4 (got bits=" +
                           std::to_string(rule.bits) + ")");
  }
  if (rule.group_size != 16) {
    return fail(error, "MLX nvfp4 module '" + module +
                           "' requires group_size=16 (got group_size=" + std::to_string(rule.group_size) + ")");
  }
  const std::string weight_name = module + ".weight";
  const std::string scales_name = module + ".scales";
  if (!file.contains(weight_name)) {
    return fail(error, context + " is missing tensor '" + weight_name +
                           "' (packed U32 weight required for " + settings + ")");
  }
  if (!file.contains(scales_name)) {
    return fail(error, context + " is missing tensor '" + scales_name +
                           "' (U8 FP8 E4M3FN group scale bytes required for " + settings + ")");
  }
  const SafetensorInfo &weight = file.info(weight_name);
  if (weight.dtype != "U32") {
    return fail(error, "MLX nvfp4 tensor '" + weight_name + "' has dtype '" + weight.dtype +
                           "' (expected U32 packed uint32 for " + settings + ")");
  }
  if (weight.shape.size() != 2 || weight.shape[0] <= 0 || weight.shape[1] <= 0) {
    return fail(error, "MLX nvfp4 tensor '" + weight_name + "' has shape " +
                           shape_string(weight.shape) + ", expected 2-D packed [rows, cols*bits/32] for " +
                           settings);
  }
  const std::int64_t rows = weight.shape[0];
  const std::int64_t packed_cols = weight.shape[1];
  if ((packed_cols * 32) % rule.bits != 0) {
    return fail(error, "MLX nvfp4 tensor '" + weight_name +
                           "' packed width is not a whole number of elements for " + settings);
  }
  const std::int64_t cols = packed_cols * 32 / rule.bits;
  if (cols <= 0 || cols % 16 != 0) {
    return fail(error, "MLX nvfp4 module '" + module + "' input dimension " +
                           std::to_string(cols) + " is not divisible by group_size=16 (" + settings + ")");
  }
  if (expected_shape != nullptr) {
    if (expected_shape->size() != 2 || rows != (*expected_shape)[0] || cols != (*expected_shape)[1]) {
      return fail(error, "MLX nvfp4 tensor '" + weight_name + "' has shape " +
                             shape_string(weight.shape) + " (logical [" + std::to_string(rows) + ", " +
                             std::to_string(cols) + "]), expected logical " + shape_string(*expected_shape) +
                             " for " + settings);
    }
  }
  const std::int64_t groups = cols / 16;
  const std::uint64_t expected_weight_bytes = static_cast<std::uint64_t>(rows) * packed_cols * 4ull;
  if (weight.nbytes != expected_weight_bytes) {
    return fail(error, "MLX nvfp4 tensor '" + weight_name + "' byte size " +
                           std::to_string(weight.nbytes) + " does not match expected " +
                           std::to_string(expected_weight_bytes) + " (" + settings + ")");
  }
  const SafetensorInfo &scales = file.info(scales_name);
  if (scales.dtype != "U8") {
    return fail(error, "MLX nvfp4 tensor '" + scales_name + "' has dtype '" + scales.dtype +
                           "' (expected U8 FP8 E4M3FN group scale bytes for " + settings + ")");
  }
  const std::vector<std::int64_t> scale_shape = {rows, groups};
  if (scales.shape != scale_shape) {
    return fail(error, "MLX nvfp4 tensor '" + scales_name + "' has shape " +
                           shape_string(scales.shape) + ", expected " + shape_string(scale_shape) + " for " +
                           settings);
  }
  const std::uint64_t expected_scales_bytes = static_cast<std::uint64_t>(rows) * groups;
  if (scales.nbytes != expected_scales_bytes) {
    return fail(error, "MLX nvfp4 tensor '" + scales_name + "' byte size " +
                           std::to_string(scales.nbytes) + " does not match expected " +
                           std::to_string(expected_scales_bytes) + " (" + settings + ")");
  }
  if (file.contains(module + ".biases")) {
    return fail(error, "MLX nvfp4 module '" + module + "' has unexpected tensor '" + module +
                           ".biases' (nvfp4 mode carries no biases)");
  }
  const std::string global_scale_name = module + ".global_scale";
  float global_scale_value = 0.0f;
  if (rule.global_scale) {
    if (!file.contains(global_scale_name)) {
      return fail(error, context + " is missing tensor '" + global_scale_name +
                             "' (F32 scalar global_scale required for " + settings + " with global_scale=true)");
    }
    const SafetensorInfo &global_scale = file.info(global_scale_name);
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
    const SafetensorsFile::RawTensorView view = file.raw_view(global_scale_name);
    if (view.bytes != sizeof(float)) {
      return fail(error, "MLX nvfp4 tensor '" + global_scale_name + "' byte size mismatch: expected 4, got " +
                             std::to_string(view.bytes));
    }
    std::memcpy(&global_scale_value, view.data, sizeof(float));
    if (!std::isfinite(global_scale_value) || global_scale_value <= 0.0f) {
      char text[32];
      std::snprintf(text, sizeof(text), "%.9g", static_cast<double>(global_scale_value));
      return fail(error, "MLX nvfp4 tensor '" + global_scale_name +
                             "' must be a finite positive float32 scalar (got " + text + ")");
    }
  } else if (file.contains(global_scale_name)) {
    return fail(error, "MLX nvfp4 module '" + module + "' has unexpected tensor '" + global_scale_name +
                           "' (config.quantization does not enable global_scale for this module)");
  }
  if (out != nullptr) {
    Nvfp4Layout layout;
    layout.rows = rows;
    layout.cols = cols;
    layout.groups = groups;
    layout.weight_row_bytes = static_cast<std::size_t>(packed_cols) * 4u;
    layout.scale_row_bytes = static_cast<std::size_t>(groups);
    layout.weight_name = weight_name;
    layout.scales_name = scales_name;
    layout.global_scale_name = global_scale_name;
    layout.has_global_scale = rule.global_scale;
    layout.global_scale_value = global_scale_value;
    *out = std::move(layout);
  }
  return true;
}

std::string summarize_dense_dtypes(const SafetensorsFile &file) {
  std::set<std::string> dtypes;
  for (const std::string &name : file.names()) {
    if (name.rfind("model.language_model.", 0) == 0) dtypes.insert(file.info(name).dtype);
  }
  if (dtypes.empty()) return "unknown-safetensors";
  if (dtypes.size() == 1 && *dtypes.begin() == "BF16") return "bf16-safetensors";
  std::string summary;
  for (const std::string &dtype : dtypes) {
    if (!summary.empty()) summary += "+";
    summary += dtype;
  }
  return summary + "-safetensors";
}

}  // namespace

std::size_t WemmMlxQuantizationPlan::quantized_modules() const {
  std::size_t count = 0;
  for (const WemmMlxModuleQuantization &entry : modules) {
    if (entry.quantized) ++count;
  }
  return count;
}

bool wemm_mlx_parse_quantization(const Json &config, WemmMlxQuantizationPlan *out, std::string *error) {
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

  WemmMlxQuantizationPlan plan;
  if (!parse_quantization_rule(*quantization, "config.quantization", true, &plan.default_bits,
                               &plan.default_group_size, &plan.mode, &plan.default_global_scale, error)) {
    return false;
  }
  std::vector<std::string> canonical_modules;
  if (!derive_quantizable_modules(config, &canonical_modules, error)) return false;
  for (const std::string &module : canonical_modules) {
    WemmMlxModuleQuantization entry;
    entry.module = module;
    entry.quantized = true;
    entry.bits = plan.default_bits;
    entry.group_size = plan.default_group_size;
    entry.mode = plan.mode;
    entry.global_scale = plan.default_global_scale;
    plan.modules.push_back(std::move(entry));
  }
  for (const auto &item : quantization->as_object()) {
    const std::string &key = item.first;
    if (key == "group_size" || key == "bits" || key == "mode" || key == "global_scale") continue;
    if (key == "quant_method") {
      if (!item.second.is_string() || (item.second.as_string() != "mlx" && item.second.as_string() != "affine")) {
        return fail(error, "config.quantization.quant_method must be \"mlx\" or \"affine\"");
      }
      continue;
    }
    bool known = false;
    for (WemmMlxModuleQuantization &entry : plan.modules) {
      if (entry.module != key) continue;
      known = true;
      entry.listed = true;
      const std::string context = "config.quantization." + key;
      if (item.second.is_bool()) {
        if (!item.second.as_bool()) {
          entry.quantized = false;
          entry.bits = 0;
          entry.group_size = 0;
          entry.mode.clear();
          entry.global_scale = false;
        }
      } else if (item.second.is_object()) {
        int bits = 0;
        int group_size = 0;
        std::string mode;
        bool global_scale = false;
        if (!parse_quantization_rule(item.second, context, false, &bits, &group_size, &mode, &global_scale, error)) {
          return false;
        }
        (void)mode;
        entry.quantized = true;
        entry.bits = bits;
        entry.group_size = group_size;
        entry.mode = mode;
        entry.global_scale = global_scale;
      } else {
        return fail(error, context +
                       " must be false, true, or an object with group_size, bits, mode and optional global_scale");
      }
      break;
    }
    if (known) continue;
    return fail(error, "unsupported config.quantization module key '" + key +
                           "': not a WeMM text-trunk quantizable module");
  }
  if (plan.quantized_modules() == 0) {
    return fail(error, "config.quantization marks no WeMM text-trunk module as quantized");
  }
  std::set<std::tuple<std::string, int, int>> schemes;
  bool any_mxfp = false;
  bool any_nvfp4 = false;
  for (const WemmMlxModuleQuantization &entry : plan.modules) {
    if (!entry.quantized) continue;
    schemes.insert({entry.mode, entry.bits, entry.group_size});
    if (entry.mode == "nvfp4") {
      any_nvfp4 = true;
    } else if (entry.mode == "mxfp4" || entry.mode == "mxfp8") {
      any_mxfp = true;
    }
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

bool wemm_mlx_config_present(const std::string &model_dir) {
  const std::string text = read_text_file(model_dir + "/config.json");
  if (text.empty()) return false;
  try {
    const Json config = Json::parse(text);
    if (!config.is_object()) return false;
    return config.find("quantization") != nullptr || config.find("quantization_config") != nullptr;
  } catch (const std::exception &) {
    return false;
  }
}

bool wemm_mlx_load_plan(const std::string &model_dir, WemmMlxQuantizationPlan *out, std::string *error) {
  const std::string path = model_dir + "/config.json";
  const std::string text = read_text_file(path);
  if (text.empty()) return fail(error, "cannot read '" + path + "'");
  Json config;
  try {
    config = Json::parse(text);
  } catch (const JsonError &e) {
    return fail(error, "config.json is not valid JSON: " + std::string(e.what()));
  }
  if (!config.is_object()) return fail(error, "config.json must be a JSON object");
  return wemm_mlx_parse_quantization(config, out, error);
}

WemmWeightSource::WemmWeightSource(const SafetensorsFile &file) : file_(&file), mlx_(false) {
  source_dtype_ = summarize_dense_dtypes(file);
}

WemmWeightSource::WemmWeightSource(const SafetensorsFile &file, const WemmMlxQuantizationPlan &plan)
    : file_(&file), mlx_(true), plan_(plan), source_dtype_(plan.source_dtype) {}

WemmWeightSource::WemmWeightSource(const gguf::MappedModel &model) : file_(nullptr), gguf_(&model), mlx_(false) {
  source_dtype_ = wemm_gguf_source_dtype(model);
}

bool WemmWeightSource::uses_mxfp() const {
  if (!mlx_) return false;
  for (const WemmMlxModuleQuantization &entry : plan_.modules) {
    if (entry.quantized && (entry.mode == "mxfp4" || entry.mode == "mxfp8")) return true;
  }
  return false;
}

bool WemmWeightSource::uses_nvfp4() const {
  if (!mlx_) return false;
  for (const WemmMlxModuleQuantization &entry : plan_.modules) {
    if (entry.quantized && entry.mode == "nvfp4") return true;
  }
  return false;
}

std::string WemmWeightSource::weight_conversion(bool w8a16) const {
  if (!mlx_) return {};
  const std::string suffix = w8a16 ? "-dequant-to-cpu-fp32-then-ane-w8a16"
                                   : "-dequant-to-cpu-fp32-then-ane-fp16";
  if (uses_mxfp() || uses_nvfp4()) return source_dtype_ + suffix;
  return "mlx-affine" + suffix;
}

std::unique_ptr<WemmWeightSource> WemmWeightSource::open(const std::string &model_dir,
                                                         const SafetensorsFile &file, std::string *error) {
  const std::string path = model_dir + "/config.json";
  const std::string text = read_text_file(path);
  if (text.empty()) {
    fail(error, "cannot read '" + path + "'");
    return nullptr;
  }
  Json config;
  try {
    config = Json::parse(text);
  } catch (const JsonError &e) {
    fail(error, "config.json is not valid JSON: " + std::string(e.what()));
    return nullptr;
  }
  if (!config.is_object()) {
    fail(error, "config.json must be a JSON object");
    return nullptr;
  }
  const bool has_quantization = config.find("quantization") != nullptr;
  const bool has_alias = config.find("quantization_config") != nullptr;
  if (!has_quantization && !has_alias) {
    return std::make_unique<WemmWeightSource>(file);
  }
  WemmMlxQuantizationPlan plan;
  std::string plan_error;
  if (!wemm_mlx_parse_quantization(config, &plan, &plan_error)) {
    fail(error, plan_error);
    return nullptr;
  }
  return std::make_unique<WemmWeightSource>(file, plan);
}

std::unique_ptr<WemmWeightSource> WemmWeightSource::open_gguf(const gguf::MappedModel &model, std::string *error) {
  if (!model.valid()) return fail(error, "WeMM GGUF text pack is not a valid read-only mapping"), nullptr;
  std::unique_ptr<WemmWeightSource> source(new WemmWeightSource(model));
  if (error != nullptr) error->clear();
  return source;
}

const WemmMlxModuleQuantization *WemmWeightSource::find_rule(const std::string &module) const {
  if (!mlx_) return nullptr;
  for (const WemmMlxModuleQuantization &entry : plan_.modules) {
    if (entry.module == module) return &entry;
  }
  return nullptr;
}

std::string WemmWeightSource::family_label() const {
  if (uses_nvfp4()) return "MLX NVFP4";
  return uses_mxfp() ? "MLX MXFP" : "MLX affine";
}

bool WemmWeightSource::contains(const std::string &name) const {
  if (gguf_ != nullptr) {
    const WemmGgufTensorMapping *mapping = wemm_gguf_find_by_canonical(name);
    return mapping != nullptr && gguf_->find_tensor(mapping->gguf) != nullptr;
  }
  return file_->contains(name);
}

bool WemmWeightSource::describe(const std::string &name, std::string *dtype,
                                std::vector<std::int64_t> *shape, std::string *error) const {
  if (gguf_ != nullptr) {
    const WemmGgufTensorMapping *mapping = wemm_gguf_find_by_canonical(name);
    if (mapping == nullptr) {
      return fail(error, "WeMM GGUF text pack has no canonical tensor mapping for '" + name + "'");
    }
    const gguf::TensorInfo *info = gguf_->find_tensor(mapping->gguf);
    if (info == nullptr) {
      return fail(error, "WeMM GGUF text pack is missing tensor '" + mapping->gguf + "' (canonical '" + name + "')");
    }
    if (!wemm_gguf_validate_tensor(*mapping, *info, error)) return false;
    if (dtype != nullptr) {
      *dtype = (info->ggml_type == 8 || gguf::is_k_quant_type(info->ggml_type)) ? std::string("F32") : info->type_name;
    }
    if (shape != nullptr) *shape = mapping->canonical_shape;
    if (error != nullptr) error->clear();
    return true;
  }
  const std::string suffix = ".weight";
  const bool is_weight = name.size() > suffix.size() &&
                         name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
  const std::string module = is_weight ? name.substr(0, name.size() - suffix.size()) : std::string();
  const WemmMlxModuleQuantization *rule = module.empty() ? nullptr : find_rule(module);
  if (rule != nullptr && rule->quantized) {
    if (!rule->mode.empty() && rule->mode != "affine" && rule->mode != "mxfp4" && rule->mode != "mxfp8" &&
        rule->mode != "nvfp4") {
      return fail(error, "MLX module '" + module + "' has unsupported mode '" + rule->mode + "'");
    }
    const std::string label = rule->mode.empty() ? std::string("MLX affine") : "MLX " + rule->mode;
    if (!file_->contains(name)) {
      return fail(error, label + " module '" + module + "' is missing tensor '" + name + "' (packed U32 weight required for bits=" +
                             std::to_string(rule->bits) + ", group_size=" + std::to_string(rule->group_size) +
                             (rule->mode.empty() || rule->mode == "affine" ? std::string() : ", mode=" + rule->mode) + ")");
    }
    const SafetensorInfo &info = file_->info(name);
    if (info.dtype != "U32") {
      return fail(error, label + " tensor '" + name + "' has dtype '" + info.dtype +
                             "' (expected U32 packed uint32 for bits=" + std::to_string(rule->bits) +
                             ", group_size=" + std::to_string(rule->group_size) +
                             (rule->mode.empty() || rule->mode == "affine" ? std::string() : ", mode=" + rule->mode) + ")");
    }
    if (info.shape.size() != 2 || info.shape[0] <= 0 || info.shape[1] <= 0) {
      return fail(error, label + " tensor '" + name + "' has shape " + shape_string(info.shape) +
                             ", expected 2-D packed [rows, cols*bits/32]");
    }
    if ((info.shape[1] * 32) % rule->bits != 0) {
      return fail(error, label + " module '" + module + "' packed width is not a whole number of elements for bits=" +
                             std::to_string(rule->bits));
    }
    const std::int64_t cols = info.shape[1] * 32 / rule->bits;
    if (dtype != nullptr) *dtype = "F32";
    if (shape != nullptr) *shape = {info.shape[0], cols};
    if (error != nullptr) error->clear();
    return true;
  }
  if (!file_->contains(name)) return fail(error, "model.safetensors is missing tensor '" + name + "'");
  const SafetensorInfo &info = file_->info(name);
  if (info.dtype == "U32") {
    const std::string family = family_label();
    if (rule != nullptr) {
      return fail(error, family + " tensor '" + name +
                             "' has packed U32 dtype but config.quantization does not enable quantization for module '" +
                             module + "'");
    }
    return fail(error, family + " tensor '" + name + "' has packed U32 dtype but " +
                           (family == "MLX affine" ? "config.json has no MLX affine quantization settings enabling module '"
                                                   : "config.json has no MLX quantization settings enabling module '") +
                           module + "'");
  }
  if (info.dtype != "BF16" && info.dtype != "F32" && info.dtype != "F16") {
    return fail(error, family_label() + " tensor '" + name + "' has unsupported dtype '" + info.dtype +
                           "' (expected BF16/F32/F16 high-precision weight)");
  }
  if (dtype != nullptr) *dtype = info.dtype;
  if (shape != nullptr) *shape = info.shape;
  if (error != nullptr) error->clear();
  return true;
}

bool WemmWeightSource::decode_quantized(const std::string &module, const WemmMlxModuleQuantization &rule,
                                        std::vector<float> *out, std::string *error) const {
  if (!rule.mode.empty() && rule.mode != "affine" && rule.mode != "mxfp4" && rule.mode != "mxfp8" &&
      rule.mode != "nvfp4") {
    return fail(error, "MLX module '" + module + "' has unsupported mode '" + rule.mode + "'");
  }
  if (rule.mode == "nvfp4") {
    Nvfp4Layout layout;
    if (!resolve_nvfp4_layout(*file_, module, rule, nullptr, &layout, error)) return false;
    const SafetensorsFile::RawTensorView weight_view = file_->raw_view(layout.weight_name);
    const SafetensorsFile::RawTensorView scales_view = file_->raw_view(layout.scales_name);
    const float *global_scale = layout.has_global_scale ? &layout.global_scale_value : nullptr;
    return gemma_mlx_decode_nvfp4(module, rule.bits, rule.group_size, layout.rows, layout.cols,
                                  weight_view.data, weight_view.bytes, scales_view.data, scales_view.bytes,
                                  global_scale, out, error);
  }
  if (rule.mode == "mxfp4" || rule.mode == "mxfp8") {
    MxfpLayout layout;
    if (!resolve_mxfp_layout(*file_, module, rule, nullptr, &layout, error)) return false;
    const SafetensorsFile::RawTensorView weight_view = file_->raw_view(layout.weight_name);
    const SafetensorsFile::RawTensorView scales_view = file_->raw_view(layout.scales_name);
    return gemma_mlx_decode_mxfp(module, rule.mode, rule.bits, rule.group_size, layout.rows, layout.cols,
                                 weight_view.data, weight_view.bytes, scales_view.data, scales_view.bytes, out,
                                 error);
  }
  const std::string settings = "bits=" + std::to_string(rule.bits) + ", group_size=" +
                               std::to_string(rule.group_size);
  const std::string weight_name = module + ".weight";
  const std::string scales_name = module + ".scales";
  const std::string biases_name = module + ".biases";
  for (const auto &pair : {std::make_pair("packed U32 weight", &weight_name),
                           std::make_pair("scales", &scales_name),
                           std::make_pair("biases", &biases_name)}) {
    if (!file_->contains(*pair.second)) {
      return fail(error, "MLX affine module '" + module + "' is missing tensor '" + *pair.second + "' (" +
                             std::string(pair.first) + " required for " + settings + ")");
    }
  }
  const SafetensorInfo &weight = file_->info(weight_name);
  const SafetensorInfo &scales = file_->info(scales_name);
  const SafetensorInfo &biases = file_->info(biases_name);
  if (weight.dtype != "U32") {
    return fail(error, "MLX affine tensor '" + weight_name + "' has dtype '" + weight.dtype +
                           "' (expected U32 packed uint32 for " + settings + ")");
  }
  if (weight.shape.size() != 2 || weight.shape[0] <= 0 || weight.shape[1] <= 0) {
    return fail(error, "MLX affine tensor '" + weight_name + "' has shape " + shape_string(weight.shape) +
                           ", expected 2-D packed [rows, cols*bits/32] for " + settings);
  }
  if (!supported_bits(rule.bits) || !supported_group_size(rule.group_size)) {
    return fail(error, "MLX affine module '" + module + "' has unsupported quantization settings " + settings +
                           " (supported bits: 2, 3, 4, 5, 6, 8; supported group_size: 32, 64, 128)");
  }
  const std::int64_t rows = weight.shape[0];
  const std::int64_t packed_cols = weight.shape[1];
  if ((packed_cols * 32) % rule.bits != 0) {
    return fail(error, "MLX affine tensor '" + weight_name + "' packed width is not a whole number of elements for " +
                           settings);
  }
  const std::int64_t cols = packed_cols * 32 / rule.bits;
  if (cols <= 0 || cols % rule.group_size != 0) {
    return fail(error, "MLX affine module '" + module + "' input dimension " + std::to_string(cols) +
                           " is not divisible by group_size=" + std::to_string(rule.group_size) + " (" + settings + ")");
  }
  GemmaMlxFloatEncoding encoding = GemmaMlxFloatEncoding::kF32;
  if (!float_encoding_for_dtype(scales.dtype, &encoding)) {
    return fail(error, "MLX affine tensor '" + scales_name + "' has dtype '" + scales.dtype +
                           "' (expected F32, F16 or BF16)");
  }
  GemmaMlxFloatEncoding bias_encoding = GemmaMlxFloatEncoding::kF32;
  if (!float_encoding_for_dtype(biases.dtype, &bias_encoding) || biases.dtype != scales.dtype) {
    return fail(error, "MLX affine tensors '" + scales_name + "' and '" + biases_name +
                           "' have different dtypes '" + scales.dtype + "' and '" + biases.dtype + "'");
  }
  const std::int64_t groups = cols / rule.group_size;
  const std::vector<std::int64_t> stats_shape = {rows, groups};
  if (scales.shape != stats_shape) {
    return fail(error, "MLX affine tensor '" + scales_name + "' has shape " + shape_string(scales.shape) +
                           ", expected " + shape_string(stats_shape) + " for " + settings);
  }
  if (biases.shape != stats_shape) {
    return fail(error, "MLX affine tensor '" + biases_name + "' has shape " + shape_string(biases.shape) +
                           ", expected " + shape_string(stats_shape) + " for " + settings);
  }
  const std::uint64_t expected_weight_bytes = static_cast<std::uint64_t>(rows) * packed_cols * 4ull;
  const std::uint64_t expected_stats_bytes =
      static_cast<std::uint64_t>(rows) * groups * float_element_bytes(encoding);
  if (weight.nbytes != expected_weight_bytes) {
    return fail(error, "MLX affine tensor '" + weight_name + "' byte size " + std::to_string(weight.nbytes) +
                           " does not match expected " + std::to_string(expected_weight_bytes) + " (" + settings + ")");
  }
  if (scales.nbytes != expected_stats_bytes || biases.nbytes != expected_stats_bytes) {
    return fail(error, "MLX affine scales/biases byte size does not match expected " +
                           std::to_string(expected_stats_bytes) + " for module '" + module + "' (" + settings + ")");
  }
  const SafetensorsFile::RawTensorView weight_view = file_->raw_view(weight_name);
  const SafetensorsFile::RawTensorView scales_view = file_->raw_view(scales_name);
  const SafetensorsFile::RawTensorView biases_view = file_->raw_view(biases_name);
  return gemma_mlx_decode_affine(module, rule.bits, rule.group_size, rows, cols, weight_view.data,
                                 weight_view.bytes, scales_view.data, scales_view.bytes, biases_view.data,
                                 biases_view.bytes, encoding, out, error);
}

bool WemmWeightSource::decode_quantized_row(const std::string &module, const WemmMlxModuleQuantization &rule,
                                            std::int64_t row, std::vector<float> *out, std::string *error) const {
  if (!rule.mode.empty() && rule.mode != "affine" && rule.mode != "mxfp4" && rule.mode != "mxfp8" &&
      rule.mode != "nvfp4") {
    return fail(error, "MLX module '" + module + "' has unsupported mode '" + rule.mode + "'");
  }
  if (rule.mode == "nvfp4") {
    Nvfp4Layout layout;
    if (!resolve_nvfp4_layout(*file_, module, rule, nullptr, &layout, error)) return false;
    if (row < 0 || row >= layout.rows) {
      return fail(error, "row lookup out of range for tensor '" + layout.weight_name + "'");
    }
    const SafetensorsFile::RawTensorView weight_view = file_->raw_view(layout.weight_name);
    const SafetensorsFile::RawTensorView scales_view = file_->raw_view(layout.scales_name);
    const std::size_t row_index = static_cast<std::size_t>(row);
    const float *global_scale = layout.has_global_scale ? &layout.global_scale_value : nullptr;
    return gemma_mlx_decode_nvfp4(module, rule.bits, rule.group_size, 1, layout.cols,
                                  weight_view.data + row_index * layout.weight_row_bytes, layout.weight_row_bytes,
                                  scales_view.data + row_index * layout.scale_row_bytes, layout.scale_row_bytes,
                                  global_scale, out, error);
  }
  if (rule.mode == "mxfp4" || rule.mode == "mxfp8") {
    MxfpLayout layout;
    if (!resolve_mxfp_layout(*file_, module, rule, nullptr, &layout, error)) return false;
    if (row < 0 || row >= layout.rows) {
      return fail(error, "row lookup out of range for tensor '" + layout.weight_name + "'");
    }
    const SafetensorsFile::RawTensorView weight_view = file_->raw_view(layout.weight_name);
    const SafetensorsFile::RawTensorView scales_view = file_->raw_view(layout.scales_name);
    const std::size_t row_index = static_cast<std::size_t>(row);
    return gemma_mlx_decode_mxfp(module, rule.mode, rule.bits, rule.group_size, 1, layout.cols,
                                 weight_view.data + row_index * layout.weight_row_bytes, layout.weight_row_bytes,
                                 scales_view.data + row_index * layout.scale_row_bytes, layout.scale_row_bytes, out,
                                 error);
  }
  const std::string weight_name = module + ".weight";
  const std::string scales_name = module + ".scales";
  const std::string biases_name = module + ".biases";
  for (const char *name : {weight_name.c_str(), scales_name.c_str(), biases_name.c_str()}) {
    if (!file_->contains(name)) {
      return fail(error, "MLX affine module '" + module + "' is missing tensor '" + name + "' (required for row lookup)");
    }
  }
  const SafetensorInfo &weight = file_->info(weight_name);
  const SafetensorInfo &scales = file_->info(scales_name);
  const SafetensorInfo &biases = file_->info(biases_name);
  if (weight.dtype != "U32" || weight.shape.size() != 2 || weight.shape[0] <= 0 || weight.shape[1] <= 0) {
    return fail(error, "MLX affine tensor '" + weight_name + "' is not a valid 2-D packed U32 tensor");
  }
  const std::int64_t rows = weight.shape[0];
  const std::int64_t packed_cols = weight.shape[1];
  if (row < 0 || row >= rows) return fail(error, "row lookup out of range for tensor '" + weight_name + "'");
  if ((packed_cols * 32) % rule.bits != 0) return fail(error, "MLX affine tensor '" + weight_name + "' packed width mismatch");
  const std::int64_t cols = packed_cols * 32 / rule.bits;
  if (cols <= 0 || cols % rule.group_size != 0) return fail(error, "MLX affine module '" + module + "' input dimension not divisible by group_size");
  GemmaMlxFloatEncoding encoding = GemmaMlxFloatEncoding::kF32;
  if (!float_encoding_for_dtype(scales.dtype, &encoding) || biases.dtype != scales.dtype) {
    return fail(error, "MLX affine tensor '" + scales_name + "'/'" + biases_name + "' have unsupported or mismatched dtypes");
  }
  const std::int64_t groups = cols / rule.group_size;
  const std::vector<std::int64_t> stats_shape = {rows, groups};
  if (scales.shape != stats_shape || biases.shape != stats_shape) {
    return fail(error, "MLX affine scales/biases for module '" + module + "' have unexpected shape (expected " +
                           shape_string(stats_shape) + ")");
  }
  const std::size_t row_bytes = static_cast<std::size_t>(packed_cols) * 4u;
  const std::size_t stats_row_bytes = static_cast<std::size_t>(groups) * float_element_bytes(encoding);
  const SafetensorsFile::RawTensorView weight_view = file_->raw_view(weight_name);
  const SafetensorsFile::RawTensorView scales_view = file_->raw_view(scales_name);
  const SafetensorsFile::RawTensorView biases_view = file_->raw_view(biases_name);
  if (weight_view.bytes != static_cast<std::size_t>(rows) * row_bytes ||
      scales_view.bytes != static_cast<std::size_t>(rows) * stats_row_bytes ||
      biases_view.bytes != static_cast<std::size_t>(rows) * stats_row_bytes) {
    return fail(error, "MLX affine tensor byte size mismatch for module '" + module + "'");
  }
  return gemma_mlx_decode_affine(module, rule.bits, rule.group_size, 1, cols,
                                 weight_view.data + static_cast<std::size_t>(row) * row_bytes, row_bytes,
                                 scales_view.data + static_cast<std::size_t>(row) * stats_row_bytes, stats_row_bytes,
                                 biases_view.data + static_cast<std::size_t>(row) * stats_row_bytes, stats_row_bytes,
                                 encoding, out, error);
}

bool WemmWeightSource::to_float32(const std::string &name, std::vector<float> *out, std::string *error) const {
  if (gguf_ != nullptr) {
    const WemmGgufTensorMapping *mapping = wemm_gguf_find_by_canonical(name);
    if (mapping == nullptr) {
      return fail(error, "WeMM GGUF text pack has no canonical tensor mapping for '" + name + "'");
    }
    std::vector<float> values;
    if (!wemm_gguf_decode_tensor(*gguf_, *mapping, &values, error)) return false;
    if (out != nullptr) *out = std::move(values);
    if (error != nullptr) error->clear();
    return true;
  }
  const std::string suffix = ".weight";
  if (name.size() > suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
    const std::string module = name.substr(0, name.size() - suffix.size());
    const WemmMlxModuleQuantization *rule = find_rule(module);
    if (rule != nullptr && rule->quantized) return decode_quantized(module, *rule, out, error);
  }
  if (!file_->contains(name)) return fail(error, "model.safetensors is missing tensor '" + name + "'");
  const SafetensorInfo &info = file_->info(name);
  if (info.dtype != "BF16" && info.dtype != "F32" && info.dtype != "F16") {
    if (info.dtype == "U32") {
      return fail(error, family_label() + " tensor '" + name +
                             "' has packed U32 dtype but config.quantization does not enable quantization for module '" +
                             name.substr(0, name.size() - suffix.size()) + "'");
    }
    return fail(error, "tensor '" + name + "' has unsupported dtype '" + info.dtype + "'");
  }
  try {
    *out = file_->to_float32(name);
  } catch (const std::exception &e) {
    return fail(error, e.what());
  }
  if (error != nullptr) error->clear();
  return true;
}

bool WemmWeightSource::row_to_float32(const std::string &name, std::int64_t row, std::vector<float> *out,
                                      std::string *error) const {
  if (gguf_ != nullptr) {
    const WemmGgufTensorMapping *mapping = wemm_gguf_find_by_canonical(name);
    if (mapping == nullptr) {
      return fail(error, "WeMM GGUF text pack has no canonical tensor mapping for '" + name + "'");
    }
    if (mapping->canonical_shape.size() != 2) {
      return fail(error, "WeMM GGUF tensor '" + mapping->gguf + "' row lookup requires a 2-D tensor");
    }
    const std::int64_t rows = mapping->canonical_shape[0];
    const std::int64_t cols = mapping->canonical_shape[1];
    if (row < 0 || row >= rows) {
      return fail(error, "row " + std::to_string(row) + " is out of range for tensor '" + mapping->gguf + "'");
    }
    if (mapping->transform != WemmGgufTensorMapping::Transform::kNone) {
      std::vector<float> values;
      if (!wemm_gguf_decode_tensor(*gguf_, *mapping, &values, error)) return false;
      const std::size_t cols_u = static_cast<std::size_t>(cols);
      if (out != nullptr) {
        out->assign(values.begin() + static_cast<std::size_t>(row) * cols_u,
                    values.begin() + static_cast<std::size_t>(row + 1) * cols_u);
      }
      if (error != nullptr) error->clear();
      return true;
    }
    const gguf::TensorInfo *info = gguf_->find_tensor(mapping->gguf);
    if (info == nullptr) {
      return fail(error, "WeMM GGUF text pack is missing tensor '" + mapping->gguf + "' (canonical '" + name + "')");
    }
    if (!wemm_gguf_validate_tensor(*mapping, *info, error)) return false;
    const std::uint8_t *base = gguf_->tensor_bytes(*info);
    std::vector<float> values;
    if (cols <= 0) return fail(error, "WeMM GGUF tensor '" + mapping->gguf + "' has invalid row width");
    const std::uint64_t cols_u = static_cast<std::uint64_t>(cols);
    if (info->ggml_type == 0) {
      const std::uint64_t stride = cols_u * 4ull;
      values.resize(static_cast<std::size_t>(cols));
      for (std::int64_t i = 0; i < cols; ++i) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, base + static_cast<std::uint64_t>(row) * stride + static_cast<std::uint64_t>(i) * 4ull, 4);
        std::memcpy(&values[static_cast<std::size_t>(i)], &bits, 4);
      }
    } else if (info->ggml_type == 1 || info->ggml_type == 30) {
      const std::uint64_t stride = cols_u * 2ull;
      values.resize(static_cast<std::size_t>(cols));
      for (std::int64_t i = 0; i < cols; ++i) {
        const std::uint8_t *p = base + static_cast<std::uint64_t>(row) * stride + static_cast<std::uint64_t>(i) * 2ull;
        const std::uint16_t bits = static_cast<std::uint16_t>(p[0] | (static_cast<std::uint16_t>(p[1]) << 8));
        if (info->ggml_type == 1) {
          values[static_cast<std::size_t>(i)] = float16_bits_to_float(bits);
        } else {
          const std::uint32_t widened = static_cast<std::uint32_t>(bits) << 16;
          float value = 0.0f;
          std::memcpy(&value, &widened, 4);
          values[static_cast<std::size_t>(i)] = value;
        }
      }
    } else if (info->ggml_type == 8) {
      if (cols_u % gguf::kQ8_0BlockElements != 0) {
        return fail(error, "WeMM GGUF tensor '" + mapping->gguf + "' Q8_0 row width is not block aligned");
      }
      const std::uint64_t blocks = cols_u / gguf::kQ8_0BlockElements;
      const std::uint64_t stride = blocks * gguf::kQ8_0BlockBytes;
      std::string decode_error;
      if (!gguf::q8_0_dequantize(base + static_cast<std::uint64_t>(row) * stride, stride, cols_u, &values, &decode_error)) {
        return fail(error, "tensor '" + info->name + "' row decode failed: " + decode_error);
      }
    } else if (gguf::is_k_quant_type(info->ggml_type)) {
      if (cols_u % gguf::kKQuantBlockElements != 0) {
        return fail(error, "WeMM GGUF tensor '" + mapping->gguf + "' K-quant row width is not super-block aligned");
      }
      const std::uint64_t blocks = cols_u / gguf::kKQuantBlockElements;
      const std::uint64_t stride = blocks * gguf::k_quant_block_bytes(info->ggml_type);
      std::string decode_error;
      if (!gguf::k_quant_dequantize(info->ggml_type, base + static_cast<std::uint64_t>(row) * stride, stride, cols_u,
                                    &values, &decode_error)) {
        return fail(error, "tensor '" + info->name + "' row decode failed: " + decode_error);
      }
    } else {
      return fail(error, "tensor '" + info->name + "' has unsupported GGML type " + info->type_name + " for row lookup");
    }
    if (out != nullptr) *out = std::move(values);
    if (error != nullptr) error->clear();
    return true;
  }
  const std::string suffix = ".weight";
  if (name.size() > suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
    const std::string module = name.substr(0, name.size() - suffix.size());
    const WemmMlxModuleQuantization *rule = find_rule(module);
    if (rule != nullptr && rule->quantized) return decode_quantized_row(module, *rule, row, out, error);
  }
  try {
    *out = file_->row_to_float32(name, row);
  } catch (const std::exception &e) {
    return fail(error, e.what());
  }
  if (error != nullptr) error->clear();
  return true;
}

bool WemmWeightSource::validate_quantized_tensor(const std::string &module,
                                                 const WemmMlxModuleQuantization &rule,
                                                 const std::vector<std::int64_t> &expected_shape,
                                                 std::string *error) const {
  if (!rule.mode.empty() && rule.mode != "affine" && rule.mode != "mxfp4" && rule.mode != "mxfp8" &&
      rule.mode != "nvfp4") {
    return fail(error, "MLX module '" + module + "' has unsupported mode '" + rule.mode + "'");
  }
  if (rule.mode == "nvfp4") {
    Nvfp4Layout layout;
    if (!resolve_nvfp4_layout(*file_, module, rule, &expected_shape, &layout, error)) return false;
    const SafetensorsFile::RawTensorView weight_view = file_->raw_view(layout.weight_name);
    const SafetensorsFile::RawTensorView scales_view = file_->raw_view(layout.scales_name);
    for (std::int64_t row = 0; row < layout.rows; ++row) {
      const std::uint8_t *row_scales = scales_view.data + static_cast<std::size_t>(row) * layout.scale_row_bytes;
      for (std::int64_t group = 0; group < layout.groups; ++group) {
        const std::uint8_t scale_code = row_scales[group];
        if (scale_code == 0x7F || scale_code == 0xFF) {
          char code_text[8];
          std::snprintf(code_text, sizeof(code_text), "0x%02X", static_cast<unsigned>(scale_code));
          return fail(error, "MLX nvfp4 tensor '" + layout.scales_name +
                                 "' contains invalid E4M3FN NaN scale code " + code_text + " at row " +
                                 std::to_string(row) + " group " + std::to_string(group));
        }
      }
    }
    // Plain NVFP4 values are bounded by 6 * 448 = 2688 and always finite.
    // With a valid finite global_scale the magnitude is bounded by
    // global_scale; only values near FLT_MAX can overflow when rounded to
    // float32, so run the shared T18b decoder for those edge cases.
    const bool overflow_suspect = layout.has_global_scale &&
                                  layout.global_scale_value > std::numeric_limits<float>::max() / 2.0f;
    if (overflow_suspect) {
      std::vector<float> ignored;
      std::string decode_error;
      const float *global_scale = &layout.global_scale_value;
      if (!gemma_mlx_decode_nvfp4(module, rule.bits, rule.group_size, layout.rows, layout.cols,
                                  weight_view.data, weight_view.bytes, scales_view.data, scales_view.bytes,
                                  global_scale, &ignored, &decode_error)) {
        return fail(error, decode_error);
      }
    }
    if (error != nullptr) error->clear();
    return true;
  }
  if (rule.mode == "mxfp4" || rule.mode == "mxfp8") {
    MxfpLayout layout;
    if (!resolve_mxfp_layout(*file_, module, rule, &expected_shape, &layout, error)) return false;
    const SafetensorsFile::RawTensorView weight_view = file_->raw_view(layout.weight_name);
    const SafetensorsFile::RawTensorView scales_view = file_->raw_view(layout.scales_name);
    const bool mxfp4 = rule.mode == "mxfp4";
    bool overflow_suspect = false;
    for (std::int64_t row = 0; row < layout.rows; ++row) {
      const std::uint8_t *row_scales = scales_view.data + static_cast<std::size_t>(row) * layout.scale_row_bytes;
      const std::uint8_t *row_weight = weight_view.data + static_cast<std::size_t>(row) * layout.weight_row_bytes;
      for (std::int64_t group = 0; group < layout.groups; ++group) {
        const std::uint8_t scale_code = row_scales[group];
        if (scale_code == 0xFF) {
          return fail(error, "MLX " + rule.mode + " tensor '" + layout.scales_name +
                                 "' contains invalid E8M0 NaN scale code 0xFF at row " + std::to_string(row) +
                                 " group " + std::to_string(group));
        }
        if (!mxfp4) {
          const std::size_t base = static_cast<std::size_t>(group) * 32u;
          for (std::size_t within = 0; within < 32u; ++within) {
            const std::uint8_t code = row_weight[base + within];
            if (code == 0x7F || code == 0xFF) {
              char code_text[8];
              std::snprintf(code_text, sizeof(code_text), "0x%02X", code);
              return fail(error, "MLX " + rule.mode + " tensor '" + layout.weight_name +
                                     "' contains invalid E4M3 NaN code " + code_text + " at row " +
                                     std::to_string(row) + " col " +
                                     std::to_string(group * 32 + static_cast<std::int64_t>(within)));
            }
          }
        }
        if ((!mxfp4 && scale_code >= 247) || (mxfp4 && scale_code >= 253)) overflow_suspect = true;
      }
    }
    if (overflow_suspect) {
      std::vector<float> ignored;
      std::string decode_error;
      if (!gemma_mlx_decode_mxfp(module, rule.mode, rule.bits, rule.group_size, layout.rows, layout.cols,
                                 weight_view.data, weight_view.bytes, scales_view.data, scales_view.bytes, &ignored,
                                 &decode_error)) {
        return fail(error, decode_error);
      }
    }
    if (error != nullptr) error->clear();
    return true;
  }

  const std::string context = "MLX affine module '" + module + "'";
  const std::string settings = "bits=" + std::to_string(rule.bits) + ", group_size=" +
                               std::to_string(rule.group_size);
  if (expected_shape.size() != 2) {
    return fail(error, context + " quantized weight '" + module + ".weight' must be 2-D, canonical shape is " +
                           shape_string(expected_shape));
  }
  const std::int64_t rows = expected_shape[0];
  const std::int64_t cols = expected_shape[1];
  if (rows <= 0 || cols <= 0) {
    return fail(error, context + " has invalid canonical shape " + shape_string(expected_shape));
  }
  if (cols % rule.group_size != 0) {
    return fail(error, context + " input dimension " + std::to_string(cols) +
                           " is not divisible by group_size=" + std::to_string(rule.group_size) + " (" + settings + ")");
  }
  if ((cols * rule.bits) % 32 != 0) {
    return fail(error, context + " packed width is not a whole number of U32 words (" + settings + ")");
  }
  const std::int64_t groups = cols / rule.group_size;
  const std::int64_t packed_cols = cols * rule.bits / 32;
  const std::vector<std::int64_t> weight_shape = {rows, packed_cols};
  const std::vector<std::int64_t> stats_shape = {rows, groups};
  auto require = [&](const char *suffix_name, const std::string &tensor_name,
                     const std::vector<std::int64_t> &shape, bool stats) -> const SafetensorInfo * {
    if (!file_->contains(tensor_name)) {
      (void)fail(error, context + " is missing tensor '" + tensor_name + "' (" + std::string(suffix_name) +
                            " required for " + settings + ")");
      return nullptr;
    }
    const SafetensorInfo &info = file_->info(tensor_name);
    if (!stats) {
      if (info.dtype != "U32") {
        (void)fail(error, "MLX affine tensor '" + tensor_name + "' has dtype '" + info.dtype +
                              "' (expected U32 packed uint32 for " + settings + ")");
        return nullptr;
      }
    } else {
      GemmaMlxFloatEncoding encoding;
      if (!float_encoding_for_dtype(info.dtype, &encoding)) {
        (void)fail(error, "MLX affine tensor '" + tensor_name + "' has dtype '" + info.dtype +
                              "' (expected F32, F16 or BF16)");
        return nullptr;
      }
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
    return fail(error, "MLX affine tensors '" + module + ".scales' and '" + module +
                           ".biases' have different dtypes '" + scales->dtype + "' and '" + biases->dtype + "'");
  }
  GemmaMlxFloatEncoding encoding = GemmaMlxFloatEncoding::kF32;
  (void)float_encoding_for_dtype(scales->dtype, &encoding);
  const std::uint64_t expected_weight_bytes = static_cast<std::uint64_t>(rows) * packed_cols * 4ull;
  const std::uint64_t expected_stats_bytes =
      static_cast<std::uint64_t>(rows) * groups * float_element_bytes(encoding);
  if (weight->nbytes != expected_weight_bytes) {
    return fail(error, "MLX affine tensor '" + module + ".weight' byte size " + std::to_string(weight->nbytes) +
                           " does not match expected " + std::to_string(expected_weight_bytes) + " (" + settings + ")");
  }
  if (scales->nbytes != expected_stats_bytes || biases->nbytes != expected_stats_bytes) {
    return fail(error, "MLX affine scales/biases byte size does not match expected " +
                           std::to_string(expected_stats_bytes) + " for module '" + module + "' (" + settings + ")");
  }
  const SafetensorsFile::RawTensorView scales_view = file_->raw_view(module + ".scales");
  const SafetensorsFile::RawTensorView biases_view = file_->raw_view(module + ".biases");
  if (!stats_finite(scales_view.data, static_cast<std::size_t>(rows * groups), encoding)) {
    return fail(error, "MLX affine tensor '" + module + ".scales' contains non-finite value(s)");
  }
  if (!stats_finite(biases_view.data, static_cast<std::size_t>(rows * groups), encoding)) {
    return fail(error, "MLX affine tensor '" + module + ".biases' contains non-finite value(s)");
  }
  if (error != nullptr) error->clear();
  return true;
}

bool WemmWeightSource::validate_tensor(const std::string &name,
                                        const std::vector<std::int64_t> &expected_shape,
                                        std::string *error) const {
  if (gguf_ != nullptr) {
    const WemmGgufTensorMapping *mapping = wemm_gguf_find_by_canonical(name);
    if (mapping == nullptr) {
      return fail(error, "WeMM GGUF text pack has no canonical tensor mapping for '" + name + "'");
    }
    if (mapping->canonical_shape != expected_shape) {
      return fail(error, "WeMM GGUF tensor '" + mapping->gguf + "' has canonical shape " +
                             shape_string(mapping->canonical_shape) + ", expected " + shape_string(expected_shape));
    }
    const gguf::TensorInfo *info = gguf_->find_tensor(mapping->gguf);
    if (info == nullptr) {
      return fail(error, "WeMM GGUF text pack is missing tensor '" + mapping->gguf + "' (canonical '" + name + "')");
    }
    return wemm_gguf_validate_tensor(*mapping, *info, error);
  }
  const std::string suffix = ".weight";
  const bool is_weight = name.size() > suffix.size() &&
                         name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
  const std::string module = is_weight ? name.substr(0, name.size() - suffix.size()) : std::string();
  const WemmMlxModuleQuantization *rule = module.empty() ? nullptr : find_rule(module);
  if (rule != nullptr && rule->quantized) return validate_quantized_tensor(module, *rule, expected_shape, error);
  if (rule != nullptr && !rule->quantized) {
    for (const char *stats_suffix : {".scales", ".biases", ".global_scale"}) {
      const std::string stray = module + stats_suffix;
      if (file_->contains(stray)) {
        return fail(error, family_label() + " module '" + module +
                               "' is not quantized by config.quantization but model.safetensors contains tensor '" +
                               stray + "'");
      }
    }
  }
  if (!file_->contains(name)) return fail(error, "model.safetensors is missing tensor '" + name + "'");
  const SafetensorInfo &info = file_->info(name);
  if (info.dtype == "U32") {
    const std::string family = family_label();
    if (rule != nullptr) {
      return fail(error, family + " tensor '" + name +
                             "' has packed U32 dtype but config.quantization does not enable quantization for module '" +
                             module + "'");
    }
    return fail(error, "model.safetensors tensor '" + name + "' has packed U32 dtype but " +
                           (family == "MLX affine" ? "config.json has no MLX affine quantization settings enabling module '"
                                                   : "config.json has no MLX quantization settings enabling module '") +
                           module + "'");
  }
  if (info.dtype != "BF16" && info.dtype != "F32" && info.dtype != "F16") {
    return fail(error, family_label() + " tensor '" + name + "' has unsupported dtype '" + info.dtype +
                           "' (expected U32 packed weight with config.quantization, or BF16/F32/F16 high-precision weight)");
  }
  if (info.shape != expected_shape) {
    return fail(error, family_label() + " tensor '" + name + "' has shape " + shape_string(info.shape) + ", expected " +
                           shape_string(expected_shape));
  }
  std::size_t elements = 1;
  for (const std::int64_t dim : expected_shape) elements *= static_cast<std::size_t>(dim);
  const std::size_t element_bytes = info.dtype == "F32" ? 4 : 2;
  if (info.nbytes != elements * element_bytes) {
    return fail(error, family_label() + " tensor '" + name + "' byte size " + std::to_string(info.nbytes) +
                           " does not match expected " + std::to_string(elements * element_bytes));
  }
  if (error != nullptr) error->clear();
  return true;
}

bool WemmWeightSource::validate_inventory(const WemmConfig &config, bool reject_non_text,
                                          std::string *error) const {
  if (reject_non_text) {
    const std::string family = family_label();
    for (const std::string &name : file_->names()) {
      if (name.rfind("model.language_model.", 0) != 0) {
        return fail(error, family + " WeMM text package contains unsupported non-text tensor '" + name +
                               "'; T27 imports text-trunk packages only (vision/audio towers are not supported for MLX sources)");
      }
      const std::string suffix = ".weight";
      const bool is_weight = name.size() > suffix.size() &&
                             name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
      const std::string module = is_weight ? name.substr(0, name.size() - suffix.size()) : std::string();
      const WemmMlxModuleQuantization *rule = module.empty() ? nullptr : find_rule(module);
      if (name.size() > 7 && (name.compare(name.size() - 7, 7, ".scales") == 0 ||
                              name.compare(name.size() - 7, 7, ".biases") == 0)) {
        const std::string base = name.substr(0, name.size() - 7);
        const WemmMlxModuleQuantization *stats_rule = find_rule(base);
        if (stats_rule == nullptr || !stats_rule->quantized) {
          return fail(error, "model.safetensors contains stray " + family + " stats tensor '" + name +
                                 "' for module '" + base + "' that is not quantized by config.quantization");
        }
        if (name.compare(name.size() - 7, 7, ".biases") == 0 &&
            (stats_rule->mode == "mxfp4" || stats_rule->mode == "mxfp8" || stats_rule->mode == "nvfp4")) {
          return fail(error, "unexpected biases tensor '" + name + "' for MLX " + stats_rule->mode +
                                 " module '" + base + "' (" +
                                 (stats_rule->mode == "nvfp4" ? "nvfp4 mode carries no biases"
                                                              : "MXFP modes carry no biases") + ")");
        }
      }
      if (name.size() > 13 && name.compare(name.size() - 13, 13, ".global_scale") == 0) {
        const std::string base = name.substr(0, name.size() - 13);
        const WemmMlxModuleQuantization *stats_rule = find_rule(base);
        if (stats_rule == nullptr || !stats_rule->quantized) {
          return fail(error, "model.safetensors contains stray " + family + " stats tensor '" + name +
                                 "' for module '" + base + "' that is not quantized by config.quantization");
        }
        // MXFP modules keep their module-level "unexpected tensor ... MXFP modes
        // carry no biases or global_scale" diagnostic from resolve_mxfp_layout.
        if (stats_rule->mode == "mxfp4" || stats_rule->mode == "mxfp8") {
          // handled when the module weight is validated
        } else if (stats_rule->mode != "nvfp4") {
          return fail(error, "unexpected global_scale tensor '" + name + "' for MLX " + stats_rule->mode +
                                 " module '" + base + "' (global_scale is only supported for nvfp4 mode)");
        } else if (!stats_rule->global_scale) {
          return fail(error, "unexpected global_scale tensor '" + name + "' for MLX nvfp4 module '" + base +
                                 "' (config.quantization does not enable global_scale for this module)");
        }
      }
      if (file_->info(name).dtype == "U32" && (rule == nullptr || !rule->quantized)) {
        return fail(error, family + " tensor '" + name +
                               "' has packed U32 dtype but config.quantization does not enable quantization for module '" +
                               module + "'");
      }
    }
  }
  std::vector<std::pair<std::string, std::vector<std::int64_t>>> expected;
  const std::int64_t H = config.hidden_size;
  const std::int64_t I = config.intermediate_size;
  auto add1 = [&](const std::string &name, std::int64_t a) { expected.push_back({name, {a}}); };
  auto add2 = [&](const std::string &name, std::int64_t a, std::int64_t b) { expected.push_back({name, {a, b}}); };
  auto add3 = [&](const std::string &name, std::int64_t a, std::int64_t b, std::int64_t c) {
    expected.push_back({name, {a, b, c}});
  };
  add2("model.language_model.embed_tokens.weight", config.vocab_size, H);
  const std::int64_t key_heads = config.linear_num_key_heads;
  const std::int64_t key_head_dim = config.linear_key_head_dim;
  const std::int64_t value_heads = config.linear_num_value_heads;
  const std::int64_t value_head_dim = config.linear_value_head_dim;
  const std::int64_t key_dim = key_heads * key_head_dim;
  const std::int64_t value_dim = value_heads * value_head_dim;
  const std::int64_t conv_dim = key_dim * 2 + value_dim;
  const std::int64_t q_heads = config.num_attention_heads;
  const std::int64_t kv_heads = config.num_key_value_heads;
  const std::int64_t attn_head_dim = config.head_dim;
  const std::int64_t q_out = q_heads * attn_head_dim * 2;
  const std::int64_t kv_out = kv_heads * attn_head_dim;
  const std::int64_t q_stride = q_heads * attn_head_dim;
  for (int li = 0; li < config.num_hidden_layers; ++li) {
    const std::string base = "model.language_model.layers." + std::to_string(li) + ".";
    const std::string &type = config.layer_types[static_cast<std::size_t>(li)];
    add1(base + "input_layernorm.weight", H);
    add1(base + "post_attention_layernorm.weight", H);
    add2(base + "mlp.gate_proj.weight", I, H);
    add2(base + "mlp.up_proj.weight", I, H);
    add2(base + "mlp.down_proj.weight", H, I);
    if (type == "linear_attention") {
      add2(base + "linear_attn.in_proj_qkv.weight", conv_dim, H);
      add2(base + "linear_attn.in_proj_z.weight", value_dim, H);
      add2(base + "linear_attn.in_proj_b.weight", value_heads, H);
      add2(base + "linear_attn.in_proj_a.weight", value_heads, H);
      add2(base + "linear_attn.out_proj.weight", H, value_dim);
      add3(base + "linear_attn.conv1d.weight", conv_dim, 1, config.linear_conv_kernel_dim);
      add1(base + "linear_attn.A_log", value_heads);
      add1(base + "linear_attn.dt_bias", value_heads);
      add1(base + "linear_attn.norm.weight", value_head_dim);
    } else {
      add2(base + "self_attn.q_proj.weight", q_out, H);
      add2(base + "self_attn.k_proj.weight", kv_out, H);
      add2(base + "self_attn.v_proj.weight", kv_out, H);
      add2(base + "self_attn.o_proj.weight", H, q_stride);
      add1(base + "self_attn.q_norm.weight", attn_head_dim);
      add1(base + "self_attn.k_norm.weight", attn_head_dim);
    }
  }
  add1("model.language_model.norm.weight", H);
  for (const auto &entry : expected) {
    if (!validate_tensor(entry.first, entry.second, error)) return false;
  }
  if (error != nullptr) error->clear();
  return true;
}

bool WemmWeightSource::validate_mlx_inventory(const WemmConfig &config, std::string *error) const {
  return validate_inventory(config, mlx_, error);
}

bool WemmWeightSource::validate_dense_inventory(const WemmConfig &config, std::string *error) const {
  return validate_inventory(config, false, error);
}

bool WemmWeightSource::validate_gguf_inventory(const WemmConfig &config, std::string *error) const {
  (void)config;
  if (gguf_ == nullptr) return fail(error, "WeMM GGUF inventory validation requires a GGUF-backed weight source");
  return wemm_gguf_validate_inventory(*gguf_, error);
}

}  // namespace ghostane
