#include "gemma_mlx_converter.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "json_dom.h"
#include "wemm_weights.h"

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

// Parses one {group_size, bits, mode} rule (top-level defaults or a per-module
// override object). mode defaults to "affine" when omitted, matching
// mlx.nn.QuantizedLinear.to_quantized; non-affine modes are out of T17 scope.
bool parse_affine_rule(const Json &object, const std::string &context, bool allow_unknown_extra, int *bits,
                       int *group_size, std::string *mode, std::string *error) {
  if (!object.is_object()) return fail(error, context + " must be a JSON object");
  std::string mode_value = "affine";
  if (const Json *mode_field = object.find("mode"); mode_field != nullptr) {
    if (!mode_field->is_string()) return fail(error, context + ".mode must be a string (\"affine\")");
    mode_value = mode_field->as_string();
    if (mode_value != "affine") {
      return fail(error, "unsupported MLX quantization mode '" + mode_value + "' in " + context +
                             " (only 'affine' is supported)");
    }
  }
  long long bits_value = 0;
  long long group_value = 0;
  if (!json_integer(object, "bits", context, &bits_value, error)) return false;
  if (!supported_bits(static_cast<int>(bits_value))) {
    return fail(error, "unsupported MLX affine bits=" + std::to_string(bits_value) + " in " + context +
                           " (supported bits: 2, 3, 4, 5, 6, 8)");
  }
  if (!json_integer(object, "group_size", context, &group_value, error)) return false;
  if (!supported_group_size(static_cast<int>(group_value))) {
    return fail(error, "unsupported MLX affine group_size=" + std::to_string(group_value) + " in " + context +
                           " (supported group_size: 32, 64, 128)");
  }
  if (!allow_unknown_extra) {
    for (const auto &entry : object.as_object()) {
      if (entry.first != "bits" && entry.first != "group_size" && entry.first != "mode") {
        return fail(error, context + " has unsupported field '" + entry.first + "' (expected bits, group_size, mode)");
      }
    }
  }
  *bits = static_cast<int>(bits_value);
  *group_size = static_cast<int>(group_value);
  *mode = mode_value;
  return true;
}

bool ignored_quantization_namespace(const std::string &key) {
  static const char *kPrefixes[] = {"vision_tower.", "audio_tower.", "embed_vision.", "embed_audio."};
  for (const char *prefix : kPrefixes) {
    if (key.rfind(prefix, 0) == 0) return true;
  }
  return false;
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
  for (const GemmaMlxModuleQuantization &entry : plan.modules) {
    if (entry.module == module) return &entry;
  }
  return nullptr;
}

class MlxAffineWeightSource final : public GemmaWeightSource {
 public:
  MlxAffineWeightSource(const SafetensorsFile &file, const GemmaMlxQuantizationPlan &plan)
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
    out->dtype = "F32";
    out->shape = expected_shape;
    return true;
  }

  bool describe_high_precision(const GemmaMlxModuleQuantization *rule, const std::string &module,
                               const std::string &name, const std::vector<std::int64_t> &expected_shape,
                               GemmaTensorDescriptor *out, std::string *error) const {
    if (rule != nullptr) {
      for (const char *suffix : {".scales", ".biases"}) {
        const std::string stray = module + suffix;
        if (file_.contains(stray)) {
          return fail(error, "MLX affine module '" + module +
                                 "' is not quantized by config.quantization but model.safetensors contains tensor '" +
                                 stray + "'");
        }
      }
    }
    if (!file_.contains(name)) {
      return fail(error, "MLX affine model.safetensors is missing tensor '" + name + "'");
    }
    const SafetensorInfo &info = file_.info(name);
    if (info.dtype != "BF16" && info.dtype != "F32" && info.dtype != "F16") {
      if (info.dtype == "U32" && rule != nullptr) {
        return fail(error, "MLX affine tensor '" + name +
                               "' has packed U32 dtype but config.quantization does not enable quantization for module '" +
                               module + "'");
      }
      return fail(error, "MLX affine tensor '" + name + "' has unsupported dtype '" + info.dtype +
                             "' (expected U32 packed weight with config.quantization, or BF16/F32/F16 high-precision weight)");
    }
    if (info.shape != expected_shape) {
      return fail(error, "MLX affine tensor '" + name + "' has shape " + shape_string(info.shape) + ", expected " +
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
  Json details = Json::object();
  details.set("format", Json("mlx-affine"));
  details.set("mode", Json(plan.mode));
  details.set("source_dtype", Json(plan.source_dtype));
  Json default_rule = Json::object();
  default_rule.set("bits", Json(plan.default_bits));
  default_rule.set("group_size", Json(plan.default_group_size));
  default_rule.set("mode", Json(plan.mode));
  details.set("default_rule", std::move(default_rule));
  std::map<std::string, int> scheme_counts;
  Json modules = Json::array();
  Json high_precision = Json::array();
  int quantized_count = 0;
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
    ++scheme_counts[std::to_string(entry.bits) + "bit-g" + std::to_string(entry.group_size)];
    Json item = Json::object();
    item.set("module", Json(entry.module));
    item.set("bits", Json(entry.bits));
    item.set("group_size", Json(entry.group_size));
    item.set("mode", Json("affine"));
    item.set("listed_override", Json(entry.listed));
    const std::pair<const char *, const char *> parts[] = {
        {"weight", ".weight"}, {"scales", ".scales"}, {"biases", ".biases"}};
    for (const auto &part : parts) {
      const SafetensorInfo &info = file.info(entry.module + part.second);
      if (std::string(part.first) == "weight") {
        item.set("weight_dtype", Json(info.dtype));
        item.set("weight_shape", shape_json(info.shape));
      } else if (std::string(part.first) == "scales") {
        item.set("scales_dtype", Json(info.dtype));
        item.set("scales_shape", shape_json(info.shape));
      } else {
        item.set("biases_dtype", Json(info.dtype));
        item.set("biases_shape", shape_json(info.shape));
      }
    }
    modules.push(std::move(item));
  }
  Json schemes = Json::object();
  for (const auto &entry : scheme_counts) schemes.set(entry.first, Json(entry.second));
  details.set("schemes", std::move(schemes));
  details.set("quantized_modules", Json(quantized_count));
  details.set("unquantized_quantizable_modules", Json(static_cast<long long>(high_precision.as_array().size())));
  details.set("canonical_text_tensors", Json(413));
  details.set("model_tensors", Json(413 + 2 * quantized_count));
  details.set("modules", std::move(modules));
  details.set("high_precision_modules", std::move(high_precision));
  details.set("note", Json("dequantized affine weights are decoded on the CPU in FP32 then encoded by the shared T14/T15 Core ML writer; no Python/MLX runtime is linked or invoked"));
  return details;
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
  if (!parse_affine_rule(*quantization, "config.quantization", true, &plan.default_bits,
                         &plan.default_group_size, &plan.mode, error)) {
    return false;
  }
  struct ModuleEntry {
    GemmaMlxModuleQuantization effective;
    bool override_object = false;
    std::string override_context;
  };
  for (const std::string &module : quantizable_modules()) {
    GemmaMlxModuleQuantization entry;
    entry.module = module;
    entry.quantized = true;
    entry.bits = plan.default_bits;
    entry.group_size = plan.default_group_size;
    plan.modules.push_back(std::move(entry));
  }
  for (const auto &item : quantization->as_object()) {
    const std::string &key = item.first;
    if (key == "group_size" || key == "bits" || key == "mode") continue;
    if (key == "quant_method") {
      if (!item.second.is_string() || (item.second.as_string() != "mlx" && item.second.as_string() != "affine")) {
        return fail(error, "config.quantization.quant_method must be \"mlx\" or \"affine\"");
      }
      continue;
    }
    bool known = false;
    for (GemmaMlxModuleQuantization &entry : plan.modules) {
      if (entry.module != key) continue;
      known = true;
      entry.listed = true;
      const std::string context = "config.quantization." + key;
      if (item.second.is_bool()) {
        if (!item.second.as_bool()) {
          entry.quantized = false;
          entry.bits = 0;
          entry.group_size = 0;
        }
      } else if (item.second.is_object()) {
        int bits = 0;
        int group_size = 0;
        std::string mode;
        if (!parse_affine_rule(item.second, context, false, &bits, &group_size, &mode, error)) return false;
        (void)mode;  // validated affine
        entry.quantized = true;
        entry.bits = bits;
        entry.group_size = group_size;
      } else {
        return fail(error, context + " must be false, true, or an object with group_size, bits and mode");
      }
      break;
    }
    if (known) continue;
    if (ignored_quantization_namespace(key)) continue;
    return fail(error, "unsupported config.quantization module key '" + key +
                           "': not an EmbeddingGemma 2 text-trunk quantizable module");
  }
  if (plan.quantized_modules() == 0) {
    return fail(error, "config.quantization marks no EmbeddingGemma 2 text-trunk module as quantized");
  }
  std::set<std::pair<int, int>> schemes;
  for (const GemmaMlxModuleQuantization &entry : plan.modules) {
    if (entry.quantized) schemes.insert({entry.bits, entry.group_size});
  }
  if (schemes.size() == 1) {
    const auto &scheme = *schemes.begin();
    plan.source_dtype = "mlx-affine-" + std::to_string(scheme.first) + "bit-g" + std::to_string(scheme.second);
  } else {
    plan.source_dtype = "mlx-affine-mixed";
  }
  if (out != nullptr) *out = std::move(plan);
  if (error != nullptr) error->clear();
  return true;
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
  for (const char *name : {"config.json", "model.safetensors", "tokenizer.json"}) {
    if (!regular_file(model_dir + "/" + name)) {
      return fail(error, "'" + model_dir + "': MLX affine source is missing '" + std::string(name) + "'");
    }
  }
  Json config;
  GemmaMlxQuantizationPlan plan;
  std::string plan_error;
  if (!load_quantization_plan(model_dir, &config, &plan, &plan_error)) {
    return fail(error, "'" + model_dir + "': " + plan_error);
  }
  try {
    const SafetensorsFile file = SafetensorsFile::open_readonly(model_dir + "/model.safetensors");
    const MlxAffineWeightSource source(file, plan);
    std::string validation_error;
    if (!validate_gemma_weight_source(config, source, &validation_error)) {
      return fail(error, "'" + model_dir + "/model.safetensors': " + validation_error);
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
  try {
    if (!dir_exists(model_dir)) throw std::runtime_error("'" + model_dir + "' is not a directory");
    for (const char *name : {"model.safetensors", "tokenizer.json"}) {
      if (!regular_file(model_dir + "/" + name)) {
        throw std::runtime_error("MLX affine source is missing '" + std::string(name) + "'");
      }
    }
    Json config;
    GemmaMlxQuantizationPlan plan;
    std::string plan_error;
    if (!load_quantization_plan(model_dir, &config, &plan, &plan_error)) throw std::runtime_error(plan_error);
    const SafetensorsFile file = SafetensorsFile::open_readonly(model_dir + "/model.safetensors");
    const MlxAffineWeightSource source(file, plan);
    std::string validation_error;
    if (!validate_gemma_weight_source(config, source, &validation_error)) {
      throw std::runtime_error(validation_error);
    }
    GemmaPackageOptions options;
    options.source_kind = "mlx-affine-directory";
    options.source_dtype = plan.source_dtype;
    options.tokenizer_source_path = model_dir + "/tokenizer.json";
    options.source_details = build_source_details(plan, file);
    return generate_gemma_package_from_source(config, source, options, output_dir, source_fingerprint, report, error);
  } catch (const std::exception &e) {
    if (error != nullptr) *error = std::string("Gemma MLX affine conversion failed: ") + e.what();
    return false;
  }
}

}  // namespace ghostane
