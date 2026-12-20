#include "gemma_safetensors_converter.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "json_dom.h"
#include "mlprogram_writer.h"
#include "gguf.h"
#include "gemma_w8a8_calibration.h"

namespace ghostane {
namespace {

namespace fs = std::filesystem;
namespace mlp = mlprogram;

constexpr const char *kPackageDirName = "EmbeddingGemma2Text.mlpackage";
constexpr const char *kFunctionName = "embed_64";
constexpr const char *kConversationReportName = "conversion_report.json";
constexpr int kBucket = 64;
constexpr int kHidden = 512;
constexpr int kEmbedding = 768;
constexpr int kHeads = 4;
constexpr int kSlots = 8;
constexpr int kVocab = 262144;
constexpr int kLayers = 24;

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

void write_text_file(const std::string &path, const std::string &content) {
  fs::create_directories(fs::path(path).parent_path());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("cannot write '" + path + "'");
  out.write(content.data(), static_cast<std::streamsize>(content.size()));
  if (!out) throw std::runtime_error("cannot write '" + path + "'");
}

std::string shape_string(const std::vector<std::int64_t> &shape) {
  std::string out = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i != 0) out += ", ";
    out += std::to_string(shape[i]);
  }
  return out + "]";
}

std::int64_t product(const std::vector<std::int64_t> &shape) {
  std::int64_t total = 1;
  for (const std::int64_t dim : shape) total *= dim;
  return total;
}

struct LayerArch {
  bool sliding = true;
  int head_dim = 256;
  int kv_heads = 2;
  double rope_theta = 10000.0;
};

struct Architecture {
  int layers = kLayers;
  int hidden = kHidden;
  int embedding_dim = kEmbedding;
  int num_heads = kHeads;
  int intermediate = 2048;
  int vocab = kVocab;
  int sliding_window = 512;
  double rms_norm_eps = 1e-6;
  std::vector<LayerArch> layer_arch;
  Json config;
};

const Json &member(const Json &object, const char *key, const std::string &context) {
  if (!object.is_object()) throw std::runtime_error(context + " must be a JSON object");
  const Json *value = object.find(key);
  if (value == nullptr) throw std::runtime_error(context + " is missing field '" + key + "'");
  return *value;
}

std::string string_field(const Json &object, const char *key, const std::string &context) {
  const Json &value = member(object, key, context);
  if (!value.is_string()) throw std::runtime_error(context + "." + key + " must be a string");
  return value.as_string();
}

long long int_field(const Json &object, const char *key, const std::string &context) {
  const Json &value = member(object, key, context);
  if (!value.is_number()) throw std::runtime_error(context + "." + key + " must be a number");
  return value.as_int64();
}

double number_field(const Json &object, const char *key, const std::string &context) {
  const Json &value = member(object, key, context);
  if (!value.is_number()) throw std::runtime_error(context + "." + key + " must be a number");
  return value.as_number();
}

void require_equal(long long found, long long expected, const char *name) {
  if (found != expected) {
    throw std::runtime_error(std::string("unsupported EmbeddingGemma 2 architecture: ") + name + "=" +
                             std::to_string(found) + " (expected " + std::to_string(expected) + ")");
  }
}

Architecture parse_architecture(const Json &config) {
  Architecture arch;
  arch.config = config;
  const std::string context = "config";
  const std::string model_type = string_field(config, "model_type", context);
  if (model_type != "embedding_gemma2" && model_type != "embeddinggemma2") {
    throw std::runtime_error("unsupported architecture: config.model_type='" + model_type +
                             "' (expected 'embedding_gemma2')");
  }
  if (const Json *architectures = config.find("architectures"); architectures != nullptr &&
      architectures->is_array()) {
    bool matched = false;
    for (const Json &item : architectures->as_array()) {
      if (item.is_string() && item.as_string() == "EmbeddingGemma2Model") matched = true;
    }
    if (!matched) {
      throw std::runtime_error("unsupported architecture: config.architectures does not contain EmbeddingGemma2Model");
    }
  }
  const Json &tc = member(config, "text_config", context);
  const std::string tc_context = "config.text_config";
  const std::string text_type = string_field(tc, "model_type", tc_context);
  if (text_type != "embedding_gemma2_text" && text_type != "embeddinggemma2_text") {
    throw std::runtime_error("unsupported architecture: config.text_config.model_type='" + text_type +
                             "' (expected 'embedding_gemma2_text')");
  }
  arch.layers = static_cast<int>(int_field(tc, "num_hidden_layers", tc_context));
  require_equal(arch.layers, kLayers, "num_hidden_layers");
  arch.hidden = static_cast<int>(int_field(tc, "hidden_size", tc_context));
  require_equal(arch.hidden, kHidden, "hidden_size");
  arch.embedding_dim = static_cast<int>(int_field(tc, "embedding_dim", tc_context));
  require_equal(arch.embedding_dim, kEmbedding, "embedding_dim");
  arch.num_heads = static_cast<int>(int_field(tc, "num_attention_heads", tc_context));
  require_equal(arch.num_heads, kHeads, "num_attention_heads");
  arch.intermediate = static_cast<int>(int_field(tc, "intermediate_size", tc_context));
  require_equal(arch.intermediate, 2048, "intermediate_size");
  arch.vocab = static_cast<int>(int_field(tc, "vocab_size", tc_context));
  require_equal(arch.vocab, kVocab, "vocab_size");
  arch.sliding_window = static_cast<int>(int_field(tc, "sliding_window", tc_context));
  require_equal(arch.sliding_window, 512, "sliding_window");
  require_equal(int_field(tc, "num_key_value_heads", tc_context), 2, "num_key_value_heads");
  require_equal(int_field(tc, "head_dim", tc_context), 256, "head_dim");
  require_equal(int_field(tc, "hidden_size_per_layer_input", tc_context), 512, "hidden_size_per_layer_input");
  require_equal(int_field(tc, "max_position_embeddings", tc_context) >= 8192 ? 8192 : 0, 8192,
                "max_position_embeddings");
  if (string_field(tc, "hidden_activation", tc_context) != "gelu_pytorch_tanh") {
    throw std::runtime_error("unsupported architecture: hidden_activation must be gelu_pytorch_tanh");
  }
  arch.rms_norm_eps = number_field(tc, "rms_norm_eps", tc_context);
  if (!(std::fabs(arch.rms_norm_eps - 1e-6) <= 1e-9)) {
    throw std::runtime_error("unsupported architecture: rms_norm_eps must be 1e-6");
  }
  const Json &layer_types = member(tc, "layer_types", tc_context);
  if (!layer_types.is_array() || layer_types.as_array().size() != static_cast<std::size_t>(kLayers)) {
    throw std::runtime_error("unsupported architecture: layer_types must list 24 layers");
  }
  const Json *per_layer = tc.find("per_layer_config");
  const Json *rope = tc.find("rope_parameters");
  if (rope == nullptr || !rope->is_object()) {
    throw std::runtime_error("unsupported architecture: config.text_config.rope_parameters is missing");
  }
  const int full_layers[4] = {5, 11, 17, 23};
  for (int i = 0; i < kLayers; ++i) {
    const Json &entry = layer_types.as_array()[static_cast<std::size_t>(i)];
    if (!entry.is_string()) throw std::runtime_error("unsupported architecture: layer_types entries must be strings");
    const std::string type = entry.as_string();
    LayerArch layer;
    if (type == "sliding_attention") {
      layer.sliding = true;
    } else if (type == "full_attention") {
      layer.sliding = false;
    } else {
      throw std::runtime_error("unsupported architecture: unknown layer type '" + type + "'");
    }
    const bool expected_full = std::find(std::begin(full_layers), std::end(full_layers), i) != std::end(full_layers);
    if (layer.sliding == expected_full) {
      throw std::runtime_error("unsupported architecture: layer_types must place full_attention at layers 5, 11, 17 and 23");
    }
    layer.head_dim = layer.sliding ? 256 : 512;
    layer.kv_heads = layer.sliding ? 2 : 1;
    if (per_layer != nullptr && !layer.sliding) {
      char key[3];
      std::snprintf(key, sizeof(key), "%02d", i);
      if (const Json *override_cfg = per_layer->find(key); override_cfg != nullptr && override_cfg->is_object()) {
        if (override_cfg->contains("head_dim")) {
          layer.head_dim = static_cast<int>(int_field(*override_cfg, "head_dim", std::string("config.text_config.per_layer_config.") + key));
        }
        if (override_cfg->contains("num_key_value_heads")) {
          layer.kv_heads = static_cast<int>(int_field(*override_cfg, "num_key_value_heads", std::string("config.text_config.per_layer_config.") + key));
        }
      }
    }
    if (layer.head_dim != (layer.sliding ? 256 : 512) || layer.kv_heads != (layer.sliding ? 2 : 1)) {
      throw std::runtime_error("unsupported architecture: per-layer head_dim/num_key_value_heads does not match EmbeddingGemma 2");
    }
    const Json &rope_for_type = member(*rope, type.c_str(), tc_context + ".rope_parameters");
    if (rope_for_type.is_object() && rope_for_type.contains("rope_type")) {
      const std::string rope_type = string_field(rope_for_type, "rope_type", tc_context + ".rope_parameters." + type);
      if (rope_type != "default") throw std::runtime_error("unsupported architecture: rope_type must be default");
    }
    layer.rope_theta = number_field(rope_for_type, "rope_theta", tc_context + ".rope_parameters." + type);
    if (!(layer.rope_theta > 0.0)) throw std::runtime_error("unsupported architecture: rope_theta must be positive");
    arch.layer_arch.push_back(layer);
  }
  return arch;
}

void expect_tensor(const GemmaWeightSource &source, const std::string &name,
                   const std::vector<std::int64_t> &expected_shape) {
  GemmaTensorDescriptor info;
  std::string error;
  if (!source.describe(name, expected_shape, &info, &error)) {
    throw std::runtime_error(error.empty() ? "missing tensor '" + name + "'" : error);
  }
  if (info.shape != expected_shape) {
    throw std::runtime_error("tensor '" + name + "' has shape " + shape_string(info.shape) +
                             ", expected " + shape_string(expected_shape));
  }
}

void validate_inventory(const Architecture &arch, const GemmaWeightSource &source) {
  expect_tensor(source, "language_model.embed_tokens.weight", {arch.vocab, arch.hidden});
  expect_tensor(source, "language_model.embedding_projection.weight", {arch.embedding_dim, arch.hidden});
  expect_tensor(source, "language_model.norm.weight", {arch.hidden});
  expect_tensor(source, "language_model.ple.per_layer_model_projection.weight",
                {static_cast<std::int64_t>(arch.layers) * arch.hidden, arch.hidden});
  expect_tensor(source, "language_model.ple.per_layer_projection_norm.weight", {arch.hidden});
  const std::vector<std::int64_t> hidden_shape = {arch.hidden};
  const std::vector<std::int64_t> square = {arch.hidden, arch.hidden};
  for (int i = 0; i < arch.layers; ++i) {
    const LayerArch &layer = arch.layer_arch[static_cast<std::size_t>(i)];
    const std::string p = "language_model.layers." + std::to_string(i) + ".";
    const int hd = layer.head_dim;
    expect_tensor(source, p + "input_layernorm.weight", hidden_shape);
    expect_tensor(source, p + "post_attention_layernorm.weight", hidden_shape);
    expect_tensor(source, p + "pre_feedforward_layernorm.weight", hidden_shape);
    expect_tensor(source, p + "post_feedforward_layernorm.weight", hidden_shape);
    expect_tensor(source, p + "ple_block.post_per_layer_input_norm.weight", hidden_shape);
    expect_tensor(source, p + "ple_block.per_layer_input_gate.weight", square);
    expect_tensor(source, p + "ple_block.per_layer_projection.weight", square);
    expect_tensor(source, p + "layer_scalar", {1});
    expect_tensor(source, p + "self_attn.q_proj.weight", {static_cast<std::int64_t>(arch.num_heads) * hd, arch.hidden});
    expect_tensor(source, p + "self_attn.k_proj.weight", {static_cast<std::int64_t>(layer.kv_heads) * hd, arch.hidden});
    expect_tensor(source, p + "self_attn.v_proj.weight", {static_cast<std::int64_t>(layer.kv_heads) * hd, arch.hidden});
    expect_tensor(source, p + "self_attn.o_proj.weight", {arch.hidden, static_cast<std::int64_t>(arch.num_heads) * hd});
    expect_tensor(source, p + "self_attn.q_norm.weight", {hd});
    expect_tensor(source, p + "self_attn.k_norm.weight", {hd});
    expect_tensor(source, p + "mlp.gate_proj.weight", {arch.intermediate, arch.hidden});
    expect_tensor(source, p + "mlp.up_proj.weight", {arch.intermediate, arch.hidden});
    expect_tensor(source, p + "mlp.down_proj.weight", {arch.hidden, arch.intermediate});
  }
}

class SafetensorsWeightSource final : public GemmaWeightSource {
 public:
  explicit SafetensorsWeightSource(const SafetensorsFile &file) : file_(file) {}

  bool describe(const std::string &name, const std::vector<std::int64_t> &expected_shape,
                GemmaTensorDescriptor *out, std::string *error) const override {
    SafetensorInfo info;
    try {
      info = file_.info(name);
    } catch (const std::exception &) {
      if (error) *error = "model.safetensors is missing tensor '" + name + "'";
      return false;
    }
    if (info.dtype != "BF16" && info.dtype != "F32") {
      if (error) *error = "tensor '" + name + "' has unsupported dtype '" + info.dtype +
                          "' (expected BF16 or F32)";
      return false;
    }
    if (info.shape != expected_shape) {
      if (error) *error = "tensor '" + name + "' has shape " + shape_string(info.shape) +
                          ", expected " + shape_string(expected_shape);
      return false;
    }
    out->dtype = info.dtype;
    out->shape = info.shape;
    return true;
  }

  bool read_raw(const std::string &name, const std::vector<std::int64_t> &expected_shape,
                std::vector<std::uint8_t> *bytes, GemmaTensorDescriptor *out,
                std::string *error) const override {
    if (!describe(name, expected_shape, out, error)) return false;
    try {
      const SafetensorsFile::RawTensorView view = file_.raw_view(name);
      bytes->assign(view.data, view.data + view.bytes);
    } catch (const std::exception &e) {
      if (error) *error = "cannot read tensor '" + name + "': " + e.what();
      return false;
    }
    return true;
  }

 private:
  const SafetensorsFile &file_;
};

Architecture load_architecture(const std::string &model_dir, bool *ok, std::string *error) {
  try {
    const std::string text = read_text_file(model_dir + "/config.json");
    if (text.empty()) throw std::runtime_error("cannot read '" + model_dir + "/config.json'");
    Json config;
    try {
      config = Json::parse(text);
    } catch (const JsonError &e) {
      throw std::runtime_error(std::string("config.json is not valid JSON: ") + e.what());
    }
    Architecture arch = parse_architecture(config);
    if (ok != nullptr) *ok = true;
    return arch;
  } catch (const std::exception &e) {
    if (ok != nullptr) *ok = false;
    if (error != nullptr) *error = e.what();
    return {};
  }
}

}  // namespace

bool looks_like_gemma_safetensors_directory(const std::string &model_dir) {
  if (!dir_exists(model_dir)) return false;
  if (dir_exists(model_dir + "/" + kPackageDirName)) return false;
  const std::string config_path = model_dir + "/config.json";
  if (!regular_file(config_path)) return false;
  const std::string text = read_text_file(config_path);
  if (text.find("EmbeddingGemma2Model") != std::string::npos) return true;
  if (text.find("embeddinggemma2") != std::string::npos) return true;
  return false;
}

bool validate_gemma_safetensors_directory(const std::string &model_dir, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    return false;
  };
  if (!dir_exists(model_dir)) return fail("'" + model_dir + "' is not a directory");
  for (const char *name : {"config.json", "model.safetensors", "tokenizer.json"}) {
    if (!regular_file(model_dir + "/" + name)) {
      return fail("'" + model_dir + "': EmbeddingGemma 2 safetensors source is missing '" + name + "'");
    }
  }
  std::string parse_error;
  bool ok = false;
  const Architecture arch = load_architecture(model_dir, &ok, &parse_error);
  if (!ok) return fail("'" + model_dir + "': " + parse_error);
  try {
    const SafetensorsFile file = SafetensorsFile::open_readonly(model_dir + "/model.safetensors");
    const SafetensorsWeightSource source(file);
    validate_inventory(arch, source);
  } catch (const std::exception &e) {
    return fail("'" + model_dir + "/model.safetensors': " + e.what());
  }
  return true;
}

std::uint16_t float32_to_float16_bits(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000u);
  const std::uint32_t abs = bits & 0x7fffffffu;
  if (abs >= 0x7f800000u) {
    if (abs == 0x7f800000u) return static_cast<std::uint16_t>(sign | 0x7c00u);
    const std::uint16_t payload = static_cast<std::uint16_t>((abs >> 13) & 0x03ffu);
    return static_cast<std::uint16_t>(sign | 0x7c00u | 0x0200u | (payload == 0 ? 1u : payload));
  }
  if (abs >= 0x47800000u) return static_cast<std::uint16_t>(sign | 0x7c00u);
  if (abs < 0x33000000u) return sign;
  if (abs < 0x38800000u) {
    const std::uint32_t exponent = (abs >> 23) & 0xffu;
    const std::uint64_t mantissa = (abs & 0x7fffffu) | 0x800000u;
    const int shift = 126 - static_cast<int>(exponent);
    const std::uint64_t quotient = mantissa >> shift;
    const std::uint64_t remainder = mantissa & ((1ull << shift) - 1ull);
    const std::uint64_t halfway = 1ull << (shift - 1);
    std::uint64_t result = quotient;
    if (remainder > halfway || (remainder == halfway && (quotient & 1ull) != 0)) ++result;
    return static_cast<std::uint16_t>(sign | result);
  }
  int half_exponent = static_cast<int>((abs >> 23) & 0xffu) - 127 + 15;
  const std::uint32_t mantissa = abs & 0x7fffffu;
  std::uint32_t quotient = mantissa >> 13;
  const std::uint32_t remainder = mantissa & 0x1fffu;
  if (remainder > 0x1000u || (remainder == 0x1000u && (quotient & 1u) != 0)) ++quotient;
  if (quotient == 0x400u) {
    quotient = 0;
    ++half_exponent;
  }
  if (half_exponent >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
  return static_cast<std::uint16_t>(sign | (half_exponent << 10) | quotient);
}

std::uint16_t float32_to_bfloat16_bits(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const std::uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7fffu + lsb;
  return static_cast<std::uint16_t>(bits >> 16);
}

bool encode_gemma_fp16_tensor(const std::string &name, const std::string &source_dtype,
                              const std::vector<float> &values, std::vector<std::uint16_t> *bits,
                              GemmaWeightStats *stats, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    return false;
  };
  GemmaWeightStats local;
  GemmaWeightStats &s = stats != nullptr ? *stats : local;
  ++s.weight_tensors;
  s.weight_elements += values.size();
  if (source_dtype == "BF16") {
    ++s.bf16_tensors;
  } else if (source_dtype == "F16") {
    ++s.f16_tensors;
  } else {
    ++s.f32_tensors;
  }
  if (bits != nullptr) {
    bits->clear();
    bits->reserve(values.size());
  }
  std::uint64_t overflow = 0;
  std::uint64_t nonfinite = 0;
  for (const float value : values) {
    if (!std::isfinite(value)) {
      ++nonfinite;
      ++s.nonfinite_count;
      if (s.first_problem_tensor.empty()) s.first_problem_tensor = name;
      if (bits != nullptr) bits->push_back(0x7e00u);
      continue;
    }
    s.max_abs = std::max(s.max_abs, static_cast<double>(std::fabs(value)));
    const std::uint16_t converted = float32_to_float16_bits(value);
    if ((converted & 0x7c00u) == 0x7c00u) {
      ++overflow;
      ++s.overflow_count;
      if (s.first_problem_tensor.empty()) s.first_problem_tensor = name;
    }
    if (bits != nullptr) bits->push_back(converted);
  }
  if (overflow != 0 || nonfinite != 0) {
    std::string message = "tensor '" + name + "' failed FP16 conversion:";
    if (overflow != 0) message += " " + std::to_string(overflow) + " value(s) overflow FP16 (max finite 65504)";
    if (nonfinite != 0) {
      if (overflow != 0) message += ",";
      message += " " + std::to_string(nonfinite) + " non-finite value(s)";
    }
    char range[96];
    std::snprintf(range, sizeof(range), " (max finite magnitude %.9g)", s.max_abs);
    message += range;
    return fail(message);
  }
  if (error != nullptr) error->clear();
  return true;
}

bool convert_safetensors_tensor_to_fp16(const SafetensorsFile &file, const std::string &name,
                                        const std::vector<std::int64_t> &expected_shape,
                                        std::vector<std::uint16_t> *bits,
                                        GemmaWeightStats *stats, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    return false;
  };
  SafetensorInfo info;
  try {
    info = file.info(name);
  } catch (const std::exception &) {
    return fail("missing tensor '" + name + "' in model.safetensors");
  }
  if (info.dtype != "BF16" && info.dtype != "F32") {
    return fail("tensor '" + name + "' has unsupported dtype '" + info.dtype + "' (expected BF16 or F32)");
  }
  if (info.shape != expected_shape) {
    return fail("tensor '" + name + "' shape mismatch: found " + shape_string(info.shape) +
                ", expected " + shape_string(expected_shape));
  }
  std::vector<float> values;
  try {
    values = file.to_float32(name);
  } catch (const std::exception &e) {
    return fail("cannot decode tensor '" + name + "': " + e.what());
  }
  return encode_gemma_fp16_tensor(name, info.dtype, values, bits, stats, error);
}

namespace {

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

bool decode_raw_tensor_to_float32(const std::string &name, const GemmaTensorDescriptor &info,
                                  const std::vector<std::uint8_t> &raw, std::vector<float> *values,
                                  GemmaWeightStats *stats, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    return false;
  };
  const std::uint64_t elements = static_cast<std::uint64_t>(product(info.shape));
  std::uint64_t expected_bytes = 0;
  if (info.dtype == "F32") {
    expected_bytes = elements * 4;
  } else if (info.dtype == "F16" || info.dtype == "BF16") {
    expected_bytes = elements * 2;
  } else if (info.dtype == "Q8_0") {
    if (elements % gguf::kQ8_0BlockElements != 0) {
      return fail("tensor '" + name + "' Q8_0 element count " + std::to_string(elements) +
                  " is not a multiple of 32");
    }
    expected_bytes = (elements / gguf::kQ8_0BlockElements) * gguf::kQ8_0BlockBytes;
  } else if (info.dtype == "IQ4_NL" || info.dtype == "IQ4_XS") {
    const std::uint64_t block_elements =
        info.dtype == "IQ4_NL" ? gguf::kIq4NlBlockElements : gguf::kIq4XsBlockElements;
    const std::uint64_t block_bytes =
        info.dtype == "IQ4_NL" ? gguf::kIq4NlBlockBytes : gguf::kIq4XsBlockBytes;
    if (elements % block_elements != 0) {
      return fail("tensor '" + name + "' " + info.dtype + " element count " + std::to_string(elements) +
                  " is not a multiple of " + std::to_string(block_elements));
    }
    const std::uint64_t blocks = elements / block_elements;
    if (blocks > UINT64_MAX / block_bytes) {
      return fail("tensor '" + name + "' " + info.dtype + " raw byte size overflows");
    }
    expected_bytes = blocks * block_bytes;
  } else if (const std::optional<std::uint32_t> ktype = gguf::ggml_type_from_name(info.dtype);
             ktype.has_value() && gguf::is_k_quant_type(*ktype)) {
    if (elements % gguf::kKQuantBlockElements != 0) {
      return fail("tensor '" + name + "' " + info.dtype + " element count " + std::to_string(elements) +
                  " is not a multiple of 256");
    }
    const std::uint64_t blocks = elements / gguf::kKQuantBlockElements;
    const std::uint64_t block_bytes = gguf::k_quant_block_bytes(*ktype);
    if (blocks > UINT64_MAX / block_bytes) {
      return fail("tensor '" + name + "' " + info.dtype + " raw byte size overflows");
    }
    expected_bytes = blocks * block_bytes;
  } else {
    return fail("tensor '" + name + "' has unsupported dtype '" + info.dtype +
                "' (expected F32, F16, BF16, Q8_0, K-quant Q2_K/Q3_K/Q4_K/Q5_K/Q6_K or IQ4_NL/IQ4_XS)");
  }
  if (raw.size() != expected_bytes) {
    return fail("tensor '" + name + "' raw byte size " + std::to_string(raw.size()) +
                " does not match " + std::to_string(expected_bytes) + " bytes for " +
                info.dtype + " shape " + shape_string(info.shape));
  }
  GemmaWeightStats local;
  GemmaWeightStats &s = stats != nullptr ? *stats : local;
  ++s.weight_tensors;
  s.weight_elements += elements;
  if (info.dtype == "BF16") ++s.bf16_tensors;
  else if (info.dtype == "F16") ++s.f16_tensors;
  else if (info.dtype == "Q8_0") ++s.q8_0_tensors;
  else if (info.dtype == "IQ4_NL") ++s.iq4_nl_tensors;
  else if (info.dtype == "IQ4_XS") ++s.iq4_xs_tensors;
  else if (info.dtype == "Q2_K") ++s.q2_k_tensors;
  else if (info.dtype == "Q3_K") ++s.q3_k_tensors;
  else if (info.dtype == "Q4_K") ++s.q4_k_tensors;
  else if (info.dtype == "Q5_K") ++s.q5_k_tensors;
  else if (info.dtype == "Q6_K") ++s.q6_k_tensors;
  else ++s.f32_tensors;
  values->clear();
  values->reserve(static_cast<std::size_t>(elements));
  auto consume = [&](float value) {
    if (!std::isfinite(value)) {
      ++s.nonfinite_count;
      if (s.first_problem_tensor.empty()) s.first_problem_tensor = name;
      values->push_back(value);
      return;
    }
    s.max_abs = std::max(s.max_abs, static_cast<double>(std::fabs(value)));
    values->push_back(value);
  };
  if (info.dtype == "F16") {
    for (std::uint64_t i = 0; i < elements; ++i) {
      const std::uint16_t raw_bits = static_cast<std::uint16_t>(raw[i * 2] |
                                                                (static_cast<std::uint16_t>(raw[i * 2 + 1]) << 8));
      consume(float16_bits_to_float(raw_bits));
    }
  } else if (info.dtype == "Q8_0") {
    const std::uint64_t blocks = elements / gguf::kQ8_0BlockElements;
    for (std::uint64_t block = 0; block < blocks; ++block) {
      float block_values[gguf::kQ8_0BlockElements];
      std::string block_error;
      if (!gguf::q8_0_decode_block(raw.data() + block * gguf::kQ8_0BlockBytes, block_values, &block_error)) {
        return fail("tensor '" + name + "' failed Q8_0 decode: " + block_error);
      }
      for (std::size_t i = 0; i < gguf::kQ8_0BlockElements; ++i) consume(block_values[i]);
    }
  } else if (info.dtype == "IQ4_NL" || info.dtype == "IQ4_XS") {
    const bool nl = info.dtype == "IQ4_NL";
    const std::uint32_t ggml_type = nl ? 20u : 23u;
    const std::uint64_t block_elements = nl ? gguf::kIq4NlBlockElements : gguf::kIq4XsBlockElements;
    const std::uint64_t block_bytes = nl ? gguf::kIq4NlBlockBytes : gguf::kIq4XsBlockBytes;
    const std::uint64_t blocks = elements / block_elements;
    for (std::uint64_t block = 0; block < blocks; ++block) {
      float block_values[gguf::kIq4XsBlockElements];
      std::string block_error;
      if (!gguf::iq4_decode_block(ggml_type, raw.data() + block * block_bytes, block_values, &block_error)) {
        return fail("tensor '" + name + "' failed " + info.dtype + " decode: " + block_error);
      }
      for (std::uint64_t i = 0; i < block_elements; ++i) consume(block_values[i]);
    }
  } else if (const std::optional<std::uint32_t> ktype = gguf::ggml_type_from_name(info.dtype);
             ktype.has_value() && gguf::is_k_quant_type(*ktype)) {
    const std::uint64_t blocks = elements / gguf::kKQuantBlockElements;
    const std::uint64_t block_bytes = gguf::k_quant_block_bytes(*ktype);
    for (std::uint64_t block = 0; block < blocks; ++block) {
      float block_values[gguf::kKQuantBlockElements];
      std::string block_error;
      if (!gguf::k_quant_decode_block(*ktype, raw.data() + block * block_bytes, block_values, &block_error)) {
        return fail("tensor '" + name + "' failed " + info.dtype + " decode: " + block_error);
      }
      for (std::size_t i = 0; i < gguf::kKQuantBlockElements; ++i) consume(block_values[i]);
    }
  } else {
    for (std::uint64_t i = 0; i < elements; ++i) {
      float value = 0.0f;
      if (info.dtype == "F32") {
        std::uint32_t raw_bits = 0;
        std::memcpy(&raw_bits, raw.data() + i * 4, 4);
        std::memcpy(&value, &raw_bits, 4);
      } else {
        const std::uint16_t raw_bits = static_cast<std::uint16_t>(raw[i * 2] |
                                                                  (static_cast<std::uint16_t>(raw[i * 2 + 1]) << 8));
        const std::uint32_t widened = static_cast<std::uint32_t>(raw_bits) << 16;
        std::memcpy(&value, &widened, 4);
      }
      consume(value);
    }
  }
  if (error != nullptr) error->clear();
  return true;
}

bool convert_raw_tensor_to_fp16(const std::string &name, const GemmaTensorDescriptor &info,
                                const std::vector<std::uint8_t> &raw, std::vector<std::uint16_t> *bits,
                                GemmaWeightStats *stats, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    return false;
  };
  GemmaWeightStats local;
  GemmaWeightStats &s = stats != nullptr ? *stats : local;
  std::vector<float> values;
  if (!decode_raw_tensor_to_float32(name, info, raw, &values, &s, error)) return false;
  bits->clear();
  bits->reserve(values.size());
  std::uint64_t overflow = 0;
  std::uint64_t nonfinite = 0;
  for (const float value : values) {
    if (!std::isfinite(value)) {
      ++nonfinite;
      bits->push_back(0x7e00u);
      continue;
    }
    const std::uint16_t converted = float32_to_float16_bits(value);
    if ((converted & 0x7c00u) == 0x7c00u) {
      ++overflow;
      ++s.overflow_count;
      if (s.first_problem_tensor.empty()) s.first_problem_tensor = name;
    }
    bits->push_back(converted);
  }
  if (overflow != 0 || nonfinite != 0) {
    std::string message = "tensor '" + name + "' failed FP16 conversion:";
    if (overflow != 0) message += " " + std::to_string(overflow) + " value(s) overflow FP16 (max finite 65504)";
    if (nonfinite != 0) {
      if (overflow != 0) message += ",";
      message += " " + std::to_string(nonfinite) + " non-finite value(s)";
    }
    char range[96];
    std::snprintf(range, sizeof(range), " (max finite magnitude %.9g)", s.max_abs);
    message += range;
    return fail(message);
  }
  if (error != nullptr) error->clear();
  return true;
}

std::vector<std::uint8_t> bits_to_bytes(const std::vector<std::uint16_t> &bits) {
  std::vector<std::uint8_t> raw;
  raw.reserve(bits.size() * 2);
  for (const std::uint16_t value : bits) {
    raw.push_back(static_cast<std::uint8_t>(value & 0xffu));
    raw.push_back(static_cast<std::uint8_t>(value >> 8));
  }
  return raw;
}

bool convert_embedding_table(const GemmaWeightSource &source, const Architecture &arch,
                             std::vector<std::uint8_t> *out, GemmaPackageReport *report,
                             std::string *error) {
  const std::string name = "language_model.embed_tokens.weight";
  const std::vector<std::int64_t> expected = {arch.vocab, arch.hidden};
  GemmaTensorDescriptor info;
  std::vector<std::uint8_t> raw;
  if (!source.read_raw(name, expected, &raw, &info, error)) return false;
  const std::optional<std::uint32_t> ktype = gguf::ggml_type_from_name(info.dtype);
  const bool k_quant = ktype.has_value() && gguf::is_k_quant_type(*ktype);
  const bool iq4 = ktype.has_value() && gguf::is_iq4_type(*ktype);
  if (info.dtype != "BF16" && info.dtype != "F16" && info.dtype != "F32" && info.dtype != "Q8_0" && !k_quant &&
      !iq4) {
    if (error) *error = "embedding table '" + name + "' has unsupported dtype '" + info.dtype + "'";
    return false;
  }
  const std::int64_t elements = product(expected);
  std::uint64_t nonfinite = 0;
  double max_abs = 0.0;
  out->clear();
  if (info.dtype == "BF16") {
    if (raw.size() != static_cast<std::size_t>(elements) * 2) {
      if (error) *error = "embedding table byte size mismatch";
      return false;
    }
    *out = std::move(raw);
    for (std::int64_t i = 0; i < elements; ++i) {
      const std::uint16_t bits = static_cast<std::uint16_t>((*out)[static_cast<std::size_t>(i) * 2] |
                                                           (static_cast<std::uint16_t>((*out)[static_cast<std::size_t>(i) * 2 + 1]) << 8));
      if ((bits & 0x7f80u) == 0x7f80u) {
        ++nonfinite;
        continue;
      }
      const std::uint32_t widened = static_cast<std::uint32_t>(bits) << 16;
      float value = 0.0f;
      std::memcpy(&value, &widened, 4);
      max_abs = std::max(max_abs, static_cast<double>(std::fabs(value)));
    }
  } else if (info.dtype == "F16") {
    if (raw.size() != static_cast<std::size_t>(elements) * 2) {
      if (error) *error = "embedding table byte size mismatch";
      return false;
    }
    out->resize(static_cast<std::size_t>(elements) * 2);
    for (std::int64_t i = 0; i < elements; ++i) {
      const std::uint16_t bits = static_cast<std::uint16_t>(raw[static_cast<std::size_t>(i) * 2] |
                                                           (static_cast<std::uint16_t>(raw[static_cast<std::size_t>(i) * 2 + 1]) << 8));
      if ((bits & 0x7c00u) == 0x7c00u) {
        ++nonfinite;
        continue;
      }
      const float value = float16_bits_to_float(bits);
      max_abs = std::max(max_abs, static_cast<double>(std::fabs(value)));
      const std::uint16_t converted = float32_to_bfloat16_bits(value);
      (*out)[static_cast<std::size_t>(i) * 2] = static_cast<std::uint8_t>(converted & 0xffu);
      (*out)[static_cast<std::size_t>(i) * 2 + 1] = static_cast<std::uint8_t>(converted >> 8);
    }
  } else if (info.dtype == "Q8_0") {
    const std::uint64_t count = static_cast<std::uint64_t>(elements);
    if (count % gguf::kQ8_0BlockElements != 0) {
      if (error) *error = "embedding table Q8_0 element count is not a multiple of 32";
      return false;
    }
    const std::uint64_t blocks = count / gguf::kQ8_0BlockElements;
    if (raw.size() != blocks * gguf::kQ8_0BlockBytes) {
      if (error) *error = "embedding table byte size mismatch";
      return false;
    }
    out->resize(static_cast<std::size_t>(count) * 2);
    for (std::uint64_t block = 0; block < blocks; ++block) {
      float values[gguf::kQ8_0BlockElements];
      std::string block_error;
      if (!gguf::q8_0_decode_block(raw.data() + block * gguf::kQ8_0BlockBytes, values, &block_error)) {
        if (error) *error = "embedding table '" + name + "' (" + info.dtype + ") failed Q8_0 decode: " + block_error;
        return false;
      }
      for (std::size_t j = 0; j < gguf::kQ8_0BlockElements; ++j) {
        const float value = values[j];
        if (!std::isfinite(value)) {
          ++nonfinite;
          continue;
        }
        max_abs = std::max(max_abs, static_cast<double>(std::fabs(value)));
        const std::uint16_t converted = float32_to_bfloat16_bits(value);
        const std::size_t index = static_cast<std::size_t>(block * gguf::kQ8_0BlockElements + j);
        (*out)[index * 2] = static_cast<std::uint8_t>(converted & 0xffu);
        (*out)[index * 2 + 1] = static_cast<std::uint8_t>(converted >> 8);
      }
    }
  } else if (k_quant) {
    const std::uint64_t count = static_cast<std::uint64_t>(elements);
    if (count % gguf::kKQuantBlockElements != 0) {
      if (error) *error = "embedding table " + info.dtype + " element count is not a multiple of 256";
      return false;
    }
    const std::uint64_t blocks = count / gguf::kKQuantBlockElements;
    const std::uint64_t block_bytes = gguf::k_quant_block_bytes(*ktype);
    if (blocks > UINT64_MAX / block_bytes || raw.size() != blocks * block_bytes) {
      if (error) *error = "embedding table byte size mismatch";
      return false;
    }
    out->resize(static_cast<std::size_t>(count) * 2);
    for (std::uint64_t block = 0; block < blocks; ++block) {
      float values[gguf::kKQuantBlockElements];
      std::string block_error;
      if (!gguf::k_quant_decode_block(*ktype, raw.data() + block * block_bytes, values, &block_error)) {
        if (error) *error = "embedding table '" + name + "' (" + info.dtype + ") failed " + info.dtype +
                             " decode: " + block_error;
        return false;
      }
      for (std::size_t j = 0; j < gguf::kKQuantBlockElements; ++j) {
        const float value = values[j];
        if (!std::isfinite(value)) {
          ++nonfinite;
          continue;
        }
        max_abs = std::max(max_abs, static_cast<double>(std::fabs(value)));
        const std::uint16_t converted = float32_to_bfloat16_bits(value);
        const std::size_t index = static_cast<std::size_t>(block * gguf::kKQuantBlockElements + j);
        (*out)[index * 2] = static_cast<std::uint8_t>(converted & 0xffu);
        (*out)[index * 2 + 1] = static_cast<std::uint8_t>(converted >> 8);
      }
    }
  } else if (iq4) {
    const std::uint64_t count = static_cast<std::uint64_t>(elements);
    const std::uint64_t block_elements = *ktype == 20 ? gguf::kIq4NlBlockElements : gguf::kIq4XsBlockElements;
    const std::uint64_t block_bytes = *ktype == 20 ? gguf::kIq4NlBlockBytes : gguf::kIq4XsBlockBytes;
    if (count % block_elements != 0) {
      if (error) *error = "embedding table " + info.dtype + " element count is not a multiple of " +
                           std::to_string(block_elements);
      return false;
    }
    const std::uint64_t blocks = count / block_elements;
    if (blocks > UINT64_MAX / block_bytes || raw.size() != blocks * block_bytes) {
      if (error) *error = "embedding table byte size mismatch";
      return false;
    }
    out->resize(static_cast<std::size_t>(count) * 2);
    for (std::uint64_t block = 0; block < blocks; ++block) {
      float values[gguf::kIq4XsBlockElements];
      std::string block_error;
      if (!gguf::iq4_decode_block(*ktype, raw.data() + block * block_bytes, values, &block_error)) {
        if (error) *error = "embedding table '" + name + "' (" + info.dtype + ") failed " + info.dtype +
                             " decode: " + block_error;
        return false;
      }
      for (std::uint64_t j = 0; j < block_elements; ++j) {
        const float value = values[j];
        if (!std::isfinite(value)) {
          ++nonfinite;
          continue;
        }
        max_abs = std::max(max_abs, static_cast<double>(std::fabs(value)));
        const std::uint16_t converted = float32_to_bfloat16_bits(value);
        const std::size_t index = static_cast<std::size_t>(block * block_elements + j);
        (*out)[index * 2] = static_cast<std::uint8_t>(converted & 0xffu);
        (*out)[index * 2 + 1] = static_cast<std::uint8_t>(converted >> 8);
      }
    }
  } else {
    if (raw.size() != static_cast<std::size_t>(elements) * 4) {
      if (error) *error = "embedding table byte size mismatch";
      return false;
    }
    out->resize(static_cast<std::size_t>(elements) * 2);
    for (std::int64_t i = 0; i < elements; ++i) {
      std::uint32_t raw_bits = 0;
      std::memcpy(&raw_bits, raw.data() + i * 4, 4);
      float value = 0.0f;
      std::memcpy(&value, &raw_bits, 4);
      if (!std::isfinite(value)) {
        ++nonfinite;
        continue;
      }
      max_abs = std::max(max_abs, static_cast<double>(std::fabs(value)));
      const std::uint16_t converted = float32_to_bfloat16_bits(value);
      (*out)[static_cast<std::size_t>(i) * 2] = static_cast<std::uint8_t>(converted & 0xffu);
      (*out)[static_cast<std::size_t>(i) * 2 + 1] = static_cast<std::uint8_t>(converted >> 8);
    }
  }
  report->embedding_table_elements = static_cast<std::uint64_t>(elements);
  report->embedding_table_bytes = static_cast<std::uint64_t>(out->size());
  report->embedding_table_nonfinite = nonfinite;
  report->embedding_table_overflow = 0;
  report->embedding_table_max_abs = max_abs;
  report->embedding_table_source_dtype = info.dtype;
  if (nonfinite != 0) {
    if (error) *error = "embedding table '" + name + "' (" + info.dtype + ") contains " +
                         std::to_string(nonfinite) + " non-finite value(s)";
    return false;
  }
  return true;
}

std::vector<std::uint16_t> rope_table_bits(int n, int hd, double theta, bool cosine) {
  std::vector<std::uint16_t> bits(static_cast<std::size_t>(n) * hd);
  const float theta_f = static_cast<float>(theta);
  for (int pos = 0; pos < n; ++pos) {
    for (int k = 0; k < hd / 2; ++k) {
      const float exponent = static_cast<float>(2 * k) / static_cast<float>(hd);
      const float inv = 1.0f / std::pow(theta_f, exponent);
      const float angle = static_cast<float>(pos) * inv;
      const float value = cosine ? std::cos(angle) : std::sin(angle);
      const std::uint16_t encoded = float32_to_float16_bits(value);
      bits[static_cast<std::size_t>(pos) * hd + k] = encoded;
      bits[static_cast<std::size_t>(pos) * hd + hd / 2 + k] = encoded;
    }
  }
  return bits;
}

mlp::Shape broadcast_shape(const mlp::Shape &a, const mlp::Shape &b) {
  mlp::Shape out;
  const std::size_t rank = std::max(a.size(), b.size());
  out.resize(rank);
  for (std::size_t i = 0; i < rank; ++i) {
    const std::int64_t da = i < a.size() ? a[a.size() - 1 - i] : 1;
    const std::int64_t db = i < b.size() ? b[b.size() - 1 - i] : 1;
    if (da != db && da != 1 && db != 1) throw std::runtime_error("incompatible tensor shapes for broadcast");
    out[rank - 1 - i] = std::max(da, db);
  }
  return out;
}

class GemmaGraph {
 public:
  mlp::MilProgram program;
  mlp::WeightBlobStore blobs;

  mlp::Value add(mlp::Value x, mlp::Value y) {
    return program.op("add", {{"x", {x}}, {"y", {y}}}, mlp::kDataTypeFloat16, broadcast_shape(x.shape, y.shape));
  }
  mlp::Value mul(mlp::Value x, mlp::Value y) {
    return program.op("mul", {{"x", {x}}, {"y", {y}}}, mlp::kDataTypeFloat16, broadcast_shape(x.shape, y.shape));
  }
  mlp::Value maximum(mlp::Value x, mlp::Value y) {
    return program.op("maximum", {{"x", {x}}, {"y", {y}}}, mlp::kDataTypeFloat16, broadcast_shape(x.shape, y.shape));
  }
  mlp::Value real_div(mlp::Value x, mlp::Value y) {
    return program.op("real_div", {{"x", {x}}, {"y", {y}}}, mlp::kDataTypeFloat16, broadcast_shape(x.shape, y.shape));
  }
  mlp::Value abs(mlp::Value x) { return program.op("abs", {{"x", {x}}}, mlp::kDataTypeFloat16, x.shape); }
  mlp::Value tanh(mlp::Value x) { return program.op("tanh", {{"x", {x}}}, mlp::kDataTypeFloat16, x.shape); }
  mlp::Value reduce_last(const std::string &type, mlp::Value x) {
    const mlp::Value axes = program.const_i32({-1}, {1});
    const mlp::Value keep = program.const_bool(true);
    mlp::Shape out = x.shape;
    out.back() = 1;
    return program.op(type, {{"x", {x}}, {"axes", {axes}}, {"keep_dims", {keep}}}, mlp::kDataTypeFloat16, out);
  }
  mlp::Value inverse(mlp::Value x, mlp::Value epsilon) {
    return program.op("inverse", {{"x", {x}}, {"epsilon", {epsilon}}}, mlp::kDataTypeFloat16, x.shape);
  }
  mlp::Value rsqrt(mlp::Value x, mlp::Value epsilon) {
    return program.op("rsqrt", {{"x", {x}}, {"epsilon", {epsilon}}}, mlp::kDataTypeFloat16, x.shape);
  }
  mlp::Value reshape(mlp::Value x, const mlp::Shape &shape) {
    std::vector<std::int32_t> dims;
    for (const std::int64_t dim : shape) dims.push_back(static_cast<std::int32_t>(dim));
    const mlp::Value shape_value = program.const_i32(dims, {static_cast<std::int64_t>(dims.size())});
    return program.op("reshape", {{"x", {x}}, {"shape", {shape_value}}}, x.data_type, shape);
  }
  mlp::Value transpose(mlp::Value x, const std::vector<std::int32_t> &perm) {
    const mlp::Value perm_value = program.const_i32(perm, {static_cast<std::int64_t>(perm.size())});
    mlp::Shape out;
    for (const std::int32_t axis : perm) out.push_back(x.shape[static_cast<std::size_t>(axis)]);
    return program.op("transpose", {{"x", {x}}, {"perm", {perm_value}}}, x.data_type, out);
  }
  mlp::Value slice_by_index(mlp::Value x, const std::vector<std::int32_t> &begin,
                            const std::vector<std::int32_t> &end, const std::vector<bool> &end_mask,
                            const std::vector<bool> *squeeze_mask) {
    mlp::Shape out;
    for (std::size_t d = 0; d < x.shape.size(); ++d) {
      const std::int64_t size = end_mask[d] ? (x.shape[d] - begin[d]) : (end[d] - begin[d]);
      if (squeeze_mask != nullptr && (*squeeze_mask)[d]) {
        if (size != 1) throw std::runtime_error("squeeze_mask dimension is not one");
        continue;
      }
      out.push_back(size);
    }
    const std::size_t rank = begin.size();
    const mlp::Value begin_value = program.const_i32(begin, {static_cast<std::int64_t>(rank)});
    const mlp::Value end_value = program.const_i32(end, {static_cast<std::int64_t>(rank)});
    const mlp::Value mask_value = program.const_bools(end_mask);
    mlp::MilProgram::Inputs inputs = {{"x", {x}}, {"begin", {begin_value}}, {"end", {end_value}}, {"end_mask", {mask_value}}};
    if (squeeze_mask != nullptr) {
      inputs.push_back({"squeeze_mask", {program.const_bools(*squeeze_mask)}});
    }
    return program.op("slice_by_index", inputs, x.data_type, out);
  }
  mlp::Value concat_last(const std::vector<mlp::Value> &values) {
    mlp::Shape out = values.front().shape;
    out.back() = 0;
    for (const mlp::Value &value : values) {
      if (value.shape.size() != out.size()) throw std::runtime_error("concat rank mismatch");
      out.back() += value.shape.back();
    }
    const mlp::Value axis = program.const_i32({-1}, {});
    const mlp::Value interleave = program.const_bool(false);
    return program.op("concat", {{"values", values}, {"axis", {axis}}, {"interleave", {interleave}}},
                       mlp::kDataTypeFloat16, out);
  }
  mlp::Value matmul(mlp::Value x, mlp::Value y, bool transpose_x, bool transpose_y) {
    const mlp::Shape &xs = x.shape;
    const mlp::Shape &ys = y.shape;
    if (xs.size() < 2 || ys.size() < 2) throw std::runtime_error("matmul requires rank >= 2 tensors");
    const std::int64_t xm = transpose_x ? xs.back() : xs[xs.size() - 2];
    const std::int64_t xn = transpose_x ? xs[xs.size() - 2] : xs.back();
    const std::int64_t ym = transpose_y ? ys.back() : ys[ys.size() - 2];
    const std::int64_t yn = transpose_y ? ys[ys.size() - 2] : ys.back();
    if (xn != ym) throw std::runtime_error("matmul inner dimensions do not match");
    const mlp::Shape xb(xs.begin(), xs.end() - 2);
    const mlp::Shape yb(ys.begin(), ys.end() - 2);
    mlp::Shape out = broadcast_shape(xb, yb);
    out.push_back(xm);
    out.push_back(yn);
    const mlp::Value tx = program.const_bool(transpose_x);
    const mlp::Value ty = program.const_bool(transpose_y);
    return program.op("matmul", {{"x", {x}}, {"y", {y}}, {"transpose_x", {tx}}, {"transpose_y", {ty}}},
                       mlp::kDataTypeFloat16, out);
  }
  mlp::Value softmax(mlp::Value x) {
    const mlp::Value axis = program.const_i32({-1}, {});
    return program.op("softmax", {{"x", {x}}, {"axis", {axis}}}, mlp::kDataTypeFloat16, x.shape);
  }
  mlp::Value linear(mlp::Value x, mlp::Value weight, mlp::Value bias) {
    if (weight.shape.size() != 2 || x.shape.back() != weight.shape[1]) throw std::runtime_error("linear shape mismatch");
    mlp::Shape out(x.shape.begin(), x.shape.end() - 1);
    out.push_back(weight.shape[0]);
    return program.op("linear", {{"x", {x}}, {"weight", {weight}}, {"bias", {bias}}},
                       mlp::kDataTypeFloat16, out);
  }
  mlp::Value rms(mlp::Value x, std::optional<mlp::Value> weight) {
    const mlp::Value magnitude = reduce_last("reduce_max", abs(x));
    const mlp::Value floor = program.const_f16_bits({0x068eu}, {});
    const mlp::Value scale = maximum(magnitude, floor);
    const mlp::Value normalized = real_div(x, scale);
    const mlp::Value mean = reduce_last("reduce_mean", mul(normalized, normalized));
    const mlp::Value scale_sq = mul(scale, scale);
    const mlp::Value inv = inverse(scale_sq, program.const_f32(1e-4f));
    const mlp::Value eps16 = program.const_f16_bits({0x0011u}, {});
    const mlp::Value corrected = mul(inv, eps16);
    const mlp::Value added = add(mean, corrected);
    const mlp::Value root = rsqrt(added, program.const_f32(1e-12f));
    mlp::Value out = mul(normalized, root);
    if (weight.has_value()) out = mul(out, *weight);
    return out;
  }
  mlp::Value gelu_exact(mlp::Value x) {
    const mlp::Value c1 = program.const_f16_bits({0x2891u}, {});
    const mlp::Value c2 = program.const_f16_bits({0x3a62u}, {});
    const mlp::Value half = program.const_f16_bits({0x3800u}, {});
    const mlp::Value t = mul(x, c1);
    const mlp::Value t2 = mul(x, t);
    const mlp::Value t3 = add(t2, c2);
    const mlp::Value t4 = mul(t3, x);
    const mlp::Value th = tanh(t4);
    const mlp::Value t5 = mul(th, half);
    const mlp::Value t6 = add(t5, half);
    return mul(t6, x);
  }
};

bool read_tensor_to_fp16(const GemmaWeightSource &source, const std::string &name,
                         const std::vector<std::int64_t> &shape, std::vector<std::uint16_t> *bits,
                         GemmaWeightStats *stats, std::string *error) {
  GemmaTensorDescriptor info;
  std::vector<std::uint8_t> raw;
  if (!source.read_raw(name, shape, &raw, &info, error)) return false;
  return convert_raw_tensor_to_fp16(name, info, raw, bits, stats, error);
}

bool read_tensor_to_fp32(const GemmaWeightSource &source, const std::string &name,
                         const std::vector<std::int64_t> &shape, std::vector<float> *values,
                         GemmaWeightStats *stats, std::string *error) {
  GemmaTensorDescriptor info;
  std::vector<std::uint8_t> raw;
  if (!source.read_raw(name, shape, &raw, &info, error)) return false;
  return decode_raw_tensor_to_float32(name, info, raw, values, stats, error);
}

mlp::Value tensor_blob(GemmaGraph &graph, const GemmaWeightSource &source, const std::string &name,
                       const std::vector<std::int64_t> &shape, GemmaWeightStats *stats,
                       const std::string &hint) {
  std::vector<std::uint16_t> bits;
  std::string error;
  if (!read_tensor_to_fp16(source, name, shape, &bits, stats, &error)) throw std::runtime_error(error);
  return graph.program.const_blob(graph.blobs, bits_to_bytes(bits), shape, hint);
}

mlp::Value quantized_linear_blob(GemmaGraph &graph, const GemmaWeightSource &source, const std::string &name,
                                 const std::vector<std::int64_t> &shape, GemmaWeightStats *weights,
                                 GemmaW8A16QuantStats *quantization, std::uint64_t *affine_ops,
                                 const std::string &hint) {
  std::vector<float> values;
  std::string error;
  if (!read_tensor_to_fp32(source, name, shape, &values, weights, &error)) throw std::runtime_error(error);
  std::vector<std::uint8_t> quantized;
  std::vector<std::uint16_t> scales;
  if (!quantize_gemma_linear_weight_w8a16(values, shape, &quantized, &scales, quantization, &error)) {
    throw std::runtime_error(error);
  }
  const mlp::Shape scale_shape{shape[0]};
  const std::vector<std::uint8_t> zero_points(static_cast<std::size_t>(shape[0]), 0);
  ++(*affine_ops);
  return graph.program.constexpr_affine_dequantize(graph.blobs, quantized, shape, scales, scale_shape, zero_points,
                                                   0, hint);
}

mlp::Value quantized_linear_blob_w4(GemmaGraph &graph, const GemmaWeightSource &source, const std::string &name,
                                    const std::vector<std::int64_t> &shape, GemmaWeightStats *weights,
                                    GemmaW4A16QuantStats *quantization, std::uint64_t *blockwise_ops,
                                    const std::string &hint) {
  std::vector<float> values;
  std::string error;
  if (!read_tensor_to_fp32(source, name, shape, &values, weights, &error)) throw std::runtime_error(error);
  std::vector<std::uint8_t> packed;
  std::vector<std::uint16_t> scales;
  if (!quantize_gemma_linear_weight_w4a16(values, shape, &packed, &scales, quantization, &error,
                                              static_cast<int>(shape[1]))) {
    throw std::runtime_error(error);
  }
  // Candidate T31a per-output-channel layout: one symmetric int4 scale per
  // output row (block size = input features) is accepted by ANE scheduling
  // where grouped block32 scales fall back to CPU.
  const mlp::Shape scale_shape{shape[0], 1};
  ++(*blockwise_ops);
  return graph.program.constexpr_blockwise_shift_scale(graph.blobs, packed, shape, scales, scale_shape, hint);
}

}  // namespace

bool quantize_gemma_linear_weight_w8a16(const std::vector<float> &values,
                                        const std::vector<std::int64_t> &shape,
                                        std::vector<std::uint8_t> *quantized_int8,
                                        std::vector<std::uint16_t> *scales_fp16,
                                        GemmaW8A16QuantStats *stats, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    return false;
  };
  if (shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0) {
    return fail("W8A16 linear weight shape must be 2-D with positive dimensions");
  }
  const std::uint64_t rows = static_cast<std::uint64_t>(shape[0]);
  const std::uint64_t cols = static_cast<std::uint64_t>(shape[1]);
  const std::uint64_t elements = rows * cols;
  if (values.size() != elements) {
    return fail("W8A16 linear weight shape/elements mismatch: shape has " + std::to_string(elements) +
                " elements but received " + std::to_string(values.size()));
  }
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (!std::isfinite(values[i])) {
      return fail("W8A16 linear weight contains a non-finite value at element " + std::to_string(i));
    }
  }
  GemmaW8A16QuantStats local;
  if (stats != nullptr) local = *stats;
  local.source_tensors += 1;
  local.source_elements += elements;
  local.int8_bytes += elements;
  local.scale_bytes += rows * 2;
  local.zero_point_bytes += rows;
  std::vector<std::uint8_t> q;
  std::vector<std::uint16_t> scales;
  q.reserve(static_cast<std::size_t>(elements));
  scales.reserve(static_cast<std::size_t>(rows));
  for (std::uint64_t row = 0; row < rows; ++row) {
    const float *src = values.data() + row * cols;
    float max_abs = 0.0f;
    for (std::uint64_t col = 0; col < cols; ++col) max_abs = std::max(max_abs, std::fabs(src[col]));
    std::uint16_t scale_bits = 0x3c00u;  // 1.0: all-zero row stays an exact zero tensor
    float effective_scale = 1.0f;
    if (max_abs > 0.0f) {
      const float raw_scale = max_abs / 127.0f;
      if (!std::isfinite(raw_scale)) {
        return fail("W8A16 scale overflow on output channel " + std::to_string(row) + " (max_abs " +
                    std::to_string(max_abs) + ")");
      }
      scale_bits = float32_to_float16_bits(raw_scale);
      if ((scale_bits & 0x7c00u) == 0x7c00u) {
        return fail("W8A16 scale overflow on output channel " + std::to_string(row) +
                    ": fp16 scale is not finite (max_abs " + std::to_string(max_abs) + ")");
      }
      if (scale_bits == 0) scale_bits = 0x0001u;  // smallest positive fp16 subnormal
      effective_scale = float16_bits_to_float(scale_bits);
      if (!(effective_scale > 0.0f) || !std::isfinite(effective_scale)) {
        return fail("W8A16 scale underflow on output channel " + std::to_string(row));
      }
    } else {
      ++local.zero_rows;
    }
    scales.push_back(scale_bits);
    for (std::uint64_t col = 0; col < cols; ++col) {
      long long quantized = 0;
      if (max_abs > 0.0f) {
        quantized = static_cast<long long>(std::nearbyint(src[col] / effective_scale));
        if (quantized > 127) {
          quantized = 127;
          ++local.clipped_values;
        } else if (quantized < -127) {
          quantized = -127;
          ++local.clipped_values;
        }
      }
      q.push_back(static_cast<std::uint8_t>(static_cast<std::int8_t>(quantized)));
      const double error = static_cast<double>(static_cast<float>(quantized) * effective_scale) -
                           static_cast<double>(src[col]);
      local.max_abs_error = std::max(local.max_abs_error, std::fabs(error));
      local.sum_squared_error += error * error;
    }
  }
  if (quantized_int8 != nullptr) *quantized_int8 = std::move(q);
  if (scales_fp16 != nullptr) *scales_fp16 = std::move(scales);
  if (stats != nullptr) *stats = local;
  if (error != nullptr) error->clear();
  return true;
}

bool quantize_gemma_linear_weight_w4a16(const std::vector<float> &values,
                                        const std::vector<std::int64_t> &shape,
                                        std::vector<std::uint8_t> *packed_int4,
                                        std::vector<std::uint16_t> *scales_fp16,
                                        GemmaW4A16QuantStats *stats, std::string *error, int requested_block_size) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    return false;
  };
  if (shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0) {
    return fail("W4A16 linear weight shape must be 2-D with positive dimensions");
  }
  const std::uint64_t rows = static_cast<std::uint64_t>(shape[0]);
  const std::uint64_t cols = static_cast<std::uint64_t>(shape[1]);
  const std::uint64_t elements = rows * cols;
  if (values.size() != elements) {
    return fail("W4A16 linear weight shape/elements mismatch: shape has " + std::to_string(elements) +
                " elements but received " + std::to_string(values.size()));
  }
  if (requested_block_size <= 0) return fail("W4A16 block size must be positive");
  const std::uint64_t block_size = static_cast<std::uint64_t>(requested_block_size);
  if (cols % block_size != 0) {
    return fail("W4A16 linear weight input feature dimension " + std::to_string(cols) +
                " is not divisible by block size " + std::to_string(block_size));
  }
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (!std::isfinite(values[i])) {
      return fail("W4A16 linear weight contains a non-finite value at element " + std::to_string(i));
    }
  }
  GemmaW4A16QuantStats local;
  if (stats != nullptr) local = *stats;
  local.source_tensors += 1;
  local.source_elements += elements;
  local.packed_int4_bytes += (elements + 1) / 2;
  local.scale_bytes += (elements / block_size) * 2;
  local.blocks += elements / block_size;
  const std::size_t expected_bytes = static_cast<std::size_t>((elements + 1) / 2);
  std::vector<std::uint8_t> packed;
  packed.reserve(expected_bytes);
  std::vector<std::uint16_t> scales;
  scales.reserve(static_cast<std::size_t>(elements / block_size));
  std::uint64_t value_index = 0;
  for (std::uint64_t row = 0; row < rows; ++row) {
    const float *row_values = values.data() + row * cols;
    for (std::uint64_t group = 0; group < cols / block_size; ++group) {
      const float *src = row_values + group * block_size;
      float max_abs = 0.0f;
      for (std::uint64_t i = 0; i < block_size; ++i) max_abs = std::max(max_abs, std::fabs(src[i]));
      std::uint16_t scale_bits = 0x3c00u;  // 1.0: all-zero block stays an exact zero tensor
      float effective_scale = 1.0f;
      if (max_abs > 0.0f) {
        const float raw_scale = max_abs / 7.0f;
        if (!std::isfinite(raw_scale)) {
          return fail("W4A16 scale overflow on row " + std::to_string(row) + " block " + std::to_string(group) +
                      " (max_abs " + std::to_string(max_abs) + ")");
        }
        scale_bits = float32_to_float16_bits(raw_scale);
        if ((scale_bits & 0x7c00u) == 0x7c00u) {
          return fail("W4A16 scale overflow on row " + std::to_string(row) + " block " + std::to_string(group) +
                      ": fp16 scale is not finite (max_abs " + std::to_string(max_abs) + ")");
        }
        if (scale_bits == 0) scale_bits = 0x0001u;  // smallest positive fp16 subnormal
        effective_scale = float16_bits_to_float(scale_bits);
        if (!(effective_scale > 0.0f) || !std::isfinite(effective_scale)) {
          return fail("W4A16 scale underflow on row " + std::to_string(row) + " block " + std::to_string(group));
        }
      } else {
        ++local.zero_blocks;
      }
      scales.push_back(scale_bits);
      for (std::uint64_t i = 0; i < block_size; ++i) {
        long long quantized = 0;
        if (max_abs > 0.0f) {
          quantized = static_cast<long long>(std::nearbyint(src[i] / effective_scale));
          if (quantized > 7) {
            quantized = 7;
            ++local.clipped_values;
          } else if (quantized < -7) {
            quantized = -7;
            ++local.clipped_values;
          }
        }
        const std::uint8_t nibble = static_cast<std::uint8_t>(quantized) & 0x0fu;
        if ((value_index & 1u) == 0) {
          packed.push_back(nibble);
        } else {
          packed.back() = static_cast<std::uint8_t>(packed.back() | (nibble << 4));
        }
        ++value_index;
        const double error = static_cast<double>(static_cast<float>(quantized) * effective_scale) -
                             static_cast<double>(src[i]);
        local.max_abs_error = std::max(local.max_abs_error, std::fabs(error));
        local.sum_squared_error += error * error;
      }
    }
  }
  if (packed.size() != expected_bytes) return fail("W4A16 packed payload size invariant violated");
  if (packed_int4 != nullptr) *packed_int4 = std::move(packed);
  if (scales_fp16 != nullptr) *scales_fp16 = std::move(scales);
  if (stats != nullptr) *stats = local;
  if (error != nullptr) error->clear();
  return true;
}

bool validate_gemma_weight_source(const Json &config, const GemmaWeightSource &source, std::string *error) {
  try {
    const Architecture arch = parse_architecture(config);
    validate_inventory(arch, source);
    if (error != nullptr) error->clear();
    return true;
  } catch (const std::exception &e) {
    if (error != nullptr) *error = e.what();
    return false;
  }
}

bool generate_gemma_package_from_source(const Json &config, const GemmaWeightSource &source,
                                        const GemmaPackageOptions &options, const std::string &output_dir,
                                        const CoreMlSourceFingerprint *source_fingerprint,
                                        GemmaPackageReport *report_out, std::string *error) {
  try {
    const int bucket = options.bucket_tokens;
    const int slots = options.slots;
    constexpr int block_rows = 512;
    const bool long_window = options.function_name.starts_with("winl");
    const std::string &function_name = options.function_name;
    const std::string &package_dir_name = options.package_dir_name;
    if (bucket <= 0 || slots <= 0 || function_name.empty() || package_dir_name.empty()) {
      throw std::runtime_error("invalid text bucket package parameters");
    }
    if (long_window && (slots != 1 || bucket < block_rows || bucket % block_rows != 0 || bucket > 8192)) {
      throw std::runtime_error("invalid long-window text bucket parameters");
    }
    const Architecture arch = parse_architecture(config);
    validate_inventory(arch, source);

    GemmaPackageReport report;
    GemmaGraph graph;
    if (options.quantize_linear_weights_w8a16 && options.quantize_linear_weights_w4a16) {
      throw std::runtime_error("W8A16 and W4A16 weight quantization are mutually exclusive");
    }
    GemmaQuantProfile quant_profile = options.quant_profile;
    if (quant_profile == GemmaQuantProfile::kFp16) {
      if (options.quantize_linear_weights_w4a16) quant_profile = GemmaQuantProfile::kW4A16;
      else if (options.quantize_linear_weights_w8a16) quant_profile = GemmaQuantProfile::kW8A16;
    }
    const bool w8a16 = quant_profile == GemmaQuantProfile::kW8A8 || quant_profile == GemmaQuantProfile::kW8A16;
    const bool w8a8 = quant_profile == GemmaQuantProfile::kW8A8;
    const bool w4a16 = quant_profile == GemmaQuantProfile::kW4A16;
    auto linear_weight = [&](const std::string &name, const std::vector<std::int64_t> &shape,
                             const std::string &hint) -> mlp::Value {
      if (w8a16) {
        return quantized_linear_blob(graph, source, name, shape, &report.weights, &report.quantization,
                                     &report.affine_dequantize_ops, hint);
      }
      if (w4a16) {
        return quantized_linear_blob_w4(graph, source, name, shape, &report.weights, &report.quantization_w4,
                                        &report.blockwise_shift_scale_ops, hint);
      }
      return tensor_blob(graph, source, name, shape, &report.weights, hint);
    };
    // T30a: insert native MIL quantize(int8) -> dequantize(fp16) around every
    // weight-int8 linear activation input with this tensor's calibrated
    // per-input-channel symmetric fp16 scales (zero_point omitted => 0).
    auto activation_pair = [&](mlp::Value x, const GemmaW8A8ScaleVector &scales, const std::string &hint) -> mlp::Value {
      if (!w8a8) return x;
      // Core ML ANE accepts scalar per-tensor activation quantize/dequantize
      // (vector scale falls back the whole graph to CPU). Decompose each
      // calibrated per-input-channel effective scale sc_j into:
      //   fp16 per-channel pre-scale p_j = s0 / sc_j
      //   native scalar quantize/dequantize(scale = s0)
      //   fp16 per-channel post-scale r_j = sc_j / s0
      // so round(x*p_j/s0) == round(x/sc_j) and dequant*r_j ~= q*sc_j.
      float min_scale = 0.0f, max_scale = 0.0f;
      for (std::size_t j = 0; j < scales.width; ++j) {
        const float v = float16_bits_to_float(scales.bits[j]);
        if (!(v > 0.0f) || !std::isfinite(v)) throw std::runtime_error("invalid activation calibration scale");
        if (j == 0 || v < min_scale) min_scale = v;
        if (j == 0 || v > max_scale) max_scale = v;
      }
      const float s0_raw = std::sqrt(min_scale * max_scale);
      std::uint16_t s0_bits = float32_to_float16_bits(s0_raw);
      if (s0_bits == 0 || (s0_bits & 0x7c00u) == 0x7c00u) s0_bits = float32_to_float16_bits(1.0f);
      const float s0 = float16_bits_to_float(s0_bits);
      std::vector<std::uint16_t> pre_bits(scales.width), post_bits(scales.width);
      for (std::size_t j = 0; j < scales.width; ++j) {
        const float sc = float16_bits_to_float(scales.bits[j]);
        const std::uint16_t pre = float32_to_float16_bits(s0 / sc);
        const std::uint16_t post = float32_to_float16_bits(sc / s0);
        if (pre == 0 || (pre & 0x7c00u) == 0x7c00u || post == 0 || (post & 0x7c00u) == 0x7c00u) {
          throw std::runtime_error("W8A8 activation scale split overflows or underflows fp16 for " + hint);
        }
        pre_bits[j] = pre;
        post_bits[j] = post;
      }
      const mlp::Value pre_scale = graph.program.const_f16_bits(pre_bits, {static_cast<std::int64_t>(scales.width)});
      const mlp::Value scaled = graph.mul(x, pre_scale);
      const mlp::Value q = graph.program.quantize_fp16_to_int8_scalar(scaled, s0_bits, hint);
      ++report.activation.quantize_ops;
      const mlp::Value dq = graph.program.dequantize_int8_to_fp16_scalar(q, s0_bits, hint);
      ++report.activation.dequantize_ops;
      const mlp::Value post_scale = graph.program.const_f16_bits(post_bits, {static_cast<std::int64_t>(scales.width)});
      report.activation.scale_channels += scales.width;
      report.activation.scale_bytes += static_cast<std::uint64_t>(scales.width) * 2u;
      report.activation.logical_zero_point_bytes += static_cast<std::uint64_t>(scales.width);
      return graph.mul(dq, post_scale);
    };

    // ---------- weights -> MIL constants in weight.bin ----------
    const std::vector<std::int64_t> hidden_shape = {arch.hidden};
    const std::vector<std::int64_t> square = {arch.hidden, arch.hidden};
    const mlp::Value w_proj = linear_weight("language_model.embedding_projection.weight",
                                            {arch.embedding_dim, arch.hidden}, "Wproj");
    const mlp::Value w_norm = tensor_blob(graph, source, "language_model.norm.weight", hidden_shape,
                                          &report.weights, "Wnorm");
    const mlp::Value w_ple_norm = tensor_blob(graph, source, "language_model.ple.per_layer_projection_norm.weight",
                                              hidden_shape, &report.weights, "Wplen");
    std::vector<std::uint16_t> ple_bits;
    std::vector<std::uint8_t> ple_quantized;
    std::vector<std::uint16_t> ple_scales;
    std::vector<std::uint8_t> ple_w4_packed;
    std::vector<std::uint16_t> ple_w4_scales;
    if (w8a16) {
      std::vector<float> ple_values;
      std::string ple_error;
      const std::vector<std::int64_t> ple_shape = {static_cast<std::int64_t>(arch.layers) * arch.hidden, arch.hidden};
      if (!read_tensor_to_fp32(source, "language_model.ple.per_layer_model_projection.weight", ple_shape,
                               &ple_values, &report.weights, &ple_error) ||
          !quantize_gemma_linear_weight_w8a16(ple_values, ple_shape, &ple_quantized, &ple_scales,
                                              &report.quantization, &ple_error)) {
        throw std::runtime_error(ple_error);
      }
    } else if (w4a16) {
      std::vector<float> ple_values;
      std::string ple_error;
      const std::vector<std::int64_t> ple_shape = {static_cast<std::int64_t>(arch.layers) * arch.hidden, arch.hidden};
      if (!read_tensor_to_fp32(source, "language_model.ple.per_layer_model_projection.weight", ple_shape,
                               &ple_values, &report.weights, &ple_error) ||
          !quantize_gemma_linear_weight_w4a16(ple_values, ple_shape, &ple_w4_packed, &ple_w4_scales,
                                              &report.quantization_w4, &ple_error, arch.hidden)) {
        throw std::runtime_error(ple_error);
      }
    } else {
      std::string ple_error;
      if (!read_tensor_to_fp16(source, "language_model.ple.per_layer_model_projection.weight",
                               {static_cast<std::int64_t>(arch.layers) * arch.hidden, arch.hidden},
                               &ple_bits, &report.weights, &ple_error)) {
        throw std::runtime_error(ple_error);
      }
    }

    struct LayerValues {
      mlp::Value input_layernorm, post_attention_layernorm, pre_feedforward_layernorm, post_feedforward_layernorm,
          ple_post_norm, q_proj, k_proj, v_proj, o_proj, q_norm, k_norm, gate_proj, up_proj, down_proj,
          ple_gate, ple_proj, ple_w, scalar;
    };
    std::vector<LayerValues> weights;
    weights.reserve(static_cast<std::size_t>(arch.layers));
    for (int i = 0; i < arch.layers; ++i) {
      const LayerArch &layer_arch = arch.layer_arch[static_cast<std::size_t>(i)];
      const std::string p = "language_model.layers." + std::to_string(i) + ".";
      const int hd = layer_arch.head_dim;
      const int kv_heads = layer_arch.kv_heads;
      LayerValues lv;
      lv.input_layernorm = tensor_blob(graph, source, p + "input_layernorm.weight", hidden_shape, &report.weights, "Wln");
      lv.post_attention_layernorm = tensor_blob(graph, source, p + "post_attention_layernorm.weight", hidden_shape, &report.weights, "Wln");
      lv.pre_feedforward_layernorm = tensor_blob(graph, source, p + "pre_feedforward_layernorm.weight", hidden_shape, &report.weights, "Wln");
      lv.post_feedforward_layernorm = tensor_blob(graph, source, p + "post_feedforward_layernorm.weight", hidden_shape, &report.weights, "Wln");
      lv.ple_post_norm = tensor_blob(graph, source, p + "ple_block.post_per_layer_input_norm.weight", hidden_shape, &report.weights, "Wln");
      lv.q_proj = linear_weight(p + "self_attn.q_proj.weight", {static_cast<std::int64_t>(arch.num_heads) * hd, arch.hidden}, "Wq");
      lv.k_proj = linear_weight(p + "self_attn.k_proj.weight", {static_cast<std::int64_t>(kv_heads) * hd, arch.hidden}, "Wk");
      lv.v_proj = linear_weight(p + "self_attn.v_proj.weight", {static_cast<std::int64_t>(kv_heads) * hd, arch.hidden}, "Wv");
      lv.o_proj = linear_weight(p + "self_attn.o_proj.weight", {arch.hidden, static_cast<std::int64_t>(arch.num_heads) * hd}, "Wo");
      lv.q_norm = tensor_blob(graph, source, p + "self_attn.q_norm.weight", {hd}, &report.weights, "Wqn");
      lv.k_norm = tensor_blob(graph, source, p + "self_attn.k_norm.weight", {hd}, &report.weights, "Wkn");
      lv.gate_proj = linear_weight(p + "mlp.gate_proj.weight", {arch.intermediate, arch.hidden}, "Wgate");
      lv.up_proj = linear_weight(p + "mlp.up_proj.weight", {arch.intermediate, arch.hidden}, "Wup");
      lv.down_proj = linear_weight(p + "mlp.down_proj.weight", {arch.hidden, arch.intermediate}, "Wdown");
      lv.ple_gate = linear_weight(p + "ple_block.per_layer_input_gate.weight", square, "Wpg");
      lv.ple_proj = linear_weight(p + "ple_block.per_layer_projection.weight", square, "Wpp");
      const std::size_t slab_elements = static_cast<std::size_t>(arch.hidden) * arch.hidden;
      const std::size_t slab_offset = static_cast<std::size_t>(i) * slab_elements;
      if (w8a16) {
        std::vector<std::uint8_t> slab_q(ple_quantized.begin() + static_cast<std::ptrdiff_t>(slab_offset),
                                         ple_quantized.begin() + static_cast<std::ptrdiff_t>(slab_offset + slab_elements));
        const std::size_t scale_offset = static_cast<std::size_t>(i) * static_cast<std::size_t>(arch.hidden);
        std::vector<std::uint16_t> slab_scales(
            ple_scales.begin() + static_cast<std::ptrdiff_t>(scale_offset),
            ple_scales.begin() + static_cast<std::ptrdiff_t>(scale_offset + static_cast<std::size_t>(arch.hidden)));
        const std::vector<std::uint8_t> zero_points(static_cast<std::size_t>(arch.hidden), 0);
        ++report.affine_dequantize_ops;
        lv.ple_w = graph.program.constexpr_affine_dequantize(graph.blobs, slab_q, square, slab_scales,
                                                             {arch.hidden}, zero_points, 0, "Wplew");
      } else if (w4a16) {
        std::vector<std::uint8_t> slab_packed(ple_w4_packed.begin() + static_cast<std::ptrdiff_t>(slab_offset / 2),
                                              ple_w4_packed.begin() + static_cast<std::ptrdiff_t>((slab_offset + slab_elements) / 2));
        const std::size_t block_scale_elements = static_cast<std::size_t>(arch.hidden);
        const std::size_t scale_offset = static_cast<std::size_t>(i) * block_scale_elements;
        std::vector<std::uint16_t> slab_scales(
            ple_w4_scales.begin() + static_cast<std::ptrdiff_t>(scale_offset),
            ple_w4_scales.begin() + static_cast<std::ptrdiff_t>(scale_offset + block_scale_elements));
        const mlp::Shape ple_scale_shape{arch.hidden, 1};
        ++report.blockwise_shift_scale_ops;
        lv.ple_w = graph.program.constexpr_blockwise_shift_scale(graph.blobs, slab_packed, square, slab_scales,
                                                                 ple_scale_shape, "Wplew");
      } else {
        std::vector<std::uint16_t> slab;
        slab.reserve(slab_elements);
        slab.insert(slab.end(), ple_bits.begin() + static_cast<std::ptrdiff_t>(slab_offset),
                    ple_bits.begin() + static_cast<std::ptrdiff_t>(slab_offset + slab_elements));
        lv.ple_w = graph.program.const_blob(graph.blobs, bits_to_bytes(slab), square, "Wplew");
      }
      std::vector<std::uint16_t> scalar_bits;
      std::string scalar_error;
      if (!read_tensor_to_fp16(source, p + "layer_scalar", {1}, &scalar_bits, &report.weights, &scalar_error)) {
        throw std::runtime_error(scalar_error);
      }
      lv.scalar = graph.program.const_f16_bits(scalar_bits, {1});
      weights.push_back(std::move(lv));
    }
    // Zero biases shared by output width (deduplicated in weight.bin).
    auto zero_bias = [&](int width) {
      return graph.program.const_blob(graph.blobs, bits_to_bytes(std::vector<std::uint16_t>(static_cast<std::size_t>(width), 0)),
                                      {width}, "bias");
    };
    const mlp::Value z512 = zero_bias(arch.hidden);
    const mlp::Value z768 = zero_bias(arch.embedding_dim);
    const mlp::Value z1024 = zero_bias(1024);
    const mlp::Value z2048 = zero_bias(arch.intermediate);

    // RoPE tables at absolute positions 0..63 come from the config rope_theta values.
    double theta_swa = 0.0;
    double theta_glb = 0.0;
    for (const LayerArch &layer : arch.layer_arch) {
      if (layer.sliding) theta_swa = layer.rope_theta;
      else theta_glb = layer.rope_theta;
    }
    const mlp::Value cos_swa = graph.program.const_blob(graph.blobs, bits_to_bytes(rope_table_bits(bucket, 256, theta_swa, true)), {bucket, 256}, "tcos");
    const mlp::Value sin_swa = graph.program.const_blob(graph.blobs, bits_to_bytes(rope_table_bits(bucket, 256, theta_swa, false)), {bucket, 256}, "tsin");
    const mlp::Value cos_glb = graph.program.const_blob(graph.blobs, bits_to_bytes(rope_table_bits(bucket, 512, theta_glb, true)), {bucket, 512}, "tcos");
    const mlp::Value sin_glb = graph.program.const_blob(graph.blobs, bits_to_bytes(rope_table_bits(bucket, 512, theta_glb, false)), {bucket, 512}, "tsin");

    // ---------- embed_64 ML Program graph ----------
    const mlp::Value x0{"inputs_embeds", mlp::kDataTypeFloat16, {1, bucket, kHidden}};
    const mlp::Value x0_quantized = activation_pair(x0, kGemmaW8A8X0Scales, "act_x0");
    const mlp::Value global_bias{"global_bias", mlp::kDataTypeFloat16, {1, 1, bucket, bucket}};
    const mlp::Value local_bias{"local_bias", mlp::kDataTypeFloat16, {1, 1, bucket, bucket}};
    const mlp::Value band_bias{"band_bias", mlp::kDataTypeFloat16, {1, 1, bucket, 3 * block_rows}};
    const mlp::Value key_bias{"key_bias", mlp::kDataTypeFloat16, {1, 1, 1, bucket}};
    const mlp::Value pool{"pool", mlp::kDataTypeFloat16, {slots, bucket}};
    mlp::Value x = x0;
    for (int i = 0; i < arch.layers; ++i) {
      const LayerArch &layer_arch = arch.layer_arch[static_cast<std::size_t>(i)];
      const LayerValues &lv = weights[static_cast<std::size_t>(i)];
      const int hd = layer_arch.head_dim;
      const int kvh = layer_arch.kv_heads;
      const int nh = arch.num_heads;
      const int gfold = nh / kvh;
      const bool sliding = layer_arch.sliding;
      const GemmaW8A8LayerScaleSet &obe = kGemmaW8A8LayerScales[static_cast<std::size_t>(i)];
      const mlp::Value h = graph.rms(x, lv.input_layernorm);
      const mlp::Value h_q = activation_pair(h, obe.h, "act_h");
      mlp::Value q = graph.linear(h_q, lv.q_proj, hd == 256 ? z1024 : z2048);
      q = graph.reshape(q, {1, bucket, nh, hd});
      q = graph.transpose(q, {0, 2, 1, 3});
      q = graph.rms(q, lv.q_norm);
      mlp::Value k = graph.linear(h_q, lv.k_proj, z512);
      k = graph.reshape(k, {1, bucket, kvh, hd});
      k = graph.transpose(k, {0, 2, 1, 3});
      k = graph.rms(k, lv.k_norm);
      mlp::Value v = graph.linear(h_q, lv.v_proj, z512);
      v = graph.reshape(v, {1, bucket, kvh, hd});
      v = graph.transpose(v, {0, 2, 1, 3});
      v = graph.rms(v, std::nullopt);
      const mlp::Value &cos_table = sliding ? cos_swa : cos_glb;
      const mlp::Value &sin_table = sliding ? sin_swa : sin_glb;
      auto rope = [&](mlp::Value t) {
        const int half = hd / 2;
        const mlp::Value scaled = graph.mul(t, cos_table);
        const std::vector<std::int32_t> dims = {1, nh, bucket, hd};
        mlp::Value first = graph.slice_by_index(t, {0, 0, 0, half}, dims, {true, true, true, true}, nullptr);
        first = graph.mul(first, graph.program.const_f16_bits({0xbc00u}, {}));
        mlp::Value second = graph.slice_by_index(t, {0, 0, 0, 0}, {1, nh, bucket, half}, {true, true, true, false}, nullptr);
        mlp::Value rotated = graph.concat_last({first, second});
        rotated = graph.mul(rotated, sin_table);
        return graph.add(scaled, rotated);
      };
      const mlp::Value q_rot = rope(q);
      const mlp::Value k_rot = rope(k);
      auto attention = [&](mlp::Value queries, mlp::Value keys, mlp::Value values,
                           const mlp::Value &bias, int query_rows, int key_rows) {
        auto qf = graph.reshape(queries, {1, kvh, static_cast<std::int64_t>(gfold) * query_rows, hd});
        auto scores = graph.matmul(qf, keys, false, true);
        scores = graph.reshape(scores, {1, nh, query_rows, key_rows});
        auto probs = graph.softmax(graph.add(scores, bias));
        probs = graph.reshape(probs, {1, kvh, static_cast<std::int64_t>(gfold) * query_rows, key_rows});
        return graph.reshape(graph.matmul(probs, values, false, false), {1, nh, query_rows, hd});
      };
      mlp::Value att;
      if (!long_window) {
        att = attention(q_rot, k_rot, v, sliding ? local_bias : global_bias, bucket, bucket);
      } else {
        // Each query block still sees all valid keys in a global layer.
        // A local layer needs only the current block and its two neighbors.
        std::vector<mlp::Value> outputs;
        for (int row = 0; row < bucket; row += block_rows) {
          const auto query = graph.slice_by_index(q_rot, {0, 0, row, 0}, {1, nh, row + block_rows, hd},
                                                 {false, false, false, false}, nullptr);
          if (!sliding) {
            outputs.push_back(graph.transpose(attention(query, k_rot, v, key_bias, block_rows, bucket), {0, 1, 3, 2}));
            continue;
          }
          const int band_start = row - block_rows;
          const int key_start = std::max(0, band_start);
          const int key_end = std::min(bucket, row + 2 * block_rows);
          const auto keys = graph.slice_by_index(k_rot, {0, 0, key_start, 0}, {1, kvh, key_end, hd},
                                                {false, false, false, false}, nullptr);
          const auto values = graph.slice_by_index(v, {0, 0, key_start, 0}, {1, kvh, key_end, hd},
                                                  {false, false, false, false}, nullptr);
          const auto bias = graph.slice_by_index(band_bias, {0, 0, row, key_start - band_start},
              {1, 1, row + block_rows, key_end - band_start}, {false, false, false, false}, nullptr);
          outputs.push_back(graph.transpose(attention(query, keys, values, bias, block_rows, key_end - key_start),
                                            {0, 1, 3, 2}));
        }
        att = graph.transpose(graph.concat_last(outputs), {0, 1, 3, 2});
      }
      att = graph.transpose(att, {0, 2, 1, 3});
      att = graph.reshape(att, {1, bucket, static_cast<std::int64_t>(nh) * hd});
      const mlp::Value att_q = activation_pair(att, obe.att, "act_att");
      const mlp::Value o = graph.linear(att_q, lv.o_proj, z512);
      const mlp::Value attn_out = graph.rms(o, lv.post_attention_layernorm);
      const mlp::Value x1 = graph.add(x, attn_out);
      const mlp::Value h2 = graph.rms(x1, lv.pre_feedforward_layernorm);
      const mlp::Value h2_q = activation_pair(h2, obe.h2, "act_h2");
      const mlp::Value gate = graph.linear(h2_q, lv.gate_proj, z2048);
      const mlp::Value up = graph.linear(h2_q, lv.up_proj, z2048);
      const mlp::Value gated = graph.mul(graph.gelu_exact(gate), up);
      const mlp::Value gated_q = activation_pair(gated, obe.gated, "act_gated");
      const mlp::Value down = graph.linear(gated_q, lv.down_proj, z512);
      const mlp::Value ff = graph.rms(down, lv.post_feedforward_layernorm);
      const mlp::Value x2 = graph.add(x1, ff);
      mlp::Value ple = graph.linear(x0_quantized, lv.ple_w, z512);
      ple = graph.mul(ple, graph.program.const_f16_bits({0x29a8u}, {}));
      ple = graph.rms(ple, w_ple_norm);
      const mlp::Value x2_q = activation_pair(x2, obe.x2, "act_x2");
      mlp::Value ple_gate = graph.linear(x2_q, lv.ple_gate, z512);
      ple_gate = graph.gelu_exact(ple_gate);
      mlp::Value gte = graph.mul(ple_gate, ple);
      const mlp::Value gte_q = activation_pair(gte, obe.gte, "act_gte");
      mlp::Value ple_out = graph.linear(gte_q, lv.ple_proj, z512);
      if (w8a8) report.activation.quantized_linear_ops += 10;
      ple_out = graph.rms(ple_out, lv.ple_post_norm);
      const mlp::Value x3 = graph.add(x2, ple_out);
      x = graph.mul(x3, lv.scalar);
    }
    mlp::Value hn = graph.rms(x, w_norm);
    const std::vector<bool> head_squeeze = {true, false, false};
    mlp::Value hs = graph.slice_by_index(hn, {0, 0, 0}, {1, bucket, kHidden}, {false, true, true}, &head_squeeze);
    mlp::Value pooled = graph.matmul(pool, hs, false, false);
    const mlp::Value pooled_q = activation_pair(pooled, kGemmaW8A8PooledScales, "act_pooled");
    mlp::Value e = graph.linear(pooled_q, w_proj, z768);
    if (w8a8) report.activation.quantized_linear_ops += 1;
    mlp::Value emax = graph.reduce_last("reduce_max", graph.abs(e));
    emax = graph.maximum(emax, graph.program.const_f16_bits({0x068eu}, {}));
    mlp::Value ediv = graph.real_div(e, emax);
    mlp::Value esum = graph.reduce_last("reduce_sum", graph.mul(ediv, ediv));
    mlp::Value eadd = graph.add(esum, graph.program.const_f16_bits({0x0011u}, {}));
    mlp::Value eroot = graph.rsqrt(eadd, graph.program.const_f32(1e-12f));
    mlp::Value en = graph.mul(ediv, eroot);
    const mlp::Value dtype_value = graph.program.const_string("fp32");
    (void)graph.program.op("cast", {{"x", {en}}, {"dtype", {dtype_value}}}, mlp::kDataTypeFloat32,
                            {slots, kEmbedding}, "embedding");

    mlp::ModelSpec spec;
    spec.function_name = function_name;
    spec.opset = w8a8 ? "CoreML7" : "CoreML8";
    spec.specification_version = w8a8 ? 8 : 9;
    spec.classic_single_function = w8a8;
    spec.inputs = {{"inputs_embeds", 65552, {1, bucket, kHidden}},
                   {"global_bias", 65552, {1, 1, bucket, bucket}},
                   {"local_bias", 65552, {1, 1, bucket, bucket}},
                   {"pool", 65552, {slots, bucket}}};
    if (long_window) {
      spec.inputs = {{"inputs_embeds", 65552, {1, bucket, kHidden}},
                     {"key_bias", 65552, {1, 1, 1, bucket}},
                     {"band_bias", 65552, {1, 1, bucket, 3 * block_rows}},
                     {"pool", 65552, {slots, bucket}}};
    }
    spec.outputs = {{"embedding", 65568, {slots, kEmbedding}}};
    // iOS18 blockwise INT4 weight op requires the coremltools-compatible
    // single-function description form; multi-function descriptions make this
    // Core ML build schedule the whole graph on CPU with wrong outputs.
    spec.classic_single_function_description = w4a16;
    const std::string model_bytes = graph.program.serialize_model(spec);
    const std::string weight_bytes = graph.blobs.serialize();

    // ---------- external embeddings.bf16 (raw official table) ----------
    std::vector<std::uint8_t> table;
    std::string table_error;
    if (!convert_embedding_table(source, arch, &table, &report, &table_error)) {
      throw std::runtime_error(table_error);
    }

    // ---------- write package + assets into the output directory ----------
    const std::string package_path = output_dir + "/" + package_dir_name;
    const std::string coreml_path = package_path + "/Data/com.apple.CoreML";
    fs::create_directories(coreml_path + "/weights");
    const std::string model_path = coreml_path + "/model.mlmodel";
    const std::string weight_path = coreml_path + "/weights/weight.bin";
    write_text_file(model_path, model_bytes);
    write_text_file(weight_path, weight_bytes);
    static const char *kPackageManifest =
        "{\n"
        "    \"fileFormatVersion\": \"1.0.0\",\n"
        "    \"itemInfoEntries\": {\n"
        "        \"22C12B36-3B73-4306-AB4B-92147B640919\": {\n"
        "            \"author\": \"com.apple.CoreML\",\n"
        "            \"description\": \"CoreML Model Weights\",\n"
        "            \"name\": \"weights\",\n"
        "            \"path\": \"com.apple.CoreML/weights\"\n"
        "        },\n"
        "        \"DE532AB6-1D84-4DCA-AE15-36229747E3A4\": {\n"
        "            \"author\": \"com.apple.CoreML\",\n"
        "            \"description\": \"CoreML Model Specification\",\n"
        "            \"name\": \"model.mlmodel\",\n"
        "            \"path\": \"com.apple.CoreML/model.mlmodel\"\n"
        "        }\n"
        "    },\n"
        "    \"rootModelIdentifier\": \"DE532AB6-1D84-4DCA-AE15-36229747E3A4\"\n"
        "}\n";
    write_text_file(package_path + "/Manifest.json", kPackageManifest);
    const std::string table_path = output_dir + "/embeddings.bf16";
    {
      std::ofstream out(table_path, std::ios::binary | std::ios::trunc);
      if (!out) throw std::runtime_error("cannot write '" + table_path + "'");
      out.write(reinterpret_cast<const char *>(table.data()), static_cast<std::streamsize>(table.size()));
      if (!out) throw std::runtime_error("cannot write '" + table_path + "'");
    }
    if (!options.tokenizer_source_path.empty()) {
      const std::string tokenizer_path = output_dir + "/tokenizer.json";
      std::ifstream in(options.tokenizer_source_path, std::ios::binary);
      if (!in) throw std::runtime_error("cannot read source tokenizer.json");
      std::ofstream out(tokenizer_path, std::ios::binary | std::ios::trunc);
      if (!out) throw std::runtime_error("cannot write '" + tokenizer_path + "'");
      out << in.rdbuf();
      if (!out || in.bad()) throw std::runtime_error("cannot copy tokenizer.json into the cache entry");
    }

    report.operation_count = graph.program.operation_count();
    report.weight_blob_count = graph.blobs.count();
    report.model_bytes = model_bytes.size();
    report.weight_bytes = weight_bytes.size();
    report.model_sha256 = sha256_bytes(model_bytes);
    report.weight_sha256 = sha256_bytes(weight_bytes);
    report.embedding_table_sha256 = sha256_file(table_path);

    // ---------- deterministic conversion report ----------
    Json doc = Json::object();
    doc.set("format", Json("ghostane-embed-gemma-conversion-report/1"));
    doc.set("model_name", Json("embeddinggemma-2"));
    doc.set("function_name", Json(function_name));
    doc.set("bucket_tokens", Json(bucket));
    const std::string effective_profile = w8a8 ? "w8a8" : (w8a16 ? "w8a16" : (w4a16 ? "w4a16" : "fp16"));
    doc.set("profile", Json(effective_profile));
    doc.set("effective_profile", Json(effective_profile));
    doc.set("target_compute_units", Json("cpuAndNeuralEngine"));
    doc.set("weight_precision",
            Json(w8a16 ? "int8-per-output-channel-affine"
                       : (w4a16 ? "int4-per-output-channel-symmetric" : "float16")));
    doc.set("activation_precision",
            Json(w8a8 ? "int8-per-input-channel-affine" : "float16"));
    doc.set("weight_quantization",
            Json(w8a16 ? "constexpr_affine_dequantize-int8-symmetric-per-output-channel"
                       : (w4a16 ? "constexpr_blockwise_shift_scale-int4-symmetric-per-output-channel" : "none")));
    doc.set("activation_quantization",
            Json(w8a8 ? "quantize-dequantize-int8-symmetric-per-input-channel" : "none"));
    doc.set("source_directory_is_read_only", Json(true));
    doc.set("source_kind", Json(options.source_kind));
    doc.set("source_dtype", Json(options.source_dtype));
    if (options.source_details.is_object() && !options.source_details.as_object().empty()) {
      doc.set("source_details", options.source_details);
    }
    doc.set("config", arch.config);
    Json source = Json::object();
    Json files = Json::array();
    if (source_fingerprint != nullptr && !source_fingerprint->files.empty()) {
      source.set("fingerprint_sha256", Json(source_fingerprint->sha256));
      for (const CoreMlFileDigest &digest : source_fingerprint->files) {
        Json item = Json::object();
        item.set("path", Json(digest.path));
        item.set("bytes", Json(static_cast<long long>(digest.bytes)));
        item.set("sha256", Json(digest.sha256));
        files.push(std::move(item));
      }
    }
    source.set("files", std::move(files));
    doc.set("source", std::move(source));
    Json weights_doc = Json::object();
    weights_doc.set("tensors", Json(static_cast<long long>(report.weights.weight_tensors)));
    weights_doc.set("elements", Json(static_cast<long long>(report.weights.weight_elements)));
    weights_doc.set("bf16_tensors", Json(static_cast<long long>(report.weights.bf16_tensors)));
    weights_doc.set("f16_tensors", Json(static_cast<long long>(report.weights.f16_tensors)));
    weights_doc.set("f32_tensors", Json(static_cast<long long>(report.weights.f32_tensors)));
    weights_doc.set("q8_0_tensors", Json(static_cast<long long>(report.weights.q8_0_tensors)));
    weights_doc.set("iq4_nl_tensors", Json(static_cast<long long>(report.weights.iq4_nl_tensors)));
    weights_doc.set("iq4_xs_tensors", Json(static_cast<long long>(report.weights.iq4_xs_tensors)));
    weights_doc.set("q2_k_tensors", Json(static_cast<long long>(report.weights.q2_k_tensors)));
    weights_doc.set("q3_k_tensors", Json(static_cast<long long>(report.weights.q3_k_tensors)));
    weights_doc.set("q4_k_tensors", Json(static_cast<long long>(report.weights.q4_k_tensors)));
    weights_doc.set("q5_k_tensors", Json(static_cast<long long>(report.weights.q5_k_tensors)));
    weights_doc.set("q6_k_tensors", Json(static_cast<long long>(report.weights.q6_k_tensors)));
    weights_doc.set("overflow_count", Json(static_cast<long long>(report.weights.overflow_count)));
    weights_doc.set("nonfinite_count", Json(static_cast<long long>(report.weights.nonfinite_count)));
    weights_doc.set("max_abs", Json(report.weights.max_abs));
    weights_doc.set("fp16_max_finite", Json(65504.0));
    doc.set("weights", std::move(weights_doc));
    if (w8a16) {
      Json quant = Json::object();
      quant.set("scheme", Json(w8a8 ? "w8a8" : "w8a16"));
      quant.set("weight_precision", Json("int8"));
      quant.set("activation_precision", Json("float16"));
      quant.set("op", Json("constexpr_affine_dequantize"));
      quant.set("granularity", Json("per-output-channel"));
      quant.set("axis", Json(0));
      quant.set("quantization_mode", Json("linear_symmetric"));
      quant.set("rounding", Json("round-to-nearest-even"));
      Json int8_range = Json::array();
      int8_range.push(Json(-127));
      int8_range.push(Json(127));
      quant.set("int8_range", std::move(int8_range));
      quant.set("zero_point_dtype", Json("int8"));
      quant.set("scale_dtype", Json("float16"));
      quant.set("source_tensors", Json(static_cast<long long>(report.quantization.source_tensors)));
      quant.set("source_elements", Json(static_cast<long long>(report.quantization.source_elements)));
      quant.set("affine_dequantize_ops", Json(static_cast<long long>(report.affine_dequantize_ops)));
      quant.set("int8_payload_bytes", Json(static_cast<long long>(report.quantization.int8_bytes)));
      quant.set("scale_bytes", Json(static_cast<long long>(report.quantization.scale_bytes)));
      quant.set("logical_zero_point_bytes", Json(static_cast<long long>(report.quantization.zero_point_bytes)));
      quant.set("zero_rows", Json(static_cast<long long>(report.quantization.zero_rows)));
      quant.set("clipped_values", Json(static_cast<long long>(report.quantization.clipped_values)));
      quant.set("max_abs_dequantization_error", Json(report.quantization.max_abs_error));
      quant.set("rms_dequantization_error", Json(report.quantization.rms_error()));
      if (w8a8) {
        quant.set("activation_precision", Json("int8"));
        quant.set("activation_quantization", Json("quantize-dequantize"));
        quant.set("activation_scheme", Json("linear_symmetric"));
        quant.set("activation_granularity", Json("per-input-channel"));
        quant.set("activation_scale_decomposition",
                  Json("effective_per_input_channel_scale = fp16_pre_scale_mul(s0/sc_j) * scalar_mil_quantize_dequantize(scale=s0) * fp16_post_scale_mul(sc_j/s0)"));
        quant.set("activation_mil_quantize_scale", Json("float16-scalar-per-tensor"));
        quant.set("activation_pre_scale_ops", Json(static_cast<long long>(report.activation.quantize_ops)));
        quant.set("activation_post_scale_ops", Json(static_cast<long long>(report.activation.dequantize_ops)));
        quant.set("activation_inline_pre_scale_bytes",
                  Json(static_cast<long long>(report.activation.scale_bytes)));
        quant.set("activation_inline_post_scale_bytes",
                  Json(static_cast<long long>(report.activation.scale_bytes)));
        quant.set("activation_mil_scalar_scale_bytes",
                  Json(static_cast<long long>(report.activation.quantize_ops * 2u)));
        quant.set("activation_axis", Json(-1));
        quant.set("activation_zero_point", Json(0));
        quant.set("activation_zero_point_dtype", Json("int8"));
        quant.set("activation_scale_dtype", Json("float16"));
        quant.set("activation_rounding", Json("round-to-nearest-even"));
        Json act_range = Json::array();
        act_range.push(Json(-128));
        act_range.push(Json(127));
        quant.set("activation_int8_range", std::move(act_range));
        quant.set("activation_quantize_ops", Json(static_cast<long long>(report.activation.quantize_ops)));
        quant.set("activation_dequantize_ops", Json(static_cast<long long>(report.activation.dequantize_ops)));
        quant.set("activation_quantized_linear_ops", Json(static_cast<long long>(report.activation.quantized_linear_ops)));
        quant.set("activation_total_weight_linear_ops", Json(241));
        quant.set("activation_scale_channels", Json(static_cast<long long>(report.activation.scale_channels)));
        quant.set("activation_scale_bytes", Json(static_cast<long long>(report.activation.scale_bytes)));
        quant.set("activation_logical_zero_point_bytes",
                  Json(static_cast<long long>(report.activation.logical_zero_point_bytes)));
        quant.set("activation_scope",
                  Json("all 241 weight-int8 linear inputs: q,k,v,o and gate,up,down projections, per-layer PLE gate/projection "
                       "and PLE model projection, and final embedding projection; per-input-channel scales are applied via fp16 "
                       "pre/post multiplies around native scalar quantize/dequantize (zero_point 0); attention QK^T and softmax*V "
                       "matmuls, norms, activation functions, residuals, elementwise ops and final L2 normalization stay fp16/fp32"));
        Json cal = Json::object();
        cal.set("id", Json(kGemmaW8A8CalibrationId));
        cal.set("source", Json("official-pytorch-fp32-cpu-forward"));
        cal.set("corpus_sha256", Json(kGemmaW8A8CalibrationCorpusSha256));
        cal.set("samples", Json(static_cast<long long>(kGemmaW8A8CalibrationSampleCount)));
        cal.set("default_margin", Json(kGemmaW8A8CalibrationMargin));
        cal.set("pooled_margin", Json(kGemmaW8A8PooledMargin));
        cal.set("scale_bits_sha256", Json(kGemmaW8A8CalibrationScaleSha256));
        quant.set("activation_calibration", std::move(cal));
      }
      doc.set("quantization", std::move(quant));
    } else if (w4a16) {
      Json quant = Json::object();
      quant.set("scheme", Json("w4a16"));
      quant.set("weight_precision", Json("int4"));
      quant.set("activation_precision", Json("float16"));
      quant.set("op", Json("constexpr_blockwise_shift_scale"));
      quant.set("granularity", Json("per-output-channel"));
      quant.set("block_size", Json("input_features"));
      quant.set("scale_shape", Json("[out, 1]"));
      quant.set("axis", Json(0));
      quant.set("quantization_mode", Json("linear_symmetric"));
      quant.set("rounding", Json("round-to-nearest-even"));
      {
        Json int4_range = Json::array();
        int4_range.push(Json(-7));
        int4_range.push(Json(7));
        quant.set("int4_range", std::move(int4_range));
      }
      quant.set("packed_dtype", Json("int4"));
      quant.set("nibble_order", Json("low-nibble-first"));
      quant.set("signed_encoding", Json("twos-complement"));
      quant.set("scale_dtype", Json("float16"));
      quant.set("offset", Json("omitted-implicit-zero"));
      quant.set("source_tensors", Json(static_cast<long long>(report.quantization_w4.source_tensors)));
      quant.set("source_elements", Json(static_cast<long long>(report.quantization_w4.source_elements)));
      quant.set("blocks", Json(static_cast<long long>(report.quantization_w4.blocks)));
      quant.set("blockwise_shift_scale_ops", Json(static_cast<long long>(report.blockwise_shift_scale_ops)));
      quant.set("packed_int4_payload_bytes", Json(static_cast<long long>(report.quantization_w4.packed_int4_bytes)));
      quant.set("scale_bytes", Json(static_cast<long long>(report.quantization_w4.scale_bytes)));
      quant.set("zero_blocks", Json(static_cast<long long>(report.quantization_w4.zero_blocks)));
      quant.set("clipped_values", Json(static_cast<long long>(report.quantization_w4.clipped_values)));
      quant.set("max_abs_dequantization_error", Json(report.quantization_w4.max_abs_error));
      quant.set("rms_dequantization_error", Json(report.quantization_w4.rms_error()));
      doc.set("quantization", std::move(quant));
    }
    Json table_doc = Json::object();
    table_doc.set("file", Json("embeddings.bf16"));
    table_doc.set("source_dtype", Json(report.embedding_table_source_dtype));
    table_doc.set("dtype", Json("bfloat16"));
    {
      Json shape = Json::array();
      shape.push(Json(arch.vocab));
      shape.push(Json(arch.hidden));
      table_doc.set("shape", std::move(shape));
    }
    table_doc.set("elements", Json(static_cast<long long>(report.embedding_table_elements)));
    table_doc.set("bytes", Json(static_cast<long long>(report.embedding_table_bytes)));
    table_doc.set("nonfinite_count", Json(static_cast<long long>(report.embedding_table_nonfinite)));
    table_doc.set("overflow_count", Json(static_cast<long long>(report.embedding_table_overflow)));
    table_doc.set("max_abs", Json(report.embedding_table_max_abs));
    table_doc.set("sha256", Json(report.embedding_table_sha256));
    doc.set("embedding_table", std::move(table_doc));
    Json package = Json::object();
    package.set("operations", Json(static_cast<long long>(report.operation_count)));
    package.set("weight_blobs", Json(static_cast<long long>(report.weight_blob_count)));
    package.set("model_mlmodel_bytes", Json(static_cast<long long>(report.model_bytes)));
    package.set("model_mlmodel_sha256", Json(report.model_sha256));
    package.set("weight_bin_bytes", Json(static_cast<long long>(report.weight_bytes)));
    package.set("weight_bin_sha256", Json(report.weight_sha256));
    doc.set("package", std::move(package));
    Json outputs = Json::array();
    std::vector<std::string> output_files = {package_dir_name + "/Manifest.json",
                                             package_dir_name + "/Data/com.apple.CoreML/model.mlmodel",
                                             package_dir_name + "/Data/com.apple.CoreML/weights/weight.bin",
                                             std::string("embeddings.bf16")};
    if (!options.tokenizer_source_path.empty()) output_files.push_back("tokenizer.json");
    for (const std::string &relative : output_files) {
      const std::string path = output_dir + "/" + relative;
      Json item = Json::object();
      item.set("path", Json(relative));
      item.set("bytes", Json(static_cast<long long>(fs::file_size(path))));
      item.set("sha256", Json(sha256_file(path)));
      outputs.push(std::move(item));
    }
    doc.set("outputs", std::move(outputs));
    const std::string report_path = output_dir + "/" + kConversationReportName;
    write_text_file(report_path, doc.dump(2) + "\n");
    report.report_path = report_path;
    if (report_out != nullptr) *report_out = std::move(report);
    if (error != nullptr) error->clear();
    return true;
  } catch (const std::exception &e) {
    const std::string prefix = options.source_kind == "safetensors-directory" ? "Gemma safetensors conversion failed: "
                               : (options.source_kind == "gguf-file" ? "Gemma GGUF conversion failed: "
                               : (options.source_kind == "mlx-affine-directory" ? "Gemma MLX affine conversion failed: "
                               : (options.source_kind == "mlx-mxfp-directory" ? "Gemma MLX MXFP conversion failed: "
                               : (options.source_kind == "mlx-nvfp4-directory" ? "Gemma MLX NVFP4 conversion failed: "
                                                                                 : "Gemma conversion failed: "))));
    if (error != nullptr) *error = prefix + e.what();
    return false;
  }
}

bool generate_gemma_coreml_package(const std::string &model_dir, const std::string &output_dir,
                                   const CoreMlSourceFingerprint *source_fingerprint,
                                   GemmaPackageReport *report_out, std::string *error,
                                   GemmaQuantProfile profile) {
  try {
    std::string read_error;
    bool arch_ok = false;
    const Architecture arch = load_architecture(model_dir, &arch_ok, &read_error);
    if (!arch_ok) throw std::runtime_error(read_error);
    for (const char *name : {"model.safetensors", "tokenizer.json"}) {
      if (!regular_file(model_dir + "/" + name)) {
        throw std::runtime_error("EmbeddingGemma 2 safetensors source is missing '" + std::string(name) + "'");
      }
    }
    const SafetensorsFile file = SafetensorsFile::open_readonly(model_dir + "/model.safetensors");
    const SafetensorsWeightSource source(file);
    GemmaPackageOptions options;
    options.tokenizer_source_path = model_dir + "/tokenizer.json";
    options.quant_profile = profile;
    options.quantize_linear_weights_w8a16 = profile == GemmaQuantProfile::kW8A16;
    options.quantize_linear_weights_w4a16 = profile == GemmaQuantProfile::kW4A16;
    return generate_gemma_package_from_source(arch.config, source, options, output_dir, source_fingerprint,
                                              report_out, error);
  } catch (const std::exception &e) {
    if (error != nullptr) *error = std::string("Gemma safetensors conversion failed: ") + e.what();
    return false;
  }
}

bool generate_gemma_text_bucket_package(const std::string &model_dir, const std::string &output_dir,
                                        int bucket_tokens, int slots, const std::string &function_name,
                                        const std::string &package_dir_name,
                                        const CoreMlSourceFingerprint *source_fingerprint,
                                        GemmaPackageReport *report_out, std::string *error) {
  if (bucket_tokens <= 0 || slots <= 0 || function_name.empty() || package_dir_name.empty()) {
    if (error != nullptr) *error = "invalid text bucket package parameters";
    return false;
  }
  try {
    std::string read_error;
    bool arch_ok = false;
    const Architecture arch = load_architecture(model_dir, &arch_ok, &read_error);
    if (!arch_ok) throw std::runtime_error(read_error);
    for (const char *name : {"model.safetensors", "tokenizer.json"}) {
      if (!regular_file(model_dir + "/" + name)) {
        throw std::runtime_error("EmbeddingGemma 2 safetensors source is missing '" + std::string(name) + "'");
      }
    }
    const SafetensorsFile file = SafetensorsFile::open_readonly(model_dir + "/model.safetensors");
    const SafetensorsWeightSource source(file);
    GemmaPackageOptions options;
    options.tokenizer_source_path = model_dir + "/tokenizer.json";
    options.bucket_tokens = bucket_tokens;
    options.slots = slots;
    options.function_name = function_name;
    options.package_dir_name = package_dir_name;
    return generate_gemma_package_from_source(arch.config, source, options, output_dir, source_fingerprint,
                                              report_out, error);
  } catch (const std::exception &e) {
    if (error != nullptr) *error = std::string("Gemma safetensors conversion failed: ") + e.what();
    return false;
  }
}


bool generate_gemma_coreml_package(const std::string &model_dir, const std::string &output_dir,
                                   CoreMlSourceFingerprint *source_fingerprint,
                                   GemmaPackageReport *report_out, std::string *error,
                                   bool quantize_linear_weights_w8a16,
                                   bool quantize_linear_weights_w4a16) {
  if (quantize_linear_weights_w8a16 && quantize_linear_weights_w4a16) {
    if (error) *error = "W8A16 and W4A16 weight quantization are mutually exclusive";
    return false;
  }
  const GemmaQuantProfile profile = quantize_linear_weights_w4a16
                                        ? GemmaQuantProfile::kW4A16
                                        : (quantize_linear_weights_w8a16 ? GemmaQuantProfile::kW8A16
                                                                         : GemmaQuantProfile::kFp16);
  return generate_gemma_coreml_package(model_dir, output_dir, source_fingerprint, report_out, error, profile);
}

}  // namespace ghostane
