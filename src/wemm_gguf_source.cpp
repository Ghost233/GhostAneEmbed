#include "wemm_gguf_source.h"

#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

#include "wemm_model.h"
#include "wemm_tokenizer.h"

namespace ghostane {
namespace {

const gguf::MetaValue *meta(const gguf::Metadata &metadata, const char *key) {
  const auto it = metadata.values.find(key);
  return it == metadata.values.end() ? nullptr : &it->second;
}

bool fail(std::string *error, const std::string &message) {
  if (error != nullptr) *error = message;
  return false;
}

bool meta_string(const gguf::Metadata &metadata, const char *key, std::string *out) {
  const gguf::MetaValue *value = meta(metadata, key);
  if (value == nullptr || value->kind != gguf::MetaValue::Kind::String) return false;
  *out = value->string;
  return true;
}

bool require_integer(const gguf::Metadata &metadata, const char *key, std::int64_t expected,
                     std::string *error) {
  const gguf::MetaValue *value = meta(metadata, key);
  if (value == nullptr || value->kind != gguf::MetaValue::Kind::Integer) {
    return fail(error, "GGUF metadata '" + std::string(key) + "' is missing or not an integer (expected " +
                           std::to_string(expected) + ")");
  }
  if (value->integer != expected) {
    return fail(error, "unsupported WeMM GGUF qwen35 architecture: " + std::string(key) + "=" +
                           std::to_string(value->integer) + " (expected " + std::to_string(expected) + ")");
  }
  return true;
}

bool require_float_close(const gguf::Metadata &metadata, const char *key, double expected, double tolerance,
                         std::string *error) {
  const gguf::MetaValue *value = meta(metadata, key);
  if (value == nullptr || value->kind != gguf::MetaValue::Kind::Float || !std::isfinite(value->floating)) {
    return fail(error, "GGUF metadata '" + std::string(key) + "' is missing or not a finite float (expected " +
                           std::to_string(expected) + ")");
  }
  if (std::fabs(value->floating - expected) > tolerance) {
    return fail(error, "unsupported WeMM GGUF qwen35 architecture: " + std::string(key) + "=" +
                           std::to_string(value->floating) + " (expected " + std::to_string(expected) + ")");
  }
  return true;
}

std::vector<std::uint64_t> reversed_shape(const std::vector<std::int64_t> &canonical) {
  std::vector<std::uint64_t> out;
  out.reserve(canonical.size());
  for (auto it = canonical.rbegin(); it != canonical.rend(); ++it) out.push_back(static_cast<std::uint64_t>(*it));
  return out;
}

std::string shape_text_u64(const std::vector<std::uint64_t> &dims) {
  std::string out = "[";
  for (std::size_t i = 0; i < dims.size(); ++i) {
    if (i != 0) out += ", ";
    out += std::to_string(dims[i]);
  }
  return out + "]";
}

std::string shape_text_i64(const std::vector<std::int64_t> &dims) {
  std::string out = "[";
  for (std::size_t i = 0; i < dims.size(); ++i) {
    if (i != 0) out += ", ";
    out += std::to_string(dims[i]);
  }
  return out + "]";
}

std::string lower_type_name(const std::string &type_name) {
  std::string out;
  out.reserve(type_name.size());
  for (const char c : type_name) out.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c);
  return out;
}

bool quantized_type(const gguf::TensorInfo &info) {
  return info.ggml_type == 8 || gguf::is_k_quant_type(info.ggml_type);
}

const std::vector<WemmGgufTensorMapping> &build_mappings() {
  static const std::vector<WemmGgufTensorMapping> mappings = [] {
    // Fixed WeMM-Embedding-Omni-0.9B text-trunk geometry (validated against the
    // official config.json by validate_wemm_config).
    constexpr std::int64_t H = 1024;
    constexpr std::int64_t I = 3584;
    constexpr std::int64_t V = 248078;
    constexpr std::int64_t gdn_heads = 16;
    constexpr std::int64_t key_dim = 16 * 128;
    constexpr std::int64_t value_dim = 16 * 128;
    constexpr std::int64_t conv_dim = key_dim * 2 + value_dim;
    constexpr std::int64_t q_out = 8 * 256 * 2;
    constexpr std::int64_t kv_out = 2 * 256;
    constexpr std::int64_t q_stride = 8 * 256;
    constexpr std::int64_t attn_head_dim = 256;
    constexpr std::int64_t conv_kernel = 4;
    std::vector<WemmGgufTensorMapping> out;
    auto add = [&](const std::string &canonical, const std::string &gguf_name,
                   std::vector<std::int64_t> canonical_shape, WemmGgufTensorMapping::Transform transform,
                   bool auxiliary, const std::vector<std::uint64_t> *explicit_gguf_shape = nullptr) {
      WemmGgufTensorMapping m;
      m.canonical = canonical;
      m.gguf = gguf_name;
      m.canonical_shape = std::move(canonical_shape);
      m.gguf_shape = explicit_gguf_shape != nullptr ? *explicit_gguf_shape : reversed_shape(m.canonical_shape);
      m.transform = transform;
      m.auxiliary = auxiliary;
      out.push_back(std::move(m));
    };
    using T = WemmGgufTensorMapping::Transform;
    add("model.language_model.embed_tokens.weight", "token_embd.weight", {V, H}, T::kNone, false);
    add("model.language_model.norm.weight", "output_norm.weight", {H}, T::kPlusOneSubtract, true);
    for (int layer = 0; layer < 24; ++layer) {
      const std::string cbase = "model.language_model.layers." + std::to_string(layer) + ".";
      const std::string gbase = "blk." + std::to_string(layer) + ".";
      add(cbase + "input_layernorm.weight", gbase + "attn_norm.weight", {H}, T::kPlusOneSubtract, true);
      add(cbase + "post_attention_layernorm.weight", gbase + "post_attention_norm.weight", {H},
          T::kPlusOneSubtract, true);
      add(cbase + "mlp.gate_proj.weight", gbase + "ffn_gate.weight", {I, H}, T::kNone, false);
      add(cbase + "mlp.up_proj.weight", gbase + "ffn_up.weight", {I, H}, T::kNone, false);
      add(cbase + "mlp.down_proj.weight", gbase + "ffn_down.weight", {H, I}, T::kNone, false);
      if ((layer % 4) != 3) {
        const std::string ca = cbase + "linear_attn.";
        const std::string ga = gbase;
        add(ca + "in_proj_qkv.weight", ga + "attn_qkv.weight", {conv_dim, H}, T::kNone, false);
        add(ca + "in_proj_z.weight", ga + "attn_gate.weight", {value_dim, H}, T::kNone, false);
        add(ca + "in_proj_b.weight", ga + "ssm_beta.weight", {gdn_heads, H}, T::kNone, false);
        add(ca + "in_proj_a.weight", ga + "ssm_alpha.weight", {gdn_heads, H}, T::kNone, false);
        add(ca + "out_proj.weight", ga + "ssm_out.weight", {H, value_dim}, T::kNone, false);
        const std::vector<std::uint64_t> conv_gguf = {static_cast<std::uint64_t>(conv_kernel),
                                                       static_cast<std::uint64_t>(conv_dim)};
        add(ca + "conv1d.weight", ga + "ssm_conv1d.weight", {conv_dim, 1, conv_kernel}, T::kNone, true, &conv_gguf);
        add(ca + "A_log", ga + "ssm_a", {gdn_heads}, T::kNegExpALogToLog, true);
        add(ca + "dt_bias", ga + "ssm_dt.bias", {gdn_heads}, T::kNone, true);
        add(ca + "norm.weight", ga + "ssm_norm.weight", {128}, T::kNone, true);
      } else {
        const std::string ca = cbase + "self_attn.";
        const std::string ga = gbase;
        add(ca + "q_proj.weight", ga + "attn_q.weight", {q_out, H}, T::kNone, false);
        add(ca + "k_proj.weight", ga + "attn_k.weight", {kv_out, H}, T::kNone, false);
        add(ca + "v_proj.weight", ga + "attn_v.weight", {kv_out, H}, T::kNone, false);
        add(ca + "o_proj.weight", ga + "attn_output.weight", {H, q_stride}, T::kNone, false);
        add(ca + "q_norm.weight", ga + "attn_q_norm.weight", {attn_head_dim}, T::kPlusOneSubtract, true);
        add(ca + "k_norm.weight", ga + "attn_k_norm.weight", {attn_head_dim}, T::kPlusOneSubtract, true);
      }
    }
    return out;
  }();
  return mappings;
}

const char *transform_name(WemmGgufTensorMapping::Transform t) {
  switch (t) {
    case WemmGgufTensorMapping::Transform::kNone: return "none";
    case WemmGgufTensorMapping::Transform::kPlusOneSubtract: return "plus_one_subtract";
    case WemmGgufTensorMapping::Transform::kNegExpALogToLog: return "neg_exp_a_log_to_log";
  }
  return "none";
}

float f16_bits_to_float(std::uint16_t bits) {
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

float bf16_bits_to_float(std::uint16_t bits) {
  const std::uint32_t widened = static_cast<std::uint32_t>(bits) << 16;
  float value = 0.0f;
  std::memcpy(&value, &widened, sizeof(value));
  return value;
}

bool decode_raw(const gguf::TensorInfo &info, const std::uint8_t *data, std::vector<float> *out,
                std::string *error) {
  std::uint64_t elements = 1;
  for (const std::uint64_t dim : info.dimensions) {
    if (dim != 0 && elements > std::numeric_limits<std::uint64_t>::max() / dim) {
      return fail(error, "tensor '" + info.name + "' element count overflows");
    }
    elements *= dim;
  }
  if (elements > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max() / sizeof(float))) {
    return fail(error, "tensor '" + info.name + "' is too large to decode");
  }
  out->clear();
  if (info.ggml_type == 0) {  // F32
    if (info.byte_size != elements * 4ull) return fail(error, "tensor '" + info.name + "' F32 byte size mismatch");
    out->resize(static_cast<std::size_t>(elements));
    for (std::uint64_t i = 0; i < elements; ++i) {
      std::uint32_t bits = 0;
      std::memcpy(&bits, data + i * 4, 4);
      float value = 0.0f;
      std::memcpy(&value, &bits, 4);
      (*out)[static_cast<std::size_t>(i)] = value;
    }
    return true;
  }
  if (info.ggml_type == 1 || info.ggml_type == 30) {  // F16 / BF16
    if (info.byte_size != elements * 2ull) return fail(error, "tensor '" + info.name + "' 16-bit byte size mismatch");
    out->resize(static_cast<std::size_t>(elements));
    for (std::uint64_t i = 0; i < elements; ++i) {
      const std::uint16_t bits = static_cast<std::uint16_t>(data[i * 2] | (static_cast<std::uint16_t>(data[i * 2 + 1]) << 8));
      (*out)[static_cast<std::size_t>(i)] = info.ggml_type == 1 ? f16_bits_to_float(bits) : bf16_bits_to_float(bits);
    }
    return true;
  }
  if (info.ggml_type == 8) {
    std::vector<float> values;
    std::string decode_error;
    if (!gguf::q8_0_dequantize(data, info.byte_size, elements, &values, &decode_error)) {
      return fail(error, "tensor '" + info.name + "' (" + info.type_name + ") decode failed: " + decode_error);
    }
    *out = std::move(values);
    return true;
  }
  if (gguf::is_k_quant_type(info.ggml_type)) {
    std::vector<float> values;
    std::string decode_error;
    if (!gguf::k_quant_dequantize(info.ggml_type, data, info.byte_size, elements, &values, &decode_error)) {
      return fail(error, "tensor '" + info.name + "' (" + info.type_name + ") decode failed: " + decode_error);
    }
    *out = std::move(values);
    return true;
  }
  return fail(error, "tensor '" + info.name + "' has unsupported GGML type " + info.type_name +
                         " for WeMM GGUF import (supported: F32, F16, BF16, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K)");
}

}  // namespace

const std::vector<WemmGgufTensorMapping> &wemm_gguf_tensor_mappings() { return build_mappings(); }

bool wemm_gguf_decode_raw_tensor(const gguf::TensorInfo &info, const std::uint8_t *data,
                                 std::vector<float> *out, std::string *error) {
  return decode_raw(info, data, out, error);
}

const WemmGgufTensorMapping *wemm_gguf_find_by_canonical(const std::string &canonical) {
  for (const WemmGgufTensorMapping &m : wemm_gguf_tensor_mappings()) {
    if (m.canonical == canonical) return &m;
  }
  return nullptr;
}

const WemmGgufTensorMapping *wemm_gguf_find_by_gguf(const std::string &gguf_name) {
  for (const WemmGgufTensorMapping &m : wemm_gguf_tensor_mappings()) {
    if (m.gguf == gguf_name) return &m;
  }
  return nullptr;
}

bool wemm_gguf_metadata_is_candidate(const gguf::Metadata &metadata) {
  std::string architecture;
  if (!meta_string(metadata, "general.architecture", &architecture)) return false;
  return architecture == "qwen35";
}

bool wemm_gguf_path_is_file(const std::string &path) {
  struct stat st {};
  if (::stat(path.c_str(), &st) != 0) return false;
  return S_ISREG(st.st_mode);
}

bool wemm_gguf_parse_config(const gguf::Metadata &metadata, WemmConfig *out, std::string *error) {
  std::string architecture;
  if (!meta_string(metadata, "general.architecture", &architecture) || architecture != "qwen35") {
    return fail(error, "unsupported WeMM GGUF architecture: general.architecture='" + architecture +
                           "' (expected 'qwen35' for a WeMM-Embedding-Omni-0.9B GGUF text pack)");
  }
  WemmConfig cfg;
  if (!require_integer(metadata, "qwen35.block_count", 24, error) ||
      !require_integer(metadata, "qwen35.embedding_length", 1024, error) ||
      !require_integer(metadata, "qwen35.feed_forward_length", 3584, error) ||
      !require_integer(metadata, "qwen35.attention.head_count", 8, error) ||
      !require_integer(metadata, "qwen35.attention.head_count_kv", 2, error) ||
      !require_integer(metadata, "qwen35.attention.key_length", 256, error) ||
      !require_integer(metadata, "qwen35.attention.value_length", 256, error) ||
      !require_float_close(metadata, "qwen35.attention.layer_norm_rms_epsilon", 1e-6, 1e-9, error) ||
      !require_float_close(metadata, "qwen35.rope.freq_base", 1e7, 1.0, error) ||
      !require_integer(metadata, "qwen35.rope.dimension_count", 64, error) ||
      !require_integer(metadata, "qwen35.ssm.conv_kernel", 4, error) ||
      !require_integer(metadata, "qwen35.ssm.state_size", 128, error) ||
      !require_integer(metadata, "qwen35.ssm.group_count", 16, error) ||
      !require_integer(metadata, "qwen35.ssm.time_step_rank", 16, error) ||
      !require_integer(metadata, "qwen35.ssm.inner_size", 2048, error) ||
      !require_integer(metadata, "qwen35.full_attention_interval", 4, error) ||
      !require_integer(metadata, "qwen35.vocab_size", 248078, error)) {
    return false;
  }
  const gguf::MetaValue *context = meta(metadata, "qwen35.context_length");
  if (context == nullptr || context->kind != gguf::MetaValue::Kind::Integer || context->integer < 32768) {
    return fail(error, "GGUF metadata 'qwen35.context_length' is missing or below the WeMM-0.9B 32768-token contract");
  }
  const gguf::MetaValue *token_id = meta(metadata, "wemm.embedding_token_id");
  if (token_id == nullptr || token_id->kind != gguf::MetaValue::Kind::Integer) {
    return fail(error, "GGUF metadata 'wemm.embedding_token_id' is missing or not an integer (expected the "
                       "WeMM-Embedding-Omni-0.9B <embedding> token id 248077)");
  }
  const gguf::MetaValue *recurrent = meta(metadata, "qwen35.attention.recurrent_layers");
  if (recurrent == nullptr || recurrent->kind != gguf::MetaValue::Kind::Integers ||
      recurrent->integers.size() != 24) {
    return fail(error, "GGUF metadata 'qwen35.attention.recurrent_layers' must list 24 booleans/integers");
  }
  for (std::size_t layer = 0; layer < 24; ++layer) {
    const std::int64_t actual = recurrent->integers[layer];
    const std::int64_t expected = (layer % 4 == 3) ? 0 : 1;
    if (actual != 0 && actual != 1) {
      return fail(error, "GGUF metadata 'qwen35.attention.recurrent_layers[" + std::to_string(layer) +
                             "]' must be boolean 0/1, got " + std::to_string(actual));
    }
    if (actual != expected) {
      return fail(error, "GGUF metadata 'qwen35.attention.recurrent_layers' pattern mismatch at layer " +
                             std::to_string(layer) + ": got " + std::to_string(actual) + " (expected " +
                             std::to_string(expected) + " for the official every-4th full-attention pattern)");
    }
  }
  cfg.architectures = "WeMMEmbeddingOmniModel";  // canonical driver identity mapped from qwen35 + wemm.*
  cfg.hidden_size = 1024;
  cfg.num_hidden_layers = 24;
  cfg.num_attention_heads = 8;
  cfg.num_key_value_heads = 2;
  cfg.head_dim = 256;
  cfg.linear_num_key_heads = 16;
  cfg.linear_num_value_heads = 16;
  cfg.linear_key_head_dim = 128;
  cfg.linear_value_head_dim = 128;
  cfg.linear_conv_kernel_dim = 4;
  cfg.intermediate_size = 3584;
  cfg.rms_norm_eps = 1e-6f;
  cfg.rope_theta = 1e7f;
  cfg.rotary_dim = 64;
  cfg.vocab_size = 248078;
  cfg.embedding_token_id = static_cast<int>(token_id->integer);
  cfg.output_dimension = 1024;
  cfg.mrl_dimensions = {64, 128, 256, 512, 1024};
  cfg.pooling_normalization = "bf16_prefix";
  cfg.pooling_type = "LAST";
  cfg.max_tokens = 32768;
  cfg.attention_bias = false;
  cfg.attn_output_gate = true;
  cfg.tie_word_embeddings = true;
  cfg.hidden_act = "silu";
  cfg.layer_types.reserve(24);
  for (int layer = 0; layer < 24; ++layer) cfg.layer_types.push_back((layer % 4 == 3) ? "full_attention" : "linear_attention");
  std::string validation_error;
  if (!validate_wemm_config(cfg, &validation_error)) {
    return fail(error, "WeMM GGUF config: " + validation_error);
  }
  if (out != nullptr) *out = std::move(cfg);
  if (error != nullptr) error->clear();
  return true;
}

bool wemm_gguf_load_config(const std::string &path, WemmConfig *out, std::string *error) {
  std::string read_error;
  const std::optional<gguf::Metadata> metadata = gguf::read_metadata(path, &read_error);
  if (!metadata) return fail(error, "failed to read GGUF metadata from '" + path + "': " + read_error);
  return wemm_gguf_parse_config(*metadata, out, error);
}

bool wemm_gguf_validate_tensor(const WemmGgufTensorMapping &mapping, const gguf::TensorInfo &info,
                               std::string *error) {
  // T53a: auxiliary/norm tensors are always read as high precision. Check the
  // exact type allowlist instead of only Q8_0/K-quants so shared-decoder types
  // that WeMM does not support (for example IQ4_NL/IQ4_XS) are rejected here
  // with the same named high-precision diagnostic, not later during decoding.
  if (mapping.auxiliary && info.ggml_type != 0 && info.ggml_type != 1 && info.ggml_type != 30) {
    return fail(error, "tensor '" + info.name + "' (canonical '" + mapping.canonical + "') is a norm/auxiliary "
                       "tensor and must remain high precision F32/F16/BF16; found " + info.type_name);
  }
  if (!mapping.auxiliary && info.ggml_type != 0 && info.ggml_type != 1 && info.ggml_type != 30 &&
      info.ggml_type != 8 && !gguf::is_k_quant_type(info.ggml_type)) {
    return fail(error, "tensor '" + info.name + "' (canonical '" + mapping.canonical + "') has unsupported type " +
                           info.type_name + " (expected F32, F16, BF16, Q8_0 or K-quant Q2_K..Q6_K)");
  }
  if (info.dimensions != mapping.gguf_shape) {
    return fail(error, "tensor '" + info.name + "' (canonical '" + mapping.canonical + "') has shape " +
                           shape_text_u64(info.dimensions) + ", expected " + shape_text_u64(mapping.gguf_shape) +
                           " (" + shape_text_i64(mapping.canonical_shape) + " canonical)");
  }
  if (error != nullptr) error->clear();
  return true;
}

bool wemm_gguf_validate_inventory(const gguf::MappedModel &model, std::string *error) {
  for (const gguf::TensorInfo &tensor : model.tensors()) {
    if (wemm_gguf_find_by_gguf(tensor.name) == nullptr) {
      return fail(error, "WeMM GGUF text pack contains unsupported non-text or extra tensor '" + tensor.name +
                             "' (type " + tensor.type_name +
                             "); T26 imports text-trunk language packs only (vision/audio/media tensors are rejected)");
    }
  }
  for (const WemmGgufTensorMapping &m : wemm_gguf_tensor_mappings()) {
    const gguf::TensorInfo *info = model.find_tensor(m.gguf);
    if (info == nullptr) {
      return fail(error, "WeMM GGUF text pack is missing tensor '" + m.gguf + "' (canonical '" + m.canonical + "')");
    }
    if (!wemm_gguf_validate_tensor(m, *info, error)) return false;
  }
  if (model.tensors().size() != wemm_gguf_tensor_mappings().size()) {
    return fail(error, "WeMM GGUF text pack tensor count " + std::to_string(model.tensors().size()) +
                           " does not match the 320-tensor WeMM-0.9B text-trunk inventory");
  }
  if (error != nullptr) error->clear();
  return true;
}

std::string wemm_gguf_source_dtype(const gguf::MappedModel &model) {
  std::map<std::uint32_t, std::string> quant_types;
  std::set<std::string> high_precision;
  for (const gguf::TensorInfo &tensor : model.tensors()) {
    if (quantized_type(tensor)) {
      quant_types.emplace(tensor.ggml_type, lower_type_name(tensor.type_name));
    } else if (tensor.ggml_type == 0 || tensor.ggml_type == 1 || tensor.ggml_type == 30) {
      high_precision.insert(tensor.type_name);
    }
  }
  if (!quant_types.empty()) {
    std::string out;
    for (const auto &entry : quant_types) {
      if (!out.empty()) out += "+";
      out += entry.second;
    }
    return out + "-gguf";
  }
  const bool f16 = high_precision.count("F16") != 0;
  const bool bf16 = high_precision.count("BF16") != 0;
  if (f16 && bf16) return "f16+bf16-gguf";
  if (f16) return "f16-gguf";
  if (bf16) return "bf16-gguf";
  return "f32-gguf";
}

bool wemm_gguf_decode_tensor(const gguf::MappedModel &model, const WemmGgufTensorMapping &mapping,
                             std::vector<float> *out, std::string *error) {
  const gguf::TensorInfo *info = model.find_tensor(mapping.gguf);
  if (info == nullptr) {
    return fail(error, "WeMM GGUF text pack is missing tensor '" + mapping.gguf + "' (canonical '" +
                           mapping.canonical + "')");
  }
  if (!wemm_gguf_validate_tensor(mapping, *info, error)) return false;
  std::vector<float> values;
  if (!decode_raw(*info, model.tensor_bytes(*info), &values, error)) return false;
  if (mapping.transform == WemmGgufTensorMapping::Transform::kPlusOneSubtract) {
    for (float &value : values) value -= 1.0f;
  } else if (mapping.transform == WemmGgufTensorMapping::Transform::kNegExpALogToLog) {
    for (float &value : values) {
      if (!std::isfinite(value) || !(value < 0.0f)) {
        return fail(error, "tensor '" + info->name + "' (canonical '" + mapping.canonical +
                               "') ssm_a transform requires finite negative -exp(A_log) values; found " +
                               std::to_string(value));
      }
      value = std::log(-value);
    }
  }
  for (const float value : values) {
    if (!std::isfinite(value)) {
      return fail(error, "tensor '" + info->name + "' (canonical '" + mapping.canonical +
                             "') contains a non-finite decoded/transformed value");
    }
  }
  if (out != nullptr) *out = std::move(values);
  if (error != nullptr) error->clear();
  return true;
}

Json wemm_gguf_manifest_details(const gguf::MappedModel &model) {
  Json details = Json::object();
  details.set("format", Json("gguf"));
  details.set("reader", Json("gguf::MappedModel O_RDONLY/PROT_READ/MAP_PRIVATE"));
  std::string architecture;
  if (meta_string(model.metadata(), "general.architecture", &architecture)) {
    details.set("general_architecture", Json(architecture));
  }
  details.set("source_dtype", Json(wemm_gguf_source_dtype(model)));
  details.set("tensor_count", Json(static_cast<long long>(model.tensors().size())));
  details.set("text_tensor_count", Json(static_cast<long long>(wemm_gguf_tensor_mappings().size())));
  std::map<std::uint32_t, long long> type_counts;
  for (const gguf::TensorInfo &tensor : model.tensors()) type_counts[tensor.ggml_type]++;
  Json counts = Json::object();
  for (const auto &entry : type_counts) {
    std::string name = "unknown";
    for (const gguf::TensorInfo &tensor : model.tensors()) {
      if (tensor.ggml_type == entry.first) {
        name = tensor.type_name;
        break;
      }
    }
    counts.set(name.c_str(), Json(entry.second));
  }
  details.set("tensor_type_counts", std::move(counts));
  Json tensors = Json::array();
  for (const WemmGgufTensorMapping &mapping : wemm_gguf_tensor_mappings()) {
    const gguf::TensorInfo *info = model.find_tensor(mapping.gguf);
    if (info == nullptr) continue;
    Json item = Json::object();
    item.set("canonical", Json(mapping.canonical));
    item.set("gguf", Json(mapping.gguf));
    item.set("gguf_type", Json(info->type_name));
    item.set("transform", Json(transform_name(mapping.transform)));
    item.set("auxiliary_high_precision", Json(mapping.auxiliary));
    Json gshape = Json::array();
    for (std::uint64_t d : info->dimensions) gshape.push(Json(static_cast<long long>(d)));
    item.set("gguf_shape", std::move(gshape));
    Json cshape = Json::array();
    for (std::int64_t d : mapping.canonical_shape) cshape.push(Json(static_cast<long long>(d)));
    item.set("canonical_shape", std::move(cshape));
    tensors.push(std::move(item));
  }
  details.set("tensors", std::move(tensors));
  return details;
}

bool validate_wemm_gguf_file(const std::string &path, std::string *error) {
  gguf::MappedModel model;
  std::string read_error;
  if (!gguf::read_model(path, &model, &read_error)) {
    return fail(error, "WeMM GGUF text pack rejected: " + read_error);
  }
  WemmConfig config;
  if (!wemm_gguf_parse_config(model.metadata(), &config, error)) return false;
  WemmTokenizer tokenizer;
  if (!WemmTokenizer::from_gguf_metadata(model.metadata(), &tokenizer, error)) return false;
  if (tokenizer.embedding_token_id() != config.embedding_token_id) {
    return fail(error, "WeMM GGUF <embedding> token id " + std::to_string(tokenizer.embedding_token_id()) +
                           " does not match wemm.embedding_token_id " + std::to_string(config.embedding_token_id));
  }
  if (tokenizer.vocab_size() != config.vocab_size) {
    return fail(error, "WeMM GGUF tokenizer.ggml.tokens count " + std::to_string(tokenizer.vocab_size()) +
                           " does not match qwen35.vocab_size " + std::to_string(config.vocab_size));
  }
  if (!wemm_gguf_validate_inventory(model, error)) return false;
  if (error != nullptr) error->clear();
  return true;
}

}  // namespace ghostane
