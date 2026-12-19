#include "wemm_gguf_audio.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <utility>

#include "wemm_audio.h"
#include "wemm_gguf_source.h"
#include "wemm_weights.h"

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

bool high_precision_type(std::uint32_t ggml_type) {
  return ggml_type == 0 || ggml_type == 1 || ggml_type == 30;
}

bool quantized_type(const gguf::TensorInfo &info) {
  return info.ggml_type == 8 || gguf::is_k_quant_type(info.ggml_type);
}

bool element_count(const std::vector<std::uint64_t> &dims, std::uint64_t *out) {
  std::uint64_t elements = 1;
  for (const std::uint64_t dim : dims) {
    if (dim != 0 && elements > std::numeric_limits<std::uint64_t>::max() / dim) return false;
    elements *= dim;
  }
  *out = elements;
  return true;
}

const std::vector<WemmGgufAudioTensorMapping> &build_mappings() {
  static const std::vector<WemmGgufAudioTensorMapping> mappings = [] {
    constexpr std::int64_t H = kWemmAudioWhisperHidden;         // 768
    constexpr std::int64_t HH = kWemmAudioQFormerHidden;        // 768
    constexpr std::int64_t I = kWemmAudioWhisperIntermediate;   // 3072
    constexpr std::int64_t QI = kWemmAudioQFormerIntermediate;  // 3072
    constexpr std::int64_t O = kWemmAudioOutputHidden;          // 1024
    constexpr std::int64_t T = kWemmAudioMaxSourcePositions;    // 1500
    constexpr std::int64_t MEL = kWemmAudioMelBins;             // 80
    std::vector<WemmGgufAudioTensorMapping> out;
    auto add = [&](const std::string &tail, std::vector<std::int64_t> canonical_shape,
                   const std::vector<std::uint64_t> *explicit_gguf_shape = nullptr) {
      WemmGgufAudioTensorMapping m;
      m.canonical = "model.audio." + tail;
      std::string gguf_tail = tail;
      static const std::string kQFormerPrefix = "qformer.bert.";
      if (gguf_tail.rfind(kQFormerPrefix, 0) == 0) {
        gguf_tail = "qf." + gguf_tail.substr(kQFormerPrefix.size());
      }
      m.gguf = "a." + gguf_tail;
      static const std::string kWeightSuffix = ".weight";
      const bool is_weight = tail.size() >= kWeightSuffix.size() &&
                             tail.compare(tail.size() - kWeightSuffix.size(), kWeightSuffix.size(), kWeightSuffix) == 0;
      std::string lower = tail;
      for (char &c : lower) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
      }
      const bool is_norm_weight = is_weight && lower.find("norm") != std::string::npos;
      // Biases, conv biases, RMSNorm/LayerNorm weights and q_tokens stay high
      // precision (the official audio.gguf stores them as F32 or F16).
      m.auxiliary = !is_weight || is_norm_weight;
      m.canonical_shape = std::move(canonical_shape);
      m.gguf_shape = explicit_gguf_shape != nullptr ? *explicit_gguf_shape : reversed_shape(m.canonical_shape);
      out.push_back(std::move(m));
    };
    const std::vector<std::uint64_t> conv_bias_shape = {1, static_cast<std::uint64_t>(H)};
    add("conv1.weight", {H, MEL, 3});
    add("conv1.bias", {H}, &conv_bias_shape);
    add("conv2.weight", {H, H, 3});
    add("conv2.bias", {H}, &conv_bias_shape);
    add("embed_positions.weight", {T, H});
    for (int layer = 0; layer < kWemmAudioWhisperLayers; ++layer) {
      const std::string b = "layers." + std::to_string(layer) + ".";
      add(b + "self_attn.q_proj.weight", {H, H});
      add(b + "self_attn.q_proj.bias", {H});
      add(b + "self_attn.k_proj.weight", {H, H});
      add(b + "self_attn.v_proj.weight", {H, H});
      add(b + "self_attn.v_proj.bias", {H});
      add(b + "self_attn.out_proj.weight", {H, H});
      add(b + "self_attn.out_proj.bias", {H});
      add(b + "self_attn_layer_norm.weight", {H});
      add(b + "self_attn_layer_norm.bias", {H});
      add(b + "fc1.weight", {I, H});
      add(b + "fc1.bias", {I});
      add(b + "fc2.weight", {H, I});
      add(b + "fc2.bias", {H});
      add(b + "final_layer_norm.weight", {H});
      add(b + "final_layer_norm.bias", {H});
    }
    add("layer_norm.weight", {H});
    add("layer_norm.bias", {H});
    add("q_tokens", {1, 1, H});
    const std::string qb = "qformer.bert.";
    add(qb + "embeddings.LayerNorm.weight", {HH});
    add(qb + "embeddings.LayerNorm.bias", {HH});
    for (int layer = 0; layer < kWemmAudioQFormerLayers; ++layer) {
      const std::string b = qb + "encoder.layer." + std::to_string(layer) + ".";
      add(b + "attention.self.query.weight", {HH, HH});
      add(b + "attention.self.query.bias", {HH});
      add(b + "attention.self.key.weight", {HH, HH});
      add(b + "attention.self.key.bias", {HH});
      add(b + "attention.self.value.weight", {HH, HH});
      add(b + "attention.self.value.bias", {HH});
      add(b + "attention.output.dense.weight", {HH, HH});
      add(b + "attention.output.dense.bias", {HH});
      add(b + "attention.output.LayerNorm.weight", {HH});
      add(b + "attention.output.LayerNorm.bias", {HH});
      add(b + "crossattention.self.query.weight", {HH, HH});
      add(b + "crossattention.self.query.bias", {HH});
      add(b + "crossattention.self.key.weight", {HH, HH});
      add(b + "crossattention.self.key.bias", {HH});
      add(b + "crossattention.self.value.weight", {HH, HH});
      add(b + "crossattention.self.value.bias", {HH});
      add(b + "crossattention.output.dense.weight", {HH, HH});
      add(b + "crossattention.output.dense.bias", {HH});
      add(b + "crossattention.output.LayerNorm.weight", {HH});
      add(b + "crossattention.output.LayerNorm.bias", {HH});
      add(b + "intermediate_query.dense.weight", {QI, HH});
      add(b + "intermediate_query.dense.bias", {QI});
      add(b + "output_query.dense.weight", {HH, QI});
      add(b + "output_query.dense.bias", {HH});
      add(b + "output_query.LayerNorm.weight", {HH});
      add(b + "output_query.LayerNorm.bias", {HH});
    }
    add("audio_proj.weight", {O, HH});
    add("audio_proj.bias", {O});
    return out;
  }();
  return mappings;
}

bool validate_tensor(const WemmGgufAudioTensorMapping &mapping, const gguf::TensorInfo &info,
                     std::string *error) {
  if (mapping.auxiliary && !high_precision_type(info.ggml_type)) {
    return fail(error, "tensor '" + info.name + "' (canonical '" + mapping.canonical +
                           "') is a norm/bias/auxiliary tensor and must remain high precision F32/F16/BF16; found " +
                           info.type_name);
  }
  if (!mapping.auxiliary && !high_precision_type(info.ggml_type) && !quantized_type(info)) {
    return fail(error, "tensor '" + info.name + "' (canonical '" + mapping.canonical +
                           "') has unsupported type " + info.type_name +
                           " (expected F32, F16, BF16, Q8_0 or K-quant Q2_K..Q6_K)");
  }
  if (info.dimensions != mapping.gguf_shape) {
    return fail(error, "tensor '" + info.name + "' (canonical '" + mapping.canonical + "') has shape " +
                           shape_text_u64(info.dimensions) + ", expected " + shape_text_u64(mapping.gguf_shape) +
                           " (" + shape_text_i64(mapping.canonical_shape) + " canonical)");
  }
  std::uint64_t canonical_elements = 0, gguf_elements = 0;
  if (!element_count(mapping.gguf_shape, &canonical_elements) ||
      !element_count(info.dimensions, &gguf_elements) || canonical_elements != gguf_elements) {
    return fail(error, "tensor '" + info.name + "' (canonical '" + mapping.canonical +
                           "') element count does not match its canonical shape");
  }
  if (error != nullptr) error->clear();
  return true;
}

bool is_hex_sha256(const std::string &text) {
  if (text.size() != 64) return false;
  for (const char c : text) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  }
  return true;
}

}  // namespace

const std::vector<WemmGgufAudioTensorMapping> &wemm_gguf_audio_tensor_mappings() { return build_mappings(); }

const WemmGgufAudioTensorMapping *wemm_gguf_audio_find_by_canonical(const std::string &canonical) {
  for (const WemmGgufAudioTensorMapping &m : wemm_gguf_audio_tensor_mappings()) {
    if (m.canonical == canonical) return &m;
  }
  return nullptr;
}

const WemmGgufAudioTensorMapping *wemm_gguf_audio_find_by_gguf(const std::string &gguf_name) {
  for (const WemmGgufAudioTensorMapping &m : wemm_gguf_audio_tensor_mappings()) {
    if (m.gguf == gguf_name) return &m;
  }
  return nullptr;
}

bool wemm_gguf_audio_metadata_is_candidate(const gguf::Metadata &metadata) {
  std::string architecture;
  if (!meta_string(metadata, "general.architecture", &architecture)) return false;
  return architecture == "wemm_audio";
}

bool wemm_gguf_audio_parse_config(const gguf::Metadata &metadata, std::string *error) {
  std::string architecture;
  if (!meta_string(metadata, "general.architecture", &architecture)) {
    return fail(error, "GGUF metadata 'general.architecture' is missing or not a string (expected 'wemm_audio' "
                       "for an audio projection resource)");
  }
  if (architecture != "wemm_audio") {
    return fail(error, "unsupported WeMM audio GGUF architecture: general.architecture='" + architecture +
                           "' (expected 'wemm_audio' for an audio projection resource; vision mmproj/other GGUF "
                           "packs are rejected by the audio importer)");
  }
  std::string protocol;
  if (!meta_string(metadata, "wemm.audio.protocol", &protocol)) {
    return fail(error, "GGUF metadata 'wemm.audio.protocol' is missing or not a string (expected "
                       "'wemm_embedding_whisper30_qformer_v1')");
  }
  if (protocol != "wemm_embedding_whisper30_qformer_v1") {
    return fail(error, "unsupported WeMM audio GGUF protocol: wemm.audio.protocol='" + protocol +
                           "' (expected 'wemm_embedding_whisper30_qformer_v1')");
  }
  std::string config_text;
  if (!meta_string(metadata, "wemm.audio.config", &config_text)) {
    return fail(error, "GGUF metadata 'wemm.audio.config' is missing or not a JSON string");
  }
  Json config;
  try {
    config = Json::parse(config_text);
  } catch (const std::exception &e) {
    return fail(error, std::string("GGUF metadata 'wemm.audio.config' is not valid JSON: ") + e.what());
  }
  std::string config_error;
  if (!validate_wemm_audio_config_json(config, &config_error)) {
    return fail(error, "WeMM audio GGUF config: " + config_error);
  }
  const gguf::MetaValue *source_config_sha = meta(metadata, "wemm.audio.source_config_sha256");
  if (source_config_sha != nullptr) {
    if (source_config_sha->kind != gguf::MetaValue::Kind::String) {
      return fail(error, "GGUF metadata 'wemm.audio.source_config_sha256' is not a string");
    }
    if (!is_hex_sha256(source_config_sha->string)) {
      return fail(error, "GGUF metadata 'wemm.audio.source_config_sha256' must be 64 lowercase hex characters");
    }
  }
  if (error != nullptr) error->clear();
  return true;
}

bool wemm_gguf_audio_validate_model(const gguf::MappedModel &model, std::string *error) {
  if (!wemm_gguf_audio_parse_config(model.metadata(), error)) return false;
  for (const gguf::TensorInfo &tensor : model.tensors()) {
    if (wemm_gguf_audio_find_by_gguf(tensor.name) == nullptr) {
      return fail(error, "WeMM audio GGUF resource contains unexpected tensor '" + tensor.name + "' (type " +
                             tensor.type_name + "); expected the exact " +
                             std::to_string(wemm_gguf_audio_tensor_mappings().size()) +
                             "-tensor wemm_audio inventory (vision/non-audio/extras are rejected)");
    }
  }
  for (const WemmGgufAudioTensorMapping &mapping : wemm_gguf_audio_tensor_mappings()) {
    const gguf::TensorInfo *info = model.find_tensor(mapping.gguf);
    if (info == nullptr) {
      return fail(error, "WeMM audio GGUF resource is missing tensor '" + mapping.gguf + "' (canonical '" +
                             mapping.canonical + "')");
    }
    if (!validate_tensor(mapping, *info, error)) return false;
  }
  if (model.tensors().size() != wemm_gguf_audio_tensor_mappings().size()) {
    return fail(error, "WeMM audio GGUF tensor count " + std::to_string(model.tensors().size()) +
                           " does not match the " + std::to_string(wemm_gguf_audio_tensor_mappings().size()) +
                           "-tensor wemm_audio inventory");
  }
  if (error != nullptr) error->clear();
  return true;
}

bool validate_wemm_gguf_audio_file(const std::string &path, std::string *error) {
  gguf::MappedModel model;
  std::string read_error;
  if (!gguf::read_model(path, &model, &read_error)) {
    return fail(error, "WeMM audio GGUF resource rejected: " + read_error);
  }
  std::string validation_error;
  if (!wemm_gguf_audio_validate_model(model, &validation_error)) {
    return fail(error, "WeMM audio GGUF resource '" + path + "' rejected: " + validation_error);
  }
  if (error != nullptr) error->clear();
  return true;
}

std::string wemm_gguf_audio_source_dtype(const gguf::MappedModel &model) {
  std::map<std::uint32_t, std::string> quant_types;
  std::set<std::string> high_precision;
  for (const gguf::TensorInfo &tensor : model.tensors()) {
    if (quantized_type(tensor)) {
      quant_types.emplace(tensor.ggml_type, lower_type_name(tensor.type_name));
    } else if (high_precision_type(tensor.ggml_type)) {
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

bool wemm_gguf_audio_decode_tensor(const gguf::MappedModel &model, const WemmGgufAudioTensorMapping &mapping,
                                   std::vector<float> *out, std::string *error) {
  const gguf::TensorInfo *info = model.find_tensor(mapping.gguf);
  if (info == nullptr) {
    return fail(error, "WeMM audio GGUF resource is missing tensor '" + mapping.gguf + "' (canonical '" +
                           mapping.canonical + "')");
  }
  if (!validate_tensor(mapping, *info, error)) return false;
  std::vector<float> values;
  std::string decode_error;
  if (!wemm_gguf_decode_raw_tensor(*info, model.tensor_bytes(*info), &values, &decode_error)) {
    return fail(error, "WeMM audio GGUF tensor '" + info->name + "' (canonical '" + mapping.canonical +
                           "') decode failed: " + decode_error);
  }
  std::uint64_t canonical_elements = 0;
  if (!element_count(mapping.gguf_shape, &canonical_elements) || values.size() != canonical_elements) {
    return fail(error, "WeMM audio GGUF tensor '" + info->name + "' decoded element count mismatch");
  }
  for (const float value : values) {
    if (!std::isfinite(value)) {
      return fail(error, "WeMM audio GGUF tensor '" + info->name + "' (canonical '" + mapping.canonical +
                             "') contains a non-finite decoded value");
    }
  }
  if (out != nullptr) *out = std::move(values);
  if (error != nullptr) error->clear();
  return true;
}

Json wemm_gguf_audio_manifest_details(const gguf::MappedModel &model) {
  Json details = Json::object();
  details.set("format", Json("gguf"));
  details.set("reader", Json("gguf::MappedModel O_RDONLY/PROT_READ/MAP_PRIVATE"));
  std::string architecture, protocol, config_text, source_config_sha;
  meta_string(model.metadata(), "general.architecture", &architecture);
  meta_string(model.metadata(), "wemm.audio.protocol", &protocol);
  meta_string(model.metadata(), "wemm.audio.config", &config_text);
  meta_string(model.metadata(), "wemm.audio.source_config_sha256", &source_config_sha);
  details.set("general_architecture", Json(architecture));
  details.set("protocol", Json(protocol));
  details.set("source_dtype", Json(wemm_gguf_audio_source_dtype(model)));
  details.set("tensor_count", Json(static_cast<long long>(model.tensors().size())));
  details.set("audio_tensor_count", Json(static_cast<long long>(wemm_gguf_audio_tensor_mappings().size())));
  if (!config_text.empty()) details.set("config_sha256", Json(sha256_bytes(config_text)));
  if (!source_config_sha.empty()) details.set("source_config_sha256", Json(source_config_sha));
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
  for (const WemmGgufAudioTensorMapping &mapping : wemm_gguf_audio_tensor_mappings()) {
    const gguf::TensorInfo *info = model.find_tensor(mapping.gguf);
    if (info == nullptr) continue;
    Json item = Json::object();
    item.set("canonical", Json(mapping.canonical));
    item.set("gguf", Json(mapping.gguf));
    item.set("gguf_type", Json(info->type_name));
    item.set("transform", Json("none"));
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

}  // namespace ghostane
