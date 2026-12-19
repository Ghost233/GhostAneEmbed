#include "wemm_vision_gguf.h"

#include <cmath>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "wemm_gguf_source.h"
#include "wemm_vision.h"

namespace ghostane {
namespace {

bool fail(std::string *error, const std::string &message) {
  if (error != nullptr) *error = message;
  return false;
}

const gguf::MetaValue *meta(const gguf::Metadata &metadata, const char *key) {
  const auto it = metadata.values.find(key);
  return it == metadata.values.end() ? nullptr : &it->second;
}

bool meta_string(const gguf::Metadata &metadata, const char *key, std::string *out) {
  const gguf::MetaValue *value = meta(metadata, key);
  if (value == nullptr || value->kind != gguf::MetaValue::Kind::String) return false;
  if (out != nullptr) *out = value->string;
  return true;
}

bool meta_integer(const gguf::Metadata &metadata, const char *key, std::int64_t *out) {
  const gguf::MetaValue *value = meta(metadata, key);
  if (value == nullptr || value->kind != gguf::MetaValue::Kind::Integer) return false;
  if (out != nullptr) *out = value->integer;
  return true;
}

bool meta_float(const gguf::Metadata &metadata, const char *key, double *out) {
  const gguf::MetaValue *value = meta(metadata, key);
  if (value == nullptr || value->kind != gguf::MetaValue::Kind::Float || !std::isfinite(value->floating)) return false;
  if (out != nullptr) *out = value->floating;
  return true;
}

bool meta_bool(const gguf::Metadata &metadata, const char *key, bool *out) {
  const gguf::MetaValue *value = meta(metadata, key);
  if (value == nullptr) return false;
  if (value->kind == gguf::MetaValue::Kind::Bool) {
    if (out != nullptr) *out = value->boolean;
    return true;
  }
  if (value->kind == gguf::MetaValue::Kind::Integer && (value->integer == 0 || value->integer == 1)) {
    if (out != nullptr) *out = value->integer != 0;
    return true;
  }
  return false;
}

bool require_string(const gguf::Metadata &metadata, const char *key, const std::string &expected,
                    std::string *error) {
  const gguf::MetaValue *value = meta(metadata, key);
  if (value == nullptr) {
    return fail(error, "WeMM GGUF vision mmproj metadata '" + std::string(key) + "' is missing (expected '" +
                           expected + "')");
  }
  if (value->kind != gguf::MetaValue::Kind::String) {
    return fail(error, "WeMM GGUF vision mmproj metadata '" + std::string(key) +
                           "' is not a string (expected '" + expected + "')");
  }
  if (value->string != expected) {
    return fail(error, "unsupported WeMM GGUF vision mmproj: " + std::string(key) + "='" + value->string +
                           "' (expected '" + expected + "')");
  }
  return true;
}

bool require_integer(const gguf::Metadata &metadata, const char *key, std::int64_t expected,
                     std::string *error) {
  const gguf::MetaValue *value = meta(metadata, key);
  if (value == nullptr) {
    return fail(error, "WeMM GGUF vision mmproj metadata '" + std::string(key) + "' is missing (expected " +
                           std::to_string(expected) + ")");
  }
  if (value->kind != gguf::MetaValue::Kind::Integer) {
    return fail(error, "WeMM GGUF vision mmproj metadata '" + std::string(key) +
                           "' is not an integer (expected " + std::to_string(expected) + ")");
  }
  if (value->integer != expected) {
    return fail(error, "unsupported WeMM GGUF vision mmproj: " + std::string(key) + "=" +
                           std::to_string(value->integer) + " (expected " + std::to_string(expected) + ")");
  }
  return true;
}

bool require_float_close(const gguf::Metadata &metadata, const char *key, double expected, double tolerance,
                         std::string *error) {
  const gguf::MetaValue *value = meta(metadata, key);
  if (value == nullptr || value->kind != gguf::MetaValue::Kind::Float || !std::isfinite(value->floating)) {
    return fail(error, "WeMM GGUF vision mmproj metadata '" + std::string(key) +
                           "' is missing or not a finite float (expected " + std::to_string(expected) + ")");
  }
  if (std::fabs(value->floating - expected) > tolerance) {
    return fail(error, "unsupported WeMM GGUF vision mmproj: " + std::string(key) + "=" +
                           std::to_string(value->floating) + " (expected " + std::to_string(expected) + ")");
  }
  return true;
}

bool require_bool(const gguf::Metadata &metadata, const char *key, bool expected, std::string *error) {
  bool actual = false;
  if (!meta_bool(metadata, key, &actual)) {
    return fail(error, "WeMM GGUF vision mmproj metadata '" + std::string(key) +
                           "' is missing or not a boolean (expected " + std::string(expected ? "true" : "false") +
                           ")");
  }
  if (actual != expected) {
    return fail(error, "unsupported WeMM GGUF vision mmproj: " + std::string(key) + "=" +
                           std::string(actual ? "true" : "false") + " (expected " +
                           std::string(expected ? "true" : "false") + ")");
  }
  return true;
}

bool require_float_triplet(const gguf::Metadata &metadata, const char *key, double expected,
                           std::string *error) {
  const gguf::MetaValue *value = meta(metadata, key);
  if (value == nullptr || value->kind != gguf::MetaValue::Kind::Floats || value->floats.size() != 3) {
    return fail(error, "WeMM GGUF vision mmproj metadata '" + std::string(key) +
                           "' is missing or not a 3-element float array (expected [" +
                           std::to_string(expected) + "," + std::to_string(expected) + "," +
                           std::to_string(expected) + "])");
  }
  for (std::size_t i = 0; i < 3; ++i) {
    if (!std::isfinite(value->floats[i]) || std::fabs(value->floats[i] - expected) > 1e-6) {
      return fail(error, "unsupported WeMM GGUF vision mmproj: " + std::string(key) + "[" +
                             std::to_string(i) + "]=" + std::to_string(value->floats[i]) +
                             " (expected " + std::to_string(expected) + ")");
    }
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

const char *kind_name(WemmGgufVisionTensorMapping::Kind kind) {
  switch (kind) {
    case WemmGgufVisionTensorMapping::Kind::kMatrix: return "matrix";
    case WemmGgufVisionTensorMapping::Kind::kAuxiliary: return "auxiliary";
    case WemmGgufVisionTensorMapping::Kind::kPosition: return "position_embedding";
    case WemmGgufVisionTensorMapping::Kind::kPatchConv: return "patch_conv3d";
  }
  return "auxiliary";
}

const std::vector<WemmGgufVisionTensorMapping> &build_mappings() {
  static const std::vector<WemmGgufVisionTensorMapping> mappings = [] {
    std::vector<WemmGgufVisionTensorMapping> out;
    using M = WemmGgufVisionTensorMapping;
    auto add = [&](const std::string &canonical, const std::string &gguf_name,
                   std::vector<std::int64_t> canonical_shape, M::Kind kind, const std::string &secondary = {}) {
      M m;
      m.canonical = canonical;
      m.gguf = gguf_name;
      m.gguf_secondary = secondary;
      m.canonical_shape = std::move(canonical_shape);
      if (kind == M::Kind::kPatchConv) {
        // Conv3d kernel GGUF ne = [kw=16, kh=16, c=3, out=768]; two temporal slices.
        m.gguf_shape = {16, 16, 3, 768};
      } else {
        m.gguf_shape = reversed_shape(m.canonical_shape);
      }
      m.kind = kind;
      m.quantizable = kind == M::Kind::kMatrix;
      out.push_back(std::move(m));
    };
    constexpr std::int64_t H = kWemmVisionHidden;
    constexpr std::int64_t I = kWemmVisionIntermediate;
    constexpr std::int64_t O = kWemmVisionOutHidden;
    const std::string p = "model.visual.";
    for (int layer = 0; layer < kWemmVisionDepth; ++layer) {
      const std::string c = p + "blocks." + std::to_string(layer) + ".";
      const std::string g = "v.blk." + std::to_string(layer) + ".";
      add(c + "norm1.weight", g + "ln1.weight", {H}, M::Kind::kAuxiliary);
      add(c + "norm1.bias", g + "ln1.bias", {H}, M::Kind::kAuxiliary);
      add(c + "attn.qkv.weight", g + "attn_qkv.weight", {3 * H, H}, M::Kind::kMatrix);
      add(c + "attn.qkv.bias", g + "attn_qkv.bias", {3 * H}, M::Kind::kAuxiliary);
      add(c + "attn.proj.weight", g + "attn_out.weight", {H, H}, M::Kind::kMatrix);
      add(c + "attn.proj.bias", g + "attn_out.bias", {H}, M::Kind::kAuxiliary);
      add(c + "norm2.weight", g + "ln2.weight", {H}, M::Kind::kAuxiliary);
      add(c + "norm2.bias", g + "ln2.bias", {H}, M::Kind::kAuxiliary);
      add(c + "mlp.linear_fc1.weight", g + "ffn_up.weight", {I, H}, M::Kind::kMatrix);
      add(c + "mlp.linear_fc1.bias", g + "ffn_up.bias", {I}, M::Kind::kAuxiliary);
      add(c + "mlp.linear_fc2.weight", g + "ffn_down.weight", {H, I}, M::Kind::kMatrix);
      add(c + "mlp.linear_fc2.bias", g + "ffn_down.bias", {H}, M::Kind::kAuxiliary);
    }
    add(p + "patch_embed.proj.weight", "v.patch_embd.weight",
        {H, kWemmImageChannels, kWemmImageTemporalPatchSize, kWemmImagePatchSize, kWemmImagePatchSize},
        M::Kind::kPatchConv, "v.patch_embd.weight.1");
    add(p + "patch_embed.proj.bias", "v.patch_embd.bias", {H}, M::Kind::kAuxiliary);
    add(p + "pos_embed.weight", "v.position_embd.weight", {kWemmVisionPosRows, H}, M::Kind::kPosition);
    add(p + "merger.norm.weight", "v.post_ln.weight", {H}, M::Kind::kAuxiliary);
    add(p + "merger.norm.bias", "v.post_ln.bias", {H}, M::Kind::kAuxiliary);
    add(p + "merger.linear_fc1.weight", "mm.0.weight", {4 * H, 4 * H}, M::Kind::kMatrix);
    add(p + "merger.linear_fc1.bias", "mm.0.bias", {4 * H}, M::Kind::kAuxiliary);
    add(p + "merger.linear_fc2.weight", "mm.2.weight", {O, 4 * H}, M::Kind::kMatrix);
    add(p + "merger.linear_fc2.bias", "mm.2.bias", {O}, M::Kind::kAuxiliary);
    return out;
  }();
  return mappings;
}

std::size_t expected_gguf_tensor_count() {
  std::size_t count = 0;
  for (const auto &m : wemm_vision_gguf_tensor_mappings()) {
    count += 1 + (m.gguf_secondary.empty() ? 0 : 1);
  }
  return count;
}

bool validate_inventory(const gguf::MappedModel &model, std::string *error) {
  for (const gguf::TensorInfo &tensor : model.tensors()) {
    if (wemm_vision_gguf_find_by_gguf(tensor.name) == nullptr) {
      return fail(error, "WeMM GGUF vision mmproj contains unsupported or extra tensor '" + tensor.name +
                             "' (type " + tensor.type_name +
                             "); T44a imports the exact llama.cpp clip vision projection inventory only "
                             "(missing/mismatched audio, text or unknown tensors are rejected)");
    }
  }
  for (const auto &mapping : wemm_vision_gguf_tensor_mappings()) {
    const gguf::TensorInfo *info = model.find_tensor(mapping.gguf);
    if (info == nullptr) {
      return fail(error, "WeMM GGUF vision mmproj is missing tensor '" + mapping.gguf + "' (canonical '" +
                             mapping.canonical + "')");
    }
    if (!wemm_vision_gguf_validate_tensor(mapping, *info, error)) return false;
    if (!mapping.gguf_secondary.empty()) {
      const gguf::TensorInfo *second = model.find_tensor(mapping.gguf_secondary);
      if (second == nullptr) {
        return fail(error, "WeMM GGUF vision mmproj is missing temporal patch tensor '" + mapping.gguf_secondary +
                               "' (canonical '" + mapping.canonical + "')");
      }
      if (!wemm_vision_gguf_validate_tensor(mapping, *second, error)) return false;
    }
  }
  const std::size_t expected = expected_gguf_tensor_count();
  if (model.tensors().size() != expected) {
    return fail(error, "WeMM GGUF vision mmproj tensor count " + std::to_string(model.tensors().size()) +
                           " does not match the expected " + std::to_string(expected) +
                           "-tensor WeMM-0.9B clip vision projection inventory");
  }
  if (error != nullptr) error->clear();
  return true;
}

}  // namespace

const std::vector<WemmGgufVisionTensorMapping> &wemm_vision_gguf_tensor_mappings() { return build_mappings(); }

const WemmGgufVisionTensorMapping *wemm_vision_gguf_find_by_canonical(const std::string &canonical) {
  for (const auto &m : wemm_vision_gguf_tensor_mappings()) {
    if (m.canonical == canonical) return &m;
  }
  return nullptr;
}

const WemmGgufVisionTensorMapping *wemm_vision_gguf_find_by_gguf(const std::string &gguf_name) {
  for (const auto &m : wemm_vision_gguf_tensor_mappings()) {
    if (m.gguf == gguf_name || (!m.gguf_secondary.empty() && m.gguf_secondary == gguf_name)) return &m;
  }
  return nullptr;
}

bool wemm_vision_gguf_metadata_is_candidate(const gguf::Metadata &metadata) {
  std::string architecture, type;
  return meta_string(metadata, "general.architecture", &architecture) && architecture == "clip" &&
         meta_string(metadata, "general.type", &type) && type == "mmproj";
}

bool wemm_vision_gguf_validate_metadata(const gguf::Metadata &metadata, std::string *error) {
  if (!require_string(metadata, "general.architecture", "clip", error)) return false;
  if (!require_string(metadata, "general.type", "mmproj", error)) return false;
  if (!require_bool(metadata, "clip.has_vision_encoder", true, error)) return false;
  if (!require_string(metadata, "clip.projector_type", "qwen3vl_merger", error)) return false;
  const gguf::MetaValue *temporal = meta(metadata, "clip.vision.temporal_patch_size");
  if (temporal != nullptr) {
    if (temporal->kind != gguf::MetaValue::Kind::Integer || temporal->integer != kWemmImageTemporalPatchSize) {
      return fail(error, "unsupported WeMM GGUF vision mmproj: clip.vision.temporal_patch_size must be 2 "
                             "(vision temporal patch size)");
    }
  }
  if (!require_integer(metadata, "clip.vision.projection_dim", kWemmVisionOutHidden, error) ||
      !require_integer(metadata, "clip.vision.image_size", 768, error) ||
      !require_integer(metadata, "clip.vision.patch_size", kWemmImagePatchSize, error) ||
      !require_integer(metadata, "clip.vision.embedding_length", kWemmVisionHidden, error) ||
      !require_integer(metadata, "clip.vision.feed_forward_length", kWemmVisionIntermediate, error) ||
      !require_integer(metadata, "clip.vision.block_count", kWemmVisionDepth, error) ||
      !require_integer(metadata, "clip.vision.attention.head_count", kWemmVisionHeads, error) ||
      !require_integer(metadata, "clip.vision.spatial_merge_size", kWemmImageSpatialMergeSize, error)) {
    return false;
  }
  if (!require_float_close(metadata, "clip.vision.attention.layer_norm_epsilon", 1e-6, 1e-9, error)) return false;
  if (!require_bool(metadata, "clip.use_gelu", true, error)) return false;
  const gguf::MetaValue *deepstack = meta(metadata, "clip.vision.is_deepstack_layers");
  if (deepstack == nullptr || deepstack->kind != gguf::MetaValue::Kind::Integers ||
      deepstack->integers.size() != static_cast<std::size_t>(kWemmVisionDepth)) {
    return fail(error, "WeMM GGUF vision mmproj metadata 'clip.vision.is_deepstack_layers' is missing or not a "
                           "12-element boolean array (deepstack vision layers are not supported)");
  }
  for (std::size_t i = 0; i < deepstack->integers.size(); ++i) {
    if (deepstack->integers[i] != 0) {
      return fail(error, "unsupported WeMM GGUF vision mmproj: deepstack vision layer " + std::to_string(i) +
                             " is enabled (deepstack is not supported in this build; expected all false)");
    }
  }
  if (!require_float_triplet(metadata, "clip.vision.image_mean", 0.5, error) ||
      !require_float_triplet(metadata, "clip.vision.image_std", 0.5, error)) {
    return false;
  }
  if (error != nullptr) error->clear();
  return true;
}

bool wemm_vision_gguf_validate_tensor(const WemmGgufVisionTensorMapping &mapping,
                                      const gguf::TensorInfo &info, std::string *error) {
  const bool high_precision = info.ggml_type == 0 || info.ggml_type == 1 || info.ggml_type == 30;
  if (!mapping.quantizable) {
    if (!high_precision) {
      return fail(error, "tensor '" + info.name + "' (canonical '" + mapping.canonical +
                             "') is a high-precision norm/bias/position/patch tensor and must remain "
                             "F32/F16/BF16; found " + info.type_name);
    }
  } else if (!high_precision && info.ggml_type != 8 && !gguf::is_k_quant_type(info.ggml_type)) {
    return fail(error, "tensor '" + info.name + "' (canonical '" + mapping.canonical +
                           "') has unsupported GGML type " + info.type_name +
                           " (expected F32, F16, BF16, Q8_0 or K-quant Q2_K..Q6_K)");
  }
  if (info.dimensions != mapping.gguf_shape) {
    return fail(error, "tensor '" + info.name + "' (canonical '" + mapping.canonical + "') has shape " +
                           shape_text_u64(info.dimensions) + ", expected " + shape_text_u64(mapping.gguf_shape) +
                           " (" + shape_text_i64(mapping.canonical_shape) + " canonical)");
  }
  if (error != nullptr) error->clear();
  return true;
}

bool validate_wemm_vision_gguf_file(const std::string &path, std::string *error) {
  gguf::MappedModel model;
  std::string read_error;
  if (!gguf::read_model(path, &model, &read_error)) {
    return fail(error, "WeMM GGUF vision mmproj rejected: " + read_error);
  }
  if (!wemm_vision_gguf_validate_metadata(model.metadata(), error)) return false;
  return validate_inventory(model, error);
}

std::string wemm_vision_gguf_source_dtype(const gguf::MappedModel &model) {
  std::map<std::uint32_t, std::string> quant_types;
  std::set<std::string> high_precision;
  for (const gguf::TensorInfo &tensor : model.tensors()) {
    if (quantized_type(tensor)) {
      quant_types.emplace(tensor.ggml_type, lower_type_name(tensor.type_name));
    } else if (tensor.ggml_type == 0 || tensor.ggml_type == 1 || tensor.ggml_type == 30) {
      high_precision.insert(tensor.type_name);
    }
  }
  std::string out;
  auto append = [&](const std::string &part) {
    if (!out.empty()) out += "+";
    out += part;
  };
  for (const auto &entry : quant_types) append(entry.second);
  if (high_precision.count("F16") != 0) append("f16");
  if (high_precision.count("BF16") != 0) append("bf16");
  if (high_precision.count("F32") != 0) append("f32");
  if (out.empty()) out = "unknown";
  return out + "-mmproj";
}

bool wemm_vision_gguf_decode_tensor(const gguf::MappedModel &model,
                                    const WemmGgufVisionTensorMapping &mapping,
                                    std::vector<float> *out, std::string *error) {
  auto decode_raw_tensor = [&](const std::string &gguf_name, std::vector<float> *values) -> bool {
    const gguf::TensorInfo *info = model.find_tensor(gguf_name);
    if (info == nullptr) {
      return fail(error, "WeMM GGUF vision mmproj is missing tensor '" + gguf_name + "' (canonical '" +
                             mapping.canonical + "')");
    }
    if (!wemm_vision_gguf_validate_tensor(mapping, *info, error)) return false;
    WemmGgufTensorMapping shared;
    shared.canonical = mapping.canonical;
    shared.gguf = gguf_name;
    shared.canonical_shape = mapping.canonical_shape;
    shared.gguf_shape = mapping.gguf_shape;
    shared.transform = WemmGgufTensorMapping::Transform::kNone;
    shared.auxiliary = !mapping.quantizable;
    return wemm_gguf_decode_tensor(model, shared, values, error);
  };
  if (mapping.kind == WemmGgufVisionTensorMapping::Kind::kPatchConv) {
    std::vector<float> first, second;
    if (!decode_raw_tensor(mapping.gguf, &first)) return false;
    if (!decode_raw_tensor(mapping.gguf_secondary, &second)) return false;
    constexpr std::size_t kSliceElements = static_cast<std::size_t>(kWemmVisionHidden) *
                                           static_cast<std::size_t>(kWemmImageChannels) *
                                           static_cast<std::size_t>(kWemmImagePatchSize) *
                                           static_cast<std::size_t>(kWemmImagePatchSize);
    if (first.size() != kSliceElements || second.size() != kSliceElements) {
      return fail(error, "WeMM GGUF vision mmproj patch tensors '" + mapping.gguf + "' / '" +
                             mapping.gguf_secondary + "' decoded to unexpected element counts");
    }
    const std::size_t patch_pixels = static_cast<std::size_t>(kWemmImagePatchSize) * kWemmImagePatchSize;
    const std::size_t canonical_elements =
        static_cast<std::size_t>(kWemmVisionHidden) * kWemmImageChannels * kWemmImageTemporalPatchSize *
        kWemmImagePatchSize * kWemmImagePatchSize;
    std::vector<float> canonical(canonical_elements, 0.0f);
    // canonical layout [out][channel][temporal_slice][ph][pw]; raw GGUF layout
    // [out][channel][ph][pw] for each of the two temporal slices.
    bool finite = true;
    for (int o = 0; o < kWemmVisionHidden; ++o) {
      for (int c = 0; c < kWemmImageChannels; ++c) {
        const std::size_t raw_base = (static_cast<std::size_t>(o) * kWemmImageChannels + c) * patch_pixels;
        for (int t = 0; t < kWemmImageTemporalPatchSize; ++t) {
          const std::vector<float> &src = t == 0 ? first : second;
          const std::size_t dst_base =
              ((static_cast<std::size_t>(o) * kWemmImageChannels + c) * kWemmImageTemporalPatchSize + t) *
              patch_pixels;
          for (std::size_t p = 0; p < patch_pixels; ++p) {
            const float value = src[raw_base + p];
            finite = finite && std::isfinite(value);
            canonical[dst_base + p] = value;
          }
        }
      }
    }
    if (!finite) {
      return fail(error, "WeMM GGUF vision mmproj patch tensor '" + mapping.canonical +
                             "' contains a non-finite decoded value");
    }
    if (out != nullptr) *out = std::move(canonical);
    if (error != nullptr) error->clear();
    return true;
  }
  std::vector<float> values;
  if (!decode_raw_tensor(mapping.gguf, &values)) return false;
  std::size_t expected = 1;
  for (std::int64_t dim : mapping.canonical_shape) expected *= static_cast<std::size_t>(dim);
  if (values.size() != expected) {
    return fail(error, "WeMM GGUF vision mmproj tensor '" + mapping.gguf + "' (canonical '" +
                           mapping.canonical + "') decoded to " + std::to_string(values.size()) +
                           " values, expected " + std::to_string(expected));
  }
  if (out != nullptr) *out = std::move(values);
  if (error != nullptr) error->clear();
  return true;
}

Json wemm_vision_gguf_manifest_details(const gguf::MappedModel &model) {
  const gguf::Metadata &md = model.metadata();
  Json details = Json::object();
  details.set("format", Json("gguf-mmproj"));
  std::string architecture, type, projector;
  meta_string(md, "general.architecture", &architecture);
  meta_string(md, "general.type", &type);
  meta_string(md, "clip.projector_type", &projector);
  details.set("architecture", Json(architecture));
  details.set("general_type", Json(type));
  details.set("projector_type", Json(projector));
  details.set("source_dtype", Json(wemm_vision_gguf_source_dtype(model)));
  std::map<std::string, int> type_counts;
  for (const gguf::TensorInfo &tensor : model.tensors()) ++type_counts[tensor.type_name];
  Json counts = Json::object();
  for (const auto &entry : type_counts) counts.set(entry.first, Json(entry.second));
  details.set("tensor_type_counts", std::move(counts));
  details.set("canonical_tensor_count", Json(static_cast<long long>(wemm_vision_gguf_tensor_mappings().size())));
  details.set("gguf_tensor_count", Json(static_cast<long long>(model.tensors().size())));
  details.set("gguf_raw_tensor_inventory_matched", Json(static_cast<long long>(expected_gguf_tensor_count())));
  Json clip = Json::object();
  clip.set("projector_type", Json(projector));
  auto put_int = [&](const char *key, const char *meta_key) {
    std::int64_t value = 0;
    if (meta_integer(md, meta_key, &value)) clip.set(key, Json(static_cast<long long>(value)));
  };
  put_int("projection_dim", "clip.vision.projection_dim");
  put_int("image_size", "clip.vision.image_size");
  put_int("patch_size", "clip.vision.patch_size");
  put_int("embedding_length", "clip.vision.embedding_length");
  put_int("feed_forward_length", "clip.vision.feed_forward_length");
  put_int("block_count", "clip.vision.block_count");
  put_int("head_count", "clip.vision.attention.head_count");
  put_int("spatial_merge_size", "clip.vision.spatial_merge_size");
  clip.set("temporal_patch_size", Json(static_cast<long long>(kWemmImageTemporalPatchSize)));
  double eps = 0.0;
  if (meta_float(md, "clip.vision.attention.layer_norm_epsilon", &eps)) clip.set("layer_norm_epsilon", Json(eps));
  bool use_gelu = false;
  if (meta_bool(md, "clip.use_gelu", &use_gelu)) clip.set("use_gelu", Json(use_gelu));
  Json mean = Json::array();
  const gguf::MetaValue *mean_value = meta(md, "clip.vision.image_mean");
  if (mean_value != nullptr && mean_value->kind == gguf::MetaValue::Kind::Floats) {
    for (double v : mean_value->floats) mean.push(Json(v));
  }
  clip.set("image_mean", std::move(mean));
  Json stdv = Json::array();
  const gguf::MetaValue *std_value = meta(md, "clip.vision.image_std");
  if (std_value != nullptr && std_value->kind == gguf::MetaValue::Kind::Floats) {
    for (double v : std_value->floats) stdv.push(Json(v));
  }
  clip.set("image_std", std::move(stdv));
  clip.set("deepstack_layers", Json(false));
  details.set("clip", std::move(clip));
  Json tensors = Json::array();
  for (const auto &m : wemm_vision_gguf_tensor_mappings()) {
    Json entry = Json::object();
    entry.set("canonical", Json(m.canonical));
    entry.set("gguf", Json(m.gguf));
    if (!m.gguf_secondary.empty()) entry.set("gguf_secondary", Json(m.gguf_secondary));
    entry.set("kind", Json(kind_name(m.kind)));
    entry.set("quantizable", Json(m.quantizable));
    Json cs = Json::array();
    for (std::int64_t d : m.canonical_shape) cs.push(Json(static_cast<long long>(d)));
    entry.set("canonical_shape", std::move(cs));
    Json gs = Json::array();
    for (std::uint64_t d : m.gguf_shape) gs.push(Json(static_cast<long long>(d)));
    entry.set("gguf_shape", std::move(gs));
    Json types = Json::array();
    const gguf::TensorInfo *info = model.find_tensor(m.gguf);
    if (info != nullptr) types.push(Json(info->type_name));
    if (!m.gguf_secondary.empty()) {
      const gguf::TensorInfo *second = model.find_tensor(m.gguf_secondary);
      if (second != nullptr) types.push(Json(second->type_name));
    }
    entry.set("source_types", std::move(types));
    tensors.push(std::move(entry));
  }
  details.set("tensors", std::move(tensors));
  return details;
}

}  // namespace ghostane
