#include "gemma_gguf_converter.h"



#include <sys/stat.h>



#include <algorithm>

#include <cerrno>

#include <cmath>

#include <cstdio>

#include <cstring>

#include <exception>

#include <optional>

#include <stdexcept>

#include <string>

#include <vector>



#include "gguf.h"

#include "json_dom.h"

#include "tokenizer.h"



namespace ghostane {

namespace {



constexpr int kLayers = 24;

constexpr int kHidden = 512;

constexpr int kEmbedding = 768;

constexpr int kHeads = 4;

constexpr int kIntermediate = 2048;

constexpr int kVocab = 262144;

constexpr int kSlidingWindow = 512;



std::string dims_string(const std::vector<std::uint64_t> &dims) {

  std::string out = "[";

  for (std::size_t i = 0; i < dims.size(); ++i) {

    if (i != 0) out += ", ";

    out += std::to_string(dims[i]);

  }

  return out + "]";

}



std::string shape_string(const std::vector<std::int64_t> &shape) {

  std::string out = "[";

  for (std::size_t i = 0; i < shape.size(); ++i) {

    if (i != 0) out += ", ";

    out += std::to_string(shape[i]);

  }

  return out + "]";

}



std::vector<std::uint64_t> reversed_expected(const std::vector<std::int64_t> &canonical) {

  std::vector<std::uint64_t> out;

  out.reserve(canonical.size());

  for (auto it = canonical.rbegin(); it != canonical.rend(); ++it) {

    out.push_back(static_cast<std::uint64_t>(*it));

  }

  return out;

}



std::vector<std::int64_t> canonical_actual(const std::vector<std::uint64_t> &gguf_dims) {

  std::vector<std::int64_t> out;

  out.reserve(gguf_dims.size());

  for (auto it = gguf_dims.rbegin(); it != gguf_dims.rend(); ++it) {

    out.push_back(static_cast<std::int64_t>(*it));

  }

  return out;

}



const gguf::MetaValue *meta(const gguf::Metadata &metadata, const std::string &key) {

  const auto it = metadata.values.find(key);

  return it == metadata.values.end() ? nullptr : &it->second;

}



bool meta_string(const gguf::Metadata &metadata, const std::string &key, std::string *out) {

  const gguf::MetaValue *value = meta(metadata, key);

  if (value == nullptr || value->kind != gguf::MetaValue::Kind::String) return false;

  *out = value->string;

  return true;

}



bool meta_integer(const gguf::Metadata &metadata, const std::string &key, std::int64_t *out) {

  const gguf::MetaValue *value = meta(metadata, key);

  if (value == nullptr || value->kind != gguf::MetaValue::Kind::Integer) return false;

  *out = value->integer;

  return true;



}



bool meta_float(const gguf::Metadata &metadata, const std::string &key, double *out) {

  const gguf::MetaValue *value = meta(metadata, key);

  if (value == nullptr || value->kind != gguf::MetaValue::Kind::Float) return false;

  *out = value->floating;

  return true;

}



std::string arch_key(const char *suffix) { return std::string("gemma-embedding2.") + suffix; }



bool require_integer(const gguf::Metadata &metadata, const std::string &key, std::int64_t expected,

                     std::string *error) {

  std::int64_t actual = 0;

  if (!meta_integer(metadata, key, &actual)) {

    if (error) *error = "GGUF metadata '" + key + "' is missing or not an integer (expected " +

                         std::to_string(expected) + ")";

    return false;

  }

  if (actual != expected) {

    if (error) *error = "unsupported EmbeddingGemma 2 GGUF architecture: " + key + "=" +

                         std::to_string(actual) + " (expected " + std::to_string(expected) + ")";

    return false;

  }

  return true;

}



bool require_float_close(const gguf::Metadata &metadata, const std::string &key, double expected,

                         std::string *error) {

  double actual = 0.0;

  if (!meta_float(metadata, key, &actual)) {

    if (error) *error = "GGUF metadata '" + key + "' is missing or not a float (expected " +

                         std::to_string(expected) + ")";

    return false;

  }

  if (std::fabs(actual - expected) > std::fabs(expected) * 1e-6) {

    if (error) *error = "unsupported EmbeddingGemma 2 GGUF architecture: " + key + "=" +

                         std::to_string(actual) + " (expected " + std::to_string(expected) + ")";

    return false;

  }

  return true;

}



struct GgufArchitecture {

  Json config;

  std::string source_dtype;  // f16-gguf | bf16-gguf | q8_0-gguf | q{2,3,4,5,6}_k-gguf

  std::string source_type_name;  // F16 | BF16 | Q8_0 | Q2_K | Q3_K | Q4_K | Q5_K | Q6_K

  std::int64_t sliding_window_metadata = 0;

};



bool build_gguf_architecture(const gguf::MappedModel &model, GgufArchitecture *out, std::string *error) {

  const gguf::Metadata &metadata = model.metadata();

  std::string architecture;

  if (!meta_string(metadata, "general.architecture", &architecture) || architecture != "gemma-embedding2") {

    if (error) *error = "unsupported GGUF architecture: general.architecture='" + architecture +

                         "' (expected 'gemma-embedding2')";

    return false;

  }

  if (!require_integer(metadata, arch_key("block_count"), kLayers, error) ||

      !require_integer(metadata, arch_key("embedding_length"), kHidden, error) ||

      !require_integer(metadata, arch_key("feed_forward_length"), kIntermediate, error) ||

      !require_integer(metadata, arch_key("attention.head_count"), kHeads, error) ||

      !require_integer(metadata, arch_key("embedding_length_out"), kEmbedding, error) ||

      !require_integer(metadata, arch_key("embedding_length_per_layer_input"), kHidden, error) ||

      !require_integer(metadata, arch_key("attention.key_length"), 512, error) ||

      !require_integer(metadata, arch_key("attention.value_length"), 512, error) ||

      !require_integer(metadata, arch_key("attention.key_length_swa"), 256, error) ||

      !require_integer(metadata, arch_key("attention.value_length_swa"), 256, error) ||

      !require_integer(metadata, arch_key("rope.dimension_count"), 512, error) ||

      !require_integer(metadata, arch_key("rope.dimension_count_swa"), 256, error)) {

    return false;

  }

  if (!require_float_close(metadata, arch_key("attention.layer_norm_rms_epsilon"), 1e-6, error) ||

      !require_float_close(metadata, arch_key("rope.freq_base"), 1000000.0, error) ||

      !require_float_close(metadata, arch_key("rope.freq_base_swa"), 10000.0, error)) {

    return false;

  }

  std::int64_t context_length = 0;

  if (!meta_integer(metadata, arch_key("context_length"), &context_length) || context_length < 8192) {

    if (error) *error = "unsupported EmbeddingGemma 2 GGUF architecture: context_length must be an integer >= 8192";

    return false;

  }

  std::int64_t sliding_window = 0;

  if (!meta_integer(metadata, arch_key("attention.sliding_window"), &sliding_window) ||

      (sliding_window != kSlidingWindow && sliding_window != 1024)) {

    if (error) *error = "unsupported EmbeddingGemma 2 GGUF architecture: attention.sliding_window=" +

                         std::to_string(sliding_window) + " (expected 512 or llama.cpp gemma4 1024)";

    return false;

  }

  const gguf::MetaValue *head_count_kv = meta(metadata, arch_key("attention.head_count_kv"));

  const gguf::MetaValue *sliding_pattern = meta(metadata, arch_key("attention.sliding_window_pattern"));

  if (head_count_kv == nullptr || head_count_kv->kind != gguf::MetaValue::Kind::Integers ||

      head_count_kv->integers.size() != kLayers) {

    if (error) *error = "GGUF metadata 'gemma-embedding2.attention.head_count_kv' must list 24 integers";

    return false;

  }

  if (sliding_pattern == nullptr || sliding_pattern->kind != gguf::MetaValue::Kind::Integers ||

      sliding_pattern->integers.size() != kLayers) {

    if (error) *error = "GGUF metadata 'gemma-embedding2.attention.sliding_window_pattern' must list 24 booleans";

    return false;

  }

  const gguf::MetaValue *tokens = meta(metadata, "tokenizer.ggml.tokens");

  if (tokens == nullptr || tokens->kind != gguf::MetaValue::Kind::Strings ||

      tokens->strings.size() != static_cast<std::size_t>(kVocab)) {

    if (error) *error = "GGUF tokenizer.ggml.tokens must contain 262144 pieces for EmbeddingGemma 2";

    return false;

  }

  const gguf::TensorInfo *embed = model.find_tensor("token_embd.weight");

  if (embed == nullptr) {

    if (error) *error = "GGUF file is missing tensor 'token_embd.weight' (required for 'language_model.embed_tokens.weight')";

    return false;

  }

  std::string source_dtype;

  std::string source_type_name;

  if (embed->type_name == "F16") {

    source_dtype = "f16-gguf";

    source_type_name = "F16";

  } else if (embed->type_name == "BF16") {

    source_dtype = "bf16-gguf";

    source_type_name = "BF16";

  } else if (embed->type_name == "Q8_0") {

    source_dtype = "q8_0-gguf";

    source_type_name = "Q8_0";

  } else if (embed->type_name == "Q2_K" || embed->type_name == "Q3_K" || embed->type_name == "Q4_K" ||
             embed->type_name == "Q5_K" || embed->type_name == "Q6_K") {

    source_type_name = embed->type_name;

    source_dtype = std::string("q") + embed->type_name[1] + "_k-gguf";

  } else {

    if (error) *error = "GGUF tensor 'token_embd.weight' has type " + embed->type_name +

                         "; GGUF import requires an F16, BF16, Q8_0 or K-quant (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K) embedding source";

    return false;

  }

  const int full_layers[4] = {5, 11, 17, 23};

  Json layer_types = Json::array();

  Json per_layer = Json::object();

  for (int i = 0; i < kLayers; ++i) {

    const bool full = std::find(std::begin(full_layers), std::end(full_layers), i) != std::end(full_layers);

    const std::int64_t expected_kv = full ? 1 : 2;

    if (head_count_kv->integers[static_cast<std::size_t>(i)] != expected_kv) {

      if (error) *error = "unsupported EmbeddingGemma 2 GGUF architecture: attention.head_count_kv[" +

                           std::to_string(i) + "]=" +

                           std::to_string(head_count_kv->integers[static_cast<std::size_t>(i)]) +

                           " (expected " + std::to_string(expected_kv) + ")";

      return false;

    }

    const bool pattern_sliding = sliding_pattern->integers[static_cast<std::size_t>(i)] != 0;

    if (pattern_sliding == full) {

      if (error) *error = "unsupported EmbeddingGemma 2 GGUF architecture: attention.sliding_window_pattern[" +

                           std::to_string(i) + "] disagrees with full_attention at layers 5, 11, 17, 23";

      return false;

    }

    layer_types.push(Json(full ? "full_attention" : "sliding_attention"));

    if (full) {

      char key[3];

      std::snprintf(key, sizeof(key), "%02d", i);

      Json entry = Json::object();

      entry.set("head_dim", Json(512));

      entry.set("num_key_value_heads", Json(1));

      per_layer.set(key, std::move(entry));

    }

  }

  Json config = Json::object();

  config.set("model_type", Json("embedding_gemma2"));

  Json architectures = Json::array();

  architectures.push(Json("EmbeddingGemma2Model"));

  config.set("architectures", std::move(architectures));

  Json tc = Json::object();

  tc.set("model_type", Json("embedding_gemma2_text"));

  tc.set("num_hidden_layers", Json(kLayers));

  tc.set("hidden_size", Json(kHidden));

  tc.set("embedding_dim", Json(kEmbedding));

  tc.set("num_attention_heads", Json(kHeads));

  tc.set("intermediate_size", Json(kIntermediate));

  tc.set("vocab_size", Json(kVocab));

  tc.set("sliding_window", Json(kSlidingWindow));

  tc.set("num_key_value_heads", Json(2));

  tc.set("head_dim", Json(256));

  tc.set("hidden_size_per_layer_input", Json(kHidden));

  tc.set("max_position_embeddings", Json(static_cast<long long>(context_length)));

  tc.set("hidden_activation", Json("gelu_pytorch_tanh"));

  tc.set("rms_norm_eps", Json(1e-6));

  tc.set("layer_types", std::move(layer_types));

  tc.set("per_layer_config", std::move(per_layer));

  Json rope = Json::object();

  Json sliding_rope = Json::object();

  sliding_rope.set("rope_type", Json("default"));

  sliding_rope.set("rope_theta", Json(10000.0));

  Json full_rope = Json::object();

  full_rope.set("rope_type", Json("default"));

  full_rope.set("rope_theta", Json(1000000.0));

  rope.set("sliding_attention", std::move(sliding_rope));

  rope.set("full_attention", std::move(full_rope));

  tc.set("rope_parameters", std::move(rope));

  config.set("text_config", std::move(tc));

  out->config = std::move(config);

  out->source_dtype = source_dtype;

  out->source_type_name = source_type_name;

  out->sliding_window_metadata = sliding_window;

  return true;

}



class GgufWeightSource final : public GemmaWeightSource {

 public:

  GgufWeightSource(const gguf::MappedModel &model, const GgufArchitecture &architecture)

      : model_(model), architecture_(architecture) {}



  bool describe(const std::string &name, const std::vector<std::int64_t> &expected_shape,

                GemmaTensorDescriptor *out, std::string *error) const override {

    std::string gguf_name;

    if (!gemma_gguf_map_tensor_name(name, &gguf_name)) {

      if (error) *error = "no GGUF namespace mapping for canonical tensor '" + name + "'";

      return false;

    }

    const gguf::TensorInfo *tensor = model_.find_tensor(gguf_name);

    if (tensor == nullptr) {

      if (error) *error = "GGUF file is missing tensor '" + gguf_name + "' (required for canonical '" +

                           name + "')";

      return false;

    }

    const std::vector<std::uint64_t> expected_gguf = reversed_expected(expected_shape);

    if (tensor->dimensions != expected_gguf) {

      if (error) *error = "GGUF tensor '" + gguf_name + "' (canonical '" + name + "') has shape " +

                           dims_string(tensor->dimensions) + " (canonical " +

                           shape_string(canonical_actual(tensor->dimensions)) + "), expected " +

                           dims_string(expected_gguf) + " (canonical " + shape_string(expected_shape) +

                           ") in GGUF ne order";

      return false;

    }

    const bool table = name == "language_model.embed_tokens.weight";

    if (table) {

      if (tensor->type_name != architecture_.source_type_name) {

        if (error) *error = "GGUF tensor '" + gguf_name + "' has type " + tensor->type_name +

                             "; " + architecture_.source_dtype + " requires a " +

                             architecture_.source_type_name + " embedding table (expected " +

                             architecture_.source_type_name + ")";

        return false;

      }

    } else {

      const bool high_precision_source = architecture_.source_type_name == "F16" ||
                                        architecture_.source_type_name == "BF16";

      bool allowed = tensor->type_name == "F32" || tensor->type_name == architecture_.source_type_name;

      if (!allowed && !high_precision_source) {

        if (tensor->type_name == "F16") {

          allowed = true;

        } else if (const std::optional<std::uint32_t> ggml_type = gguf::ggml_type_from_name(tensor->type_name);

                   ggml_type.has_value() && (*ggml_type == 8 || gguf::is_k_quant_type(*ggml_type))) {

          allowed = true;

        }

      }

      if (!allowed) {

        if (error) *error = "GGUF tensor '" + gguf_name + "' (canonical '" + name + "') has type " +

                             tensor->type_name + "; " + architecture_.source_dtype +

                             (high_precision_source

                                  ? " high-precision source expects " + architecture_.source_type_name +

                                        " or F32 graph weights"

                                  : " source expects Q8_0, K-quant (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K), F16 or F32 graph weights");

        return false;

      }

    }

    out->dtype = tensor->type_name;

    out->shape = expected_shape;

    return true;

  }



  bool read_raw(const std::string &name, const std::vector<std::int64_t> &expected_shape,

                std::vector<std::uint8_t> *bytes, GemmaTensorDescriptor *out,

                std::string *error) const override {

    if (!describe(name, expected_shape, out, error)) return false;

    std::string gguf_name;

    gemma_gguf_map_tensor_name(name, &gguf_name);

    const gguf::TensorInfo *tensor = model_.find_tensor(gguf_name);

    const std::uint8_t *data = tensor != nullptr ? model_.tensor_bytes(*tensor) : nullptr;

    if (data == nullptr) {

      if (error) *error = "cannot read GGUF tensor '" + gguf_name + "' payload (out of bounds)";

      return false;

    }

    bytes->assign(data, data + tensor->byte_size);

    return true;

  }



 private:

  const gguf::MappedModel &model_;

  const GgufArchitecture &architecture_;

};



Json build_source_details(const gguf::MappedModel &model, const GgufArchitecture &architecture) {

  Json details = Json::object();

  details.set("format", Json("gguf"));

  details.set("gguf_version", Json(static_cast<long long>(model.metadata().version)));

  details.set("general_architecture", Json("gemma-embedding2"));

  details.set("alignment_bytes", Json(static_cast<long long>(model.alignment())));

  details.set("tensor_data_offset", Json(static_cast<long long>(model.tensor_data_offset())));

  details.set("sliding_window_metadata", Json(static_cast<long long>(architecture.sliding_window_metadata)));

  details.set("sliding_window_effective_for_embed64", Json(kSlidingWindow));

  details.set("note", Json("llama.cpp gemma-embedding2 stores tensor dims in GGUF ne order; canonical HF shape is the reverse and row-major bytes are unchanged"));

  details.set("source_dtype", Json(architecture.source_dtype));

  std::uint64_t f32 = 0, f16 = 0, bf16 = 0, q8_0 = 0;

  std::uint64_t q2_k = 0, q3_k = 0, q4_k = 0, q5_k = 0, q6_k = 0;

  std::uint64_t q8_0_blocks = 0;

  std::uint64_t q2_k_blocks = 0, q3_k_blocks = 0, q4_k_blocks = 0, q5_k_blocks = 0, q6_k_blocks = 0;

  for (const gguf::TensorInfo &tensor : model.tensors()) {

    if (tensor.type_name == "F32") ++f32;

    else if (tensor.type_name == "F16") ++f16;

    else if (tensor.type_name == "BF16") ++bf16;

    else if (tensor.type_name == "Q8_0") {

      ++q8_0;

      q8_0_blocks += tensor.byte_size / gguf::kQ8_0BlockBytes;

    } else if (tensor.type_name == "Q2_K") {

      ++q2_k;

      q2_k_blocks += tensor.byte_size / gguf::kQ2KBlockBytes;

    } else if (tensor.type_name == "Q3_K") {

      ++q3_k;

      q3_k_blocks += tensor.byte_size / gguf::kQ3KBlockBytes;

    } else if (tensor.type_name == "Q4_K") {

      ++q4_k;

      q4_k_blocks += tensor.byte_size / gguf::kQ4KBlockBytes;

    } else if (tensor.type_name == "Q5_K") {

      ++q5_k;

      q5_k_blocks += tensor.byte_size / gguf::kQ5KBlockBytes;

    } else if (tensor.type_name == "Q6_K") {

      ++q6_k;

      q6_k_blocks += tensor.byte_size / gguf::kQ6KBlockBytes;

    }

  }

  details.set("total_tensors", Json(static_cast<long long>(model.tensors().size())));

  Json types = Json::object();

  types.set("F32", Json(static_cast<long long>(f32)));

  types.set("F16", Json(static_cast<long long>(f16)));

  types.set("BF16", Json(static_cast<long long>(bf16)));

  types.set("Q8_0", Json(static_cast<long long>(q8_0)));

  types.set("Q2_K", Json(static_cast<long long>(q2_k)));

  types.set("Q3_K", Json(static_cast<long long>(q3_k)));

  types.set("Q4_K", Json(static_cast<long long>(q4_k)));

  types.set("Q5_K", Json(static_cast<long long>(q5_k)));

  types.set("Q6_K", Json(static_cast<long long>(q6_k)));

  details.set("tensor_type_counts", std::move(types));

  details.set("q8_0_blocks", Json(static_cast<long long>(q8_0_blocks)));

  details.set("q8_0_elements", Json(static_cast<long long>(q8_0_blocks * gguf::kQ8_0BlockElements)));

  Json kblocks = Json::object();

  kblocks.set("Q2_K", Json(static_cast<long long>(q2_k_blocks)));

  kblocks.set("Q3_K", Json(static_cast<long long>(q3_k_blocks)));

  kblocks.set("Q4_K", Json(static_cast<long long>(q4_k_blocks)));

  kblocks.set("Q5_K", Json(static_cast<long long>(q5_k_blocks)));

  kblocks.set("Q6_K", Json(static_cast<long long>(q6_k_blocks)));

  details.set("k_quant_blocks", std::move(kblocks));

  Json kelements = Json::object();

  kelements.set("Q2_K", Json(static_cast<long long>(q2_k_blocks * gguf::kKQuantBlockElements)));

  kelements.set("Q3_K", Json(static_cast<long long>(q3_k_blocks * gguf::kKQuantBlockElements)));

  kelements.set("Q4_K", Json(static_cast<long long>(q4_k_blocks * gguf::kKQuantBlockElements)));

  kelements.set("Q5_K", Json(static_cast<long long>(q5_k_blocks * gguf::kKQuantBlockElements)));

  kelements.set("Q6_K", Json(static_cast<long long>(q6_k_blocks * gguf::kKQuantBlockElements)));

  details.set("k_quant_elements", std::move(kelements));

  return details;

}



}  // namespace



bool gemma_gguf_map_tensor_name(const std::string &canonical_name, std::string *gguf_name) {

  if (gguf_name == nullptr) return false;

  static const std::pair<const char *, const char *> kGlobals[] = {

      {"language_model.embed_tokens.weight", "token_embd.weight"},

      {"language_model.embedding_projection.weight", "output.weight"},

      {"language_model.norm.weight", "output_norm.weight"},

      {"language_model.ple.per_layer_model_projection.weight", "per_layer_model_proj.weight"},

      {"language_model.ple.per_layer_projection_norm.weight", "per_layer_proj_norm.weight"},

  };

  for (const auto &entry : kGlobals) {

    if (canonical_name == entry.first) {

      *gguf_name = entry.second;

      return true;

    }

  }

  const std::string prefix = "language_model.layers.";

  if (canonical_name.rfind(prefix, 0) != 0) return false;

  const std::size_t dot = canonical_name.find('.', prefix.size());

  if (dot == std::string::npos) return false;

  const std::string number = canonical_name.substr(prefix.size(), dot - prefix.size());

  if (number.empty() || number.size() > 2) return false;

  int layer = 0;

  for (char c : number) {

    if (c < '0' || c > '9') return false;

    layer = layer * 10 + (c - '0');

  }

  if (layer < 0 || layer >= kLayers) return false;

  if (number.size() > 1 && number[0] == '0') return false;

  const std::string suffix = canonical_name.substr(dot + 1);

  static const std::pair<const char *, const char *> kLayers[] = {

      {"input_layernorm.weight", "attn_norm.weight"},

      {"post_attention_layernorm.weight", "post_attention_norm.weight"},

      {"pre_feedforward_layernorm.weight", "ffn_norm.weight"},

      {"post_feedforward_layernorm.weight", "post_ffw_norm.weight"},

      {"ple_block.post_per_layer_input_norm.weight", "post_norm.weight"},

      {"ple_block.per_layer_input_gate.weight", "inp_gate.weight"},

      {"ple_block.per_layer_projection.weight", "proj.weight"},

      {"layer_scalar", "layer_output_scale.weight"},

      {"self_attn.q_proj.weight", "attn_q.weight"},

      {"self_attn.k_proj.weight", "attn_k.weight"},

      {"self_attn.v_proj.weight", "attn_v.weight"},

      {"self_attn.o_proj.weight", "attn_output.weight"},

      {"self_attn.q_norm.weight", "attn_q_norm.weight"},

      {"self_attn.k_norm.weight", "attn_k_norm.weight"},

      {"mlp.gate_proj.weight", "ffn_gate.weight"},

      {"mlp.up_proj.weight", "ffn_up.weight"},

      {"mlp.down_proj.weight", "ffn_down.weight"},

  };

  for (const auto &entry : kLayers) {

    if (suffix == entry.first) {

      *gguf_name = "blk." + std::to_string(layer) + "." + entry.second;

      return true;

    }

  }

  return false;

}



bool looks_like_gemma_gguf_file(const std::string &path) {

  struct stat info {};

  if (::stat(path.c_str(), &info) != 0 || !S_ISREG(info.st_mode)) return false;

  std::FILE *file = std::fopen(path.c_str(), "rb");

  if (file == nullptr) return false;

  char magic[4] = {};

  const bool is_gguf = std::fread(magic, 1, 4, file) == 4 && std::memcmp(magic, "GGUF", 4) == 0;

  std::fclose(file);

  return is_gguf;

}



bool validate_gemma_gguf_file(const std::string &path, std::string *error) {

  gguf::MappedModel model;

  std::string parse_error;

  if (!gguf::read_model(path, &model, &parse_error)) {

    if (error) *error = parse_error;

    return false;

  }

  GgufArchitecture architecture;

  std::string arch_error;

  if (!build_gguf_architecture(model, &architecture, &arch_error)) {

    if (error) *error = "'" + path + "': " + arch_error;

    return false;

  }

  GgufWeightSource source(model, architecture);

  std::string validation_error;

  if (!validate_gemma_weight_source(architecture.config, source, &validation_error)) {

    if (error) *error = "'" + path + "': " + validation_error;

    return false;

  }

  std::string tokenizer_error;

  const std::shared_ptr<const GemmaTokenizer> tokenizer =

      GemmaTokenizer::from_metadata(model.metadata(), path, &tokenizer_error);

  if (!tokenizer) {

    if (error) *error = "'" + path + "': " + tokenizer_error;

    return false;

  }

  if (error != nullptr) error->clear();

  return true;

}



bool gemma_gguf_source_dtype(const std::string &path, std::string *source_dtype, std::string *error) {

  gguf::MappedModel model;

  std::string parse_error;

  if (!gguf::read_model(path, &model, &parse_error)) {

    if (error) *error = parse_error;

    return false;

  }

  GgufArchitecture architecture;

  if (!build_gguf_architecture(model, &architecture, error)) return false;

  if (source_dtype != nullptr) *source_dtype = architecture.source_dtype;

  if (error != nullptr) error->clear();

  return true;

}



bool generate_gemma_gguf_coreml_package(const std::string &gguf_path, const std::string &output_dir,

                                        const CoreMlSourceFingerprint *source_fingerprint,

                                        GemmaPackageReport *report, std::string *error) {

  gguf::MappedModel model;

  std::string parse_error;

  if (!gguf::read_model(gguf_path, &model, &parse_error)) {

    if (error) *error = "Gemma GGUF conversion failed: " + parse_error;

    return false;

  }

  GgufArchitecture architecture;

  std::string arch_error;

  if (!build_gguf_architecture(model, &architecture, &arch_error)) {

    if (error) *error = "Gemma GGUF conversion failed: " + arch_error;

    return false;

  }

  const GgufWeightSource source(model, architecture);

  GemmaPackageOptions options;

  options.source_kind = "gguf-file";

  options.source_dtype = architecture.source_dtype;

  options.tokenizer_source_path.clear();

  options.source_details = build_source_details(model, architecture);

  return generate_gemma_package_from_source(architecture.config, source, options, output_dir,

                                           source_fingerprint, report, error);

}



bool generate_gemma_gguf_text_bucket_package(const std::string &gguf_path, const std::string &output_dir,
                                             int bucket_tokens, int slots, const std::string &function_name,
                                             const std::string &package_dir_name,
                                             const CoreMlSourceFingerprint *source_fingerprint,
                                             GemmaPackageReport *report, std::string *error) {
  if (bucket_tokens <= 0 || slots <= 0 || function_name.empty() || package_dir_name.empty()) {
    if (error != nullptr) *error = "invalid GGUF text bucket package parameters";
    return false;
  }
  gguf::MappedModel model;
  std::string parse_error;
  if (!gguf::read_model(gguf_path, &model, &parse_error)) {
    if (error != nullptr) *error = "Gemma GGUF text bucket conversion failed: " + parse_error;
    return false;
  }
  GgufArchitecture architecture;
  std::string arch_error;
  if (!build_gguf_architecture(model, &architecture, &arch_error)) {
    if (error != nullptr) *error = "Gemma GGUF text bucket conversion failed: " + arch_error;
    return false;
  }
  const GgufWeightSource source(model, architecture);
  GemmaPackageOptions options;
  options.source_kind = "gguf-file";
  options.source_dtype = architecture.source_dtype;
  options.tokenizer_source_path.clear();
  options.source_details = build_source_details(model, architecture);
  options.bucket_tokens = bucket_tokens;
  options.slots = slots;
  options.function_name = function_name;
  options.package_dir_name = package_dir_name;
  return generate_gemma_package_from_source(architecture.config, source, options, output_dir,
                                            source_fingerprint, report, error);
}

}  // namespace ghostane
