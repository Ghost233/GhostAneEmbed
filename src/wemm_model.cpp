#include "wemm_model.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <utility>

#include "json_dom.h"
#include "pooling.h"
#include "wemm_attention.h"
#include "wemm_gdn.h"
#include "wemm_tensor.h"

namespace ghostane {
namespace {

std::string read_text_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

std::vector<int> read_int_array(const Json &value, const std::string &what) {
  if (!value.is_array()) throw std::runtime_error(what + " must be an array");
  std::vector<int> out;
  for (const Json &item : value.as_array()) out.push_back(item.as_int());
  return out;
}

void require(bool condition, const std::string &message) {
  if (!condition) throw std::runtime_error("WeMM config: " + message);
}

std::string joined(const std::vector<std::string> &items) {
  std::string out;
  for (const std::string &item : items) {
    if (!out.empty()) out += ",";
    out += item;
  }
  return out;
}

bool is_wemm_omni_arch(const std::string &architectures) {
  return architectures.find("WeMMEmbeddingOmniModel") != std::string::npos ||
         architectures.find("WeMMOmniEmbedding") != std::string::npos;
}

bool is_wemm_vl_root(const Json &root) {
  if (!root.is_object()) return false;
  bool has_qwen35_arch = false;
  const Json *arch = root.find("architectures");
  if (arch != nullptr && arch->is_array()) {
    for (const Json &item : arch->as_array()) {
      if (item.is_string() && item.as_string() == "Qwen3_5ForConditionalGeneration") {
        has_qwen35_arch = true;
        break;
      }
    }
  }
  if (!has_qwen35_arch) return false;
  const Json *auto_map = root.find("auto_map");
  if (auto_map == nullptr || !auto_map->is_object()) return false;
  for (const char *key : {"AutoModel", "AutoModelForCausalLM"}) {
    const Json *entry = auto_map->find(key);
    if (entry != nullptr && entry->is_string() &&
        entry->as_string().find("WeMMEmbedding") != std::string::npos) {
      return true;
    }
  }
  return false;
}

}  // namespace

bool is_wemm_vl_config_json(const std::string &config_json_path) {
  try {
    return is_wemm_vl_root(Json::parse(read_text_file(config_json_path)));
  } catch (const std::exception &) {
    return false;
  }
}

bool read_wemm_embedding_token_id_from_tokenizer(const std::string &model_dir, int *out_id,
                                                 std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    return false;
  };
  try {
    const Json tok = Json::parse(read_text_file(model_dir + "/tokenizer.json"));
    if (!tok.is_object()) return fail("tokenizer.json root must be an object");
    const Json *added = tok.find("added_tokens");
    if (added == nullptr || !added->is_array()) {
      return fail("tokenizer.json has no added_tokens array defining <embedding>");
    }
    bool found = false;
    int id = -1;
    for (const Json &item : added->as_array()) {
      if (!item.is_object()) continue;
      const Json *content = item.find("content");
      const Json *tid = item.find("id");
      if (content != nullptr && content->is_string() && content->as_string() == "<embedding>") {
        if (tid == nullptr || !tid->is_number()) {
          return fail("tokenizer.json <embedding> entry has non-numeric id");
        }
        if (found) return fail("tokenizer.json contains duplicate <embedding> tokens");
        id = tid->as_int();
        found = true;
      }
    }
    if (!found || id < 0) return fail("tokenizer.json has no <embedding> special token");
    if (out_id != nullptr) *out_id = id;
    if (error != nullptr) error->clear();
    return true;
  } catch (const std::exception &e) {
    return fail(std::string("cannot read <embedding> token id from tokenizer.json: ") + e.what());
  }
}

int WemmConfig::linear_layers() const {
  int count = 0;
  for (const std::string &type : layer_types) {
    if (type == "linear_attention") ++count;
  }
  return count;
}

int WemmConfig::full_attention_layers() const {
  int count = 0;
  for (const std::string &type : layer_types) {
    if (type == "full_attention") ++count;
  }
  return count;
}

WemmConfig load_wemm_config(const std::string &model_dir) {
  const Json root = Json::parse(read_text_file(model_dir + "/config.json"));
  WemmConfig cfg;
  std::vector<std::string> architectures;
  if (root.contains("architectures")) {
    for (const Json &item : root.at("architectures").as_array()) architectures.push_back(item.as_string());
  }
  cfg.architectures = joined(architectures);
  const bool is_wemm_omni = is_wemm_omni_arch(cfg.architectures);
  const bool is_wemm_vl = is_wemm_vl_root(root);
  require(is_wemm_omni || is_wemm_vl,
          "unsupported architectures [" + cfg.architectures + "] (expected WeMMEmbeddingOmniModel)");
  if (is_wemm_vl) {
    // T54h: non-audio WeMM-Embedding VL model card video pipeline
    // (qwen-vl-utils 0.0.14 fetch_video + checkpoint Qwen3VLProcessor).
    cfg.video_rules = WemmVideoRules::wemm_vl_qwen3vl();
    const std::string processor_config_path = model_dir + "/processor_config.json";
    std::error_code processor_ec;
    if (std::filesystem::is_regular_file(processor_config_path, processor_ec)) {
      const Json pc = Json::parse(read_text_file(processor_config_path));
      const Json *vp = pc.find("video_processor");
      if (vp != nullptr && vp->is_object()) {
        const Json *patch = vp->find("patch_size");
        const Json *merge = vp->find("merge_size");
        if (patch != nullptr && patch->is_number() && merge != nullptr && merge->is_number()) {
          const int factor = patch->as_int() * merge->as_int();
          require(factor == 32, "unsupported Qwen3VL video_processor patch_size*merge_size (expected 32)");
          cfg.video_rules.processor_resize_factor = factor;
        }
        const Json *size = vp->find("size");
        if (size != nullptr && size->is_object()) {
          const Json *shortest = size->find("shortest_edge");
          const Json *longest = size->find("longest_edge");
          if (shortest != nullptr && shortest->is_number() && longest != nullptr && longest->is_number()) {
            require(shortest->as_int() > 0 && longest->as_int() > 0,
                    "invalid Qwen3VL video_processor size bounds in processor_config.json");
            cfg.video_rules.processor_min_pixels = shortest->as_int();
            cfg.video_rules.processor_max_pixels = longest->as_int();
          }
        }
      }
    }
  }
  cfg.has_audio = root.contains("audio_config") && root.at("audio_config").is_object();
  require(root.contains("model_type") && root.at("model_type").is_string() &&
              root.at("model_type").as_string() == "qwen3_5",
          "unsupported model_type (expected qwen3_5)");
  const Json &text = root.at("text_config");
  require(text.contains("model_type") && text.at("model_type").is_string() &&
              text.at("model_type").as_string() == "qwen3_5_text",
          "unsupported text_config.model_type (expected qwen3_5_text)");
  cfg.hidden_size = text.at("hidden_size").as_int();
  cfg.num_hidden_layers = text.at("num_hidden_layers").as_int();
  cfg.num_attention_heads = text.at("num_attention_heads").as_int();
  cfg.num_key_value_heads = text.at("num_key_value_heads").as_int();
  cfg.head_dim = text.at("head_dim").as_int();
  cfg.linear_num_key_heads = text.at("linear_num_key_heads").as_int();
  cfg.linear_num_value_heads = text.at("linear_num_value_heads").as_int();
  cfg.linear_key_head_dim = text.at("linear_key_head_dim").as_int();
  cfg.linear_value_head_dim = text.at("linear_value_head_dim").as_int();
  cfg.linear_conv_kernel_dim = text.at("linear_conv_kernel_dim").as_int();
  cfg.intermediate_size = text.at("intermediate_size").as_int();
  cfg.rms_norm_eps = static_cast<float>(text.at("rms_norm_eps").as_number());
  cfg.vocab_size = text.at("vocab_size").as_int();
  cfg.hidden_act = text.at("hidden_act").as_string();
  cfg.attention_bias = text.at("attention_bias").as_bool();
  cfg.attn_output_gate = text.at("attn_output_gate").as_bool();
  cfg.tie_word_embeddings = text.at("tie_word_embeddings").as_bool();
  const Json &rope = text.at("rope_parameters");
  cfg.rope_theta = static_cast<float>(rope.at("rope_theta").as_number());
  const double partial_rotary = rope.at("partial_rotary_factor").as_number();
  cfg.rotary_dim = static_cast<int>(static_cast<double>(cfg.head_dim) * partial_rotary);
  for (const Json &item : text.at("layer_types").as_array()) cfg.layer_types.push_back(item.as_string());
  if (root.contains("embedding_token_id")) {
    cfg.embedding_token_id = root.at("embedding_token_id").as_int();
  } else if (is_wemm_vl) {
    std::string tok_error;
    require(read_wemm_embedding_token_id_from_tokenizer(model_dir, &cfg.embedding_token_id, &tok_error),
            "missing embedding_token_id and " + tok_error);
  } else {
    require(false, "missing embedding_token_id");
  }
  if (root.contains("embedding_dimension")) {
    cfg.output_dimension = root.at("embedding_dimension").as_int();
  } else if (is_wemm_vl) {
    cfg.output_dimension = cfg.hidden_size;
  } else {
    require(false, "missing embedding_dimension");
  }
  cfg.mrl_dimensions = read_int_array(root.at("matryoshka_dimensions"), "matryoshka_dimensions");
  if (root.contains("embedding_inference")) {
    const Json &inference = root.at("embedding_inference");
    cfg.pooling_normalization = inference.at("pooling_normalization").as_string();
    cfg.max_tokens = inference.at("max_tokens").as_int();
    if (inference.contains("max_frames")) {
      require(inference.at("max_frames").is_number(), "embedding_inference.max_frames must be a positive integer");
      cfg.max_frames = inference.at("max_frames").as_int();
      require(cfg.max_frames > 0, "embedding_inference.max_frames must be positive");
    }
    if (inference.contains("pure_video_timestamp_policy")) {
      require(inference.at("pure_video_timestamp_policy").is_string() &&
                  inference.at("pure_video_timestamp_policy").as_string() == "source_frame_index_over_source_fps",
              "unsupported pure_video_timestamp_policy (expected source_frame_index_over_source_fps)");
    }
  } else if (is_wemm_vl) {
    cfg.pooling_normalization = "bf16_prefix";
    require(text.contains("max_position_embeddings") && text.at("max_position_embeddings").is_number(),
            "missing text_config.max_position_embeddings");
    const int max_pos = text.at("max_position_embeddings").as_int();
    require(max_pos > 0, "text_config.max_position_embeddings must be positive");
    cfg.max_tokens = std::min(max_pos, 32768);
  } else {
    require(false, "missing embedding_inference");
  }
  if (root.contains("pooling_type")) {
    require(root.at("pooling_type").is_string(),
            "missing pooling_type (expected LAST: native WeMM pooling selects the final <embedding> token)");
    cfg.pooling_type = root.at("pooling_type").as_string();
  } else if (is_wemm_vl) {
    cfg.pooling_type = "LAST";
  } else {
    require(false,
            "missing pooling_type (expected LAST: native WeMM pooling selects the final <embedding> token)");
  }

  std::string validation_error;
  if (!validate_wemm_config(cfg, &validation_error)) {
    throw std::runtime_error("WeMM config: " + validation_error);
  }
  return cfg;
}

bool validate_wemm_config(const WemmConfig &cfg, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    return false;
  };
  if (cfg.hidden_size <= 0) return fail("hidden_size must be positive");
  if (cfg.num_hidden_layers <= 0) return fail("num_hidden_layers must be positive");
  if (cfg.intermediate_size <= 0) return fail("intermediate_size must be positive");
  if (cfg.vocab_size <= 0) return fail("vocab_size must be positive");
  if (static_cast<int>(cfg.layer_types.size()) != cfg.num_hidden_layers) return fail("layer_types length mismatch");
  for (const std::string &type : cfg.layer_types) {
    if (type != "linear_attention" && type != "full_attention") return fail("unsupported layer type " + type);
  }
  if (cfg.full_attention_layers() > 0) {
    if (cfg.num_attention_heads <= 0 || cfg.num_key_value_heads <= 0 || cfg.head_dim <= 0) {
      return fail("unsupported full-attention geometry: dimensions must be positive");
    }
    if (cfg.num_attention_heads % cfg.num_key_value_heads != 0) {
      return fail("unsupported full-attention geometry: num_attention_heads must be divisible by num_key_value_heads");
    }
    if (cfg.rotary_dim <= 0 || cfg.rotary_dim > cfg.head_dim || (cfg.rotary_dim % 2) != 0) {
      return fail("unsupported rotary_dim " + std::to_string(cfg.rotary_dim) +
                  " (expected even integer in 2.." + std::to_string(cfg.head_dim) + ")");
    }
  }
  if (cfg.linear_layers() > 0) {
    if (cfg.linear_num_key_heads <= 0 || cfg.linear_num_value_heads <= 0 ||
        cfg.linear_key_head_dim <= 0 || cfg.linear_value_head_dim <= 0 ||
        cfg.linear_conv_kernel_dim <= 0) {
      return fail("unsupported GDN geometry: dimensions must be positive");
    }
    if (cfg.linear_num_value_heads % cfg.linear_num_key_heads != 0) {
      return fail("unsupported GDN geometry: linear_num_value_heads must be divisible by linear_num_key_heads");
    }
  }
  if (cfg.hidden_act != "silu") return fail("unsupported hidden_act " + cfg.hidden_act);
  if (!cfg.attn_output_gate) return fail("attn_output_gate must be true");
  if (cfg.attention_bias) return fail("attention_bias must be false");
  std::string pooling_config_error;
  if (!ghostane::validate_wemm_native_pooling_config(cfg.pooling_type, cfg.pooling_normalization,
                                                     &pooling_config_error)) {
    return fail(pooling_config_error);
  }
  if (!(cfg.embedding_token_id >= 0 && cfg.embedding_token_id < cfg.vocab_size)) {
    return fail("embedding_token_id out of range");
  }
  if (!(cfg.output_dimension > 0 && cfg.output_dimension <= cfg.hidden_size)) {
    return fail("invalid embedding_dimension");
  }
  if (cfg.mrl_dimensions.empty()) return fail("matryoshka_dimensions must not be empty");
  for (const int dim : cfg.mrl_dimensions) {
    if (!(dim > 0 && dim <= cfg.output_dimension)) return fail("MRL dimension out of range");
  }
  if (!(cfg.max_tokens > 0)) return fail("max_tokens must be positive");
  if (error != nullptr) error->clear();
  return true;
}

std::string wemm_model_name(const WemmConfig &cfg) {
  if (!cfg.has_audio && !is_wemm_omni_arch(cfg.architectures)) {
    if (cfg.hidden_size == 2048 && cfg.num_hidden_layers == 24) return "wemm-embedding-2b";
    if (cfg.hidden_size == 2560 && cfg.num_hidden_layers == 32) return "wemm-embedding-4b";
    if (cfg.hidden_size == 4096 && cfg.num_hidden_layers == 32) return "wemm-embedding-9b";
    return "wemm-embedding-h" + std::to_string(cfg.hidden_size) + "-l" +
           std::to_string(cfg.num_hidden_layers);
  }
  if (cfg.hidden_size == 1024 && cfg.num_hidden_layers == 24) return "wemm-embedding-omni-0.9b";
  if (cfg.hidden_size == 2048 && cfg.num_hidden_layers == 24) return "wemm-embedding-omni-3b";
  if (cfg.hidden_size == 2560 && cfg.num_hidden_layers == 32) return "wemm-embedding-omni-5b";
  if (cfg.hidden_size == 4096 && cfg.num_hidden_layers == 32) return "wemm-embedding-omni-9b";
  return "wemm-embedding-omni-h" + std::to_string(cfg.hidden_size) + "-l" +
         std::to_string(cfg.num_hidden_layers);
}

std::string wemm_function_name(const WemmConfig &cfg, int bucket_tokens) {
  if (cfg.hidden_size == 1024 && cfg.num_hidden_layers == 24 && bucket_tokens == 64) {
    return "wemm_ane_24l_64";
  }
  return "wemm_ane_" + std::to_string(cfg.num_hidden_layers) + "l_h" +
         std::to_string(cfg.hidden_size) + "_" + std::to_string(bucket_tokens);
}

WemmModel::WemmModel(const std::string &model_dir) : model_dir_(model_dir) {
  config_ = load_wemm_config(model_dir);
  SafetensorsLayout layout;
  std::string layout_error;
  if (!resolve_safetensors_layout(model_dir, &layout, &layout_error)) {
    throw std::runtime_error("WeMM weights layout: " + layout_error);
  }
  weights_path_ = model_dir + "/" + (layout.is_sharded ? layout.index_file : layout.shard_files.front());
  weights_ = SafetensorsFile::open_model_dir_readonly(model_dir);
  std::string source_error;
  source_ = WemmWeightSource::open(model_dir_, weights_, &source_error);
  if (!source_) throw std::runtime_error("WeMM weight source: " + source_error);
  embed_name_ = "model.language_model.embed_tokens.weight";

  auto expectShape = [&](const std::string &name, const std::vector<std::int64_t> &expected) {
    std::vector<std::int64_t> shape;
    std::string error;
    if (!source_->describe(name, nullptr, &shape, &error)) throw std::runtime_error(error);
    if (shape != expected) {
      throw std::runtime_error("tensor '" + name + "' has unexpected shape");
    }
  };
  auto expect2d = [&](const std::string &name, std::int64_t rows, std::int64_t cols) {
    expectShape(name, {rows, cols});
  };
  auto expect1d = [&](const std::string &name, std::int64_t cols) { expectShape(name, {cols}); };
  auto load = [&](const std::string &name) {
    std::vector<float> values;
    std::string error;
    if (!source_->to_float32(name, &values, &error)) throw std::runtime_error(error);
    return values;
  };

  const int H = config_.hidden_size;
  expect2d(embed_name_, config_.vocab_size, H);
  layers_.resize(static_cast<std::size_t>(config_.num_hidden_layers));
  const std::string prefix = "model.language_model.layers.";
  for (int i = 0; i < config_.num_hidden_layers; ++i) {
    const std::string lname = prefix + std::to_string(i) + ".";
    LayerWeights &w = layers_[static_cast<std::size_t>(i)];
    w.type = config_.layer_types[static_cast<std::size_t>(i)];
    expect1d(lname + "input_layernorm.weight", H);
    expect1d(lname + "post_attention_layernorm.weight", H);
    expect2d(lname + "mlp.gate_proj.weight", config_.intermediate_size, H);
    expect2d(lname + "mlp.up_proj.weight", config_.intermediate_size, H);
    expect2d(lname + "mlp.down_proj.weight", H, config_.intermediate_size);
    w.input_layernorm = load(lname + "input_layernorm.weight");
    w.post_attention_layernorm = load(lname + "post_attention_layernorm.weight");
    w.mlp_gate = load(lname + "mlp.gate_proj.weight");
    w.mlp_up = load(lname + "mlp.up_proj.weight");
    w.mlp_down = load(lname + "mlp.down_proj.weight");
    if (w.type == "linear_attention") {
      const int key_dim = config_.linear_num_key_heads * config_.linear_key_head_dim;
      const int value_dim = config_.linear_num_value_heads * config_.linear_value_head_dim;
      const int conv_dim = key_dim * 2 + value_dim;
      expect2d(lname + "linear_attn.in_proj_qkv.weight", conv_dim, H);
      expect2d(lname + "linear_attn.in_proj_z.weight", value_dim, H);
      expect2d(lname + "linear_attn.in_proj_b.weight", config_.linear_num_value_heads, H);
      expect2d(lname + "linear_attn.in_proj_a.weight", config_.linear_num_value_heads, H);
      expect2d(lname + "linear_attn.out_proj.weight", H, value_dim);
      expectShape(lname + "linear_attn.conv1d.weight", {conv_dim, 1, config_.linear_conv_kernel_dim});
      expect1d(lname + "linear_attn.A_log", config_.linear_num_value_heads);
      expect1d(lname + "linear_attn.dt_bias", config_.linear_num_value_heads);
      expect1d(lname + "linear_attn.norm.weight", config_.linear_value_head_dim);
      w.in_proj_qkv = load(lname + "linear_attn.in_proj_qkv.weight");
      w.in_proj_z = load(lname + "linear_attn.in_proj_z.weight");
      w.in_proj_b = load(lname + "linear_attn.in_proj_b.weight");
      w.in_proj_a = load(lname + "linear_attn.in_proj_a.weight");
      w.conv1d = load(lname + "linear_attn.conv1d.weight");
      w.a_log = load(lname + "linear_attn.A_log");
      w.dt_bias = load(lname + "linear_attn.dt_bias");
      w.gdn_norm = load(lname + "linear_attn.norm.weight");
      w.out_proj = load(lname + "linear_attn.out_proj.weight");
    } else {
      const int q_out = config_.num_attention_heads * config_.head_dim * 2;
      const int kv_out = config_.num_key_value_heads * config_.head_dim;
      expect2d(lname + "self_attn.q_proj.weight", q_out, H);
      expect2d(lname + "self_attn.k_proj.weight", kv_out, H);
      expect2d(lname + "self_attn.v_proj.weight", kv_out, H);
      expect2d(lname + "self_attn.o_proj.weight", H, config_.num_attention_heads * config_.head_dim);
      expect1d(lname + "self_attn.q_norm.weight", config_.head_dim);
      expect1d(lname + "self_attn.k_norm.weight", config_.head_dim);
      w.q_proj = load(lname + "self_attn.q_proj.weight");
      w.k_proj = load(lname + "self_attn.k_proj.weight");
      w.v_proj = load(lname + "self_attn.v_proj.weight");
      w.o_proj = load(lname + "self_attn.o_proj.weight");
      w.q_norm = load(lname + "self_attn.q_norm.weight");
      w.k_norm = load(lname + "self_attn.k_norm.weight");
    }
  }
  const std::string norm_name = "model.language_model.norm.weight";
  expect1d(norm_name, H);
  final_norm_weight_ = load(norm_name);
}

namespace {
void fill_pooling_outputs(const WemmConfig &config, WemmForwardTrace &trace) {
  const int H = config.hidden_size;
  trace.native_embedding = mrl_prefix_pool(trace.last_token_hidden.data(), H, config.output_dimension, 0);
  std::vector<int> dims = config.mrl_dimensions;
  std::sort(dims.begin(), dims.end());
  dims.erase(std::unique(dims.begin(), dims.end()), dims.end());
  if (std::find(dims.begin(), dims.end(), config.output_dimension) == dims.end()) {
    dims.push_back(config.output_dimension);
    std::sort(dims.begin(), dims.end());
  }
  trace.pooled.clear();
  for (const int dim : dims) {
    trace.pooled.emplace_back(dim, mrl_prefix_pool(trace.last_token_hidden.data(), H,
                                                   config.output_dimension, dim));
  }
}
}  // namespace

WemmChunkState::WemmChunkState(const WemmConfig &config, int reserved_positions) {
  const std::size_t layers = static_cast<std::size_t>(config.num_hidden_layers);
  gdn.resize(layers);
  attention.resize(layers);
  const int heads = config.linear_num_value_heads;
  const int key_dim = config.linear_num_key_heads * config.linear_key_head_dim;
  const int value_dim = config.linear_num_value_heads * config.linear_value_head_dim;
  const int conv_dim = key_dim * 2 + value_dim;
  const int history = config.linear_conv_kernel_dim - 1;
  const int kv_heads = config.num_key_value_heads;
  const int head_dim = config.head_dim;
  const int capacity = std::max(0, reserved_positions);
  for (std::size_t li = 0; li < layers; ++li) {
    if (config.layer_types[li] == "linear_attention") {
      gdn[li].conv_state.assign(static_cast<std::size_t>(conv_dim) * history, 0.0f);
      gdn[li].recurrent_state.assign(static_cast<std::size_t>(heads) * config.linear_key_head_dim *
                                         config.linear_value_head_dim,
                                     0.0f);
    } else {
      attention[li].capacity = capacity;
      attention[li].key_cache.assign(static_cast<std::size_t>(kv_heads) * head_dim * capacity, 0.0f);
      attention[li].value_cache.assign(static_cast<std::size_t>(kv_heads) * capacity * head_dim, 0.0f);
    }
  }
}

void WemmChunkState::reset() {
  position = 0;
  for (GdnLayerState &state : gdn) {
    std::fill(state.conv_state.begin(), state.conv_state.end(), 0.0f);
    std::fill(state.recurrent_state.begin(), state.recurrent_state.end(), 0.0f);
  }
  for (AttentionLayerState &state : attention) {
    std::fill(state.key_cache.begin(), state.key_cache.end(), 0.0f);
    std::fill(state.value_cache.begin(), state.value_cache.end(), 0.0f);
    state.cached_tokens = 0;
  }
}

void WemmModel::run_gdn_layer(const LayerWeights &w, const std::vector<float> &normed, int seq_len,
                              std::vector<float> &mixer) const {
  WemmChunkState::GdnLayerState state;
  const int key_dim = config_.linear_num_key_heads * config_.linear_key_head_dim;
  const int value_dim = config_.linear_num_value_heads * config_.linear_value_head_dim;
  state.conv_state.assign(static_cast<std::size_t>(key_dim * 2 + value_dim) *
                              (config_.linear_conv_kernel_dim - 1),
                          0.0f);
  state.recurrent_state.assign(static_cast<std::size_t>(config_.linear_num_value_heads) *
                                   config_.linear_key_head_dim * config_.linear_value_head_dim,
                               0.0f);
  run_gdn_chunk(w, normed, seq_len, state, mixer);
}

void WemmModel::run_gdn_chunk(const LayerWeights &w, const std::vector<float> &normed, int seq_len,
                              WemmChunkState::GdnLayerState &state,
                              std::vector<float> &mixer) const {
  const int H = config_.hidden_size;
  const int heads = config_.linear_num_value_heads;
  const int key_dim = config_.linear_num_key_heads * config_.linear_key_head_dim;
  const int value_dim = config_.linear_num_value_heads * config_.linear_value_head_dim;
  const int conv_dim = key_dim * 2 + value_dim;

  std::vector<float> qkv, z, b, a;
  linear_forward(normed.data(), w.in_proj_qkv.data(), nullptr, seq_len, H, conv_dim, qkv);
  linear_forward(normed.data(), w.in_proj_z.data(), nullptr, seq_len, H, value_dim, z);
  linear_forward(normed.data(), w.in_proj_b.data(), nullptr, seq_len, H, heads, b);
  linear_forward(normed.data(), w.in_proj_a.data(), nullptr, seq_len, H, heads, a);

  std::vector<float> mixed;
  causal_conv1d_silu_stateful(qkv.data(), w.conv1d.data(), seq_len, conv_dim,
                              config_.linear_conv_kernel_dim, state.conv_state.data(), mixed);

  const int key_heads = config_.linear_num_key_heads;
  const int key_head_dim = config_.linear_key_head_dim;
  const int value_head_dim = config_.linear_value_head_dim;
  std::vector<float> q(static_cast<std::size_t>(seq_len) * heads * key_head_dim);
  std::vector<float> k(static_cast<std::size_t>(seq_len) * heads * key_head_dim);
  std::vector<float> v(static_cast<std::size_t>(seq_len) * heads * value_head_dim);
  for (int t = 0; t < seq_len; ++t) {
    const float *row = mixed.data() + static_cast<std::size_t>(t) * conv_dim;
    for (int h = 0; h < heads; ++h) {
      const int kh = h * key_heads / heads;
      std::copy(row + static_cast<std::size_t>(kh) * key_head_dim,
                row + static_cast<std::size_t>(kh + 1) * key_head_dim,
                q.begin() + (static_cast<std::size_t>(t) * heads + h) * key_head_dim);
      std::copy(row + key_dim + static_cast<std::size_t>(kh) * key_head_dim,
                row + key_dim + static_cast<std::size_t>(kh + 1) * key_head_dim,
                k.begin() + (static_cast<std::size_t>(t) * heads + h) * key_head_dim);
      std::copy(row + 2 * key_dim + static_cast<std::size_t>(h) * value_head_dim,
                row + 2 * key_dim + static_cast<std::size_t>(h + 1) * value_head_dim,
                v.begin() + (static_cast<std::size_t>(t) * heads + h) * value_head_dim);
    }
  }
  std::vector<float> beta(static_cast<std::size_t>(seq_len) * heads);
  std::vector<float> g(static_cast<std::size_t>(seq_len) * heads);
  for (int t = 0; t < seq_len; ++t) {
    for (int h = 0; h < heads; ++h) {
      const std::size_t idx = static_cast<std::size_t>(t) * heads + h;
      beta[idx] = sigmoid(b[idx]);
      const float log_decay = -std::exp(w.a_log[static_cast<std::size_t>(h)]) *
                              softplus(a[idx] + w.dt_bias[static_cast<std::size_t>(h)]);
      g[idx] = log_decay;
    }
  }
  std::vector<float> core;
  gated_delta_recurrence_stateful(q.data(), k.data(), v.data(), g.data(), beta.data(), seq_len,
                                  heads, key_head_dim, value_head_dim,
                                  state.recurrent_state.data(), core);

  // Qwen3_5RMSNormGated over each head's value_head_dim: plain weight, then SiLU(z).
  const int rows = seq_len * heads;
  std::vector<float> gated;
  rmsnorm_rows(core.data(), w.gdn_norm.data(), rows, value_head_dim, config_.rms_norm_eps, false, gated);
  for (std::size_t i = 0; i < gated.size(); ++i) gated[i] *= silu(z[i]);

  linear_forward(gated.data(), w.out_proj.data(), nullptr, seq_len, value_dim, H, mixer);
}

void WemmModel::project_attention(const LayerWeights &w, const std::vector<float> &normed,
                                 int seq_len, const std::vector<float> &cos_table,
                                 const std::vector<float> &sin_table,
                                 std::vector<float> &query_normed, std::vector<float> &key_normed,
                                 std::vector<float> &value_raw, std::vector<float> &gate) const {
  const int H = config_.hidden_size;
  const int q_heads = config_.num_attention_heads;
  const int kv_heads = config_.num_key_value_heads;
  const int head_dim = config_.head_dim;
  const int q_stride = q_heads * head_dim;
  const int kv_stride = kv_heads * head_dim;

  std::vector<float> qg, key_raw;
  linear_forward(normed.data(), w.q_proj.data(), nullptr, seq_len, H, q_stride * 2, qg);
  linear_forward(normed.data(), w.k_proj.data(), nullptr, seq_len, H, kv_stride, key_raw);
  linear_forward(normed.data(), w.v_proj.data(), nullptr, seq_len, H, kv_stride, value_raw);

  std::vector<float> query(static_cast<std::size_t>(seq_len) * q_stride);
  gate.assign(static_cast<std::size_t>(seq_len) * q_stride, 0.0f);
  for (int t = 0; t < seq_len; ++t) {
    const float *row = qg.data() + static_cast<std::size_t>(t) * q_stride * 2;
    for (int h = 0; h < q_heads; ++h) {
      std::copy(row + h * head_dim * 2, row + h * head_dim * 2 + head_dim,
                query.begin() + static_cast<std::size_t>(t) * q_stride + h * head_dim);
      std::copy(row + h * head_dim * 2 + head_dim, row + h * head_dim * 2 + head_dim * 2,
                gate.begin() + static_cast<std::size_t>(t) * q_stride + h * head_dim);
    }
  }
  rmsnorm_rows(query.data(), w.q_norm.data(), seq_len * q_heads, head_dim, config_.rms_norm_eps, true,
               query_normed);
  rmsnorm_rows(key_raw.data(), w.k_norm.data(), seq_len * kv_heads, head_dim, config_.rms_norm_eps, true,
               key_normed);
  apply_partial_rope(query_normed.data(), cos_table.data(), sin_table.data(), seq_len, q_heads, head_dim,
                     config_.rotary_dim);
  apply_partial_rope(key_normed.data(), cos_table.data(), sin_table.data(), seq_len, kv_heads, head_dim,
                     config_.rotary_dim);
}

void WemmModel::run_attention_layer(const LayerWeights &w, const std::vector<float> &normed,
                                    int seq_len, const std::vector<float> &cos_table,
                                    const std::vector<float> &sin_table,
                                    std::vector<float> &mixer) const {
  const int H = config_.hidden_size;
  const int q_heads = config_.num_attention_heads;
  const int kv_heads = config_.num_key_value_heads;
  const int head_dim = config_.head_dim;
  const int q_stride = q_heads * head_dim;
  std::vector<float> query_normed, key_normed, value_raw, gate, attn_out;
  project_attention(w, normed, seq_len, cos_table, sin_table, query_normed, key_normed, value_raw, gate);
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  full_attention_gated(query_normed.data(), key_normed.data(), value_raw.data(), gate.data(), seq_len,
                       q_heads, kv_heads, head_dim, scale, attn_out);
  linear_forward(attn_out.data(), w.o_proj.data(), nullptr, seq_len, q_stride, H, mixer);
}

void WemmModel::run_attention_chunk(const LayerWeights &w, const std::vector<float> &normed,
                                    int seq_len, const std::vector<float> &cos_table,
                                    const std::vector<float> &sin_table, int past_length,
                                    WemmChunkState::AttentionLayerState &state,
                                    std::vector<float> &mixer) const {
  const int H = config_.hidden_size;
  const int q_heads = config_.num_attention_heads;
  const int kv_heads = config_.num_key_value_heads;
  const int head_dim = config_.head_dim;
  const int q_stride = q_heads * head_dim;
  std::vector<float> query_normed, key_normed, value_raw, gate, attn_out;
  project_attention(w, normed, seq_len, cos_table, sin_table, query_normed, key_normed, value_raw, gate);
  const int required = past_length + seq_len;
  if (required > state.capacity) throw std::runtime_error("attention KV cache capacity exceeded");
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  full_attention_gated_cache(query_normed.data(), key_normed.data(), value_raw.data(), gate.data(),
                             seq_len, q_heads, kv_heads, head_dim, scale, past_length, state.capacity,
                             state.key_cache.data(), state.value_cache.data(), attn_out);
  state.cached_tokens = required;
  linear_forward(attn_out.data(), w.o_proj.data(), nullptr, seq_len, q_stride, H, mixer);
}

void WemmModel::run_mlp(const LayerWeights &w, const std::vector<float> &post_normed, int seq_len,
                        std::vector<float> &mlp_out) const {
  const int H = config_.hidden_size;
  const int I = config_.intermediate_size;
  std::vector<float> gate, up;
  linear_forward(post_normed.data(), w.mlp_gate.data(), nullptr, seq_len, H, I, gate);
  linear_forward(post_normed.data(), w.mlp_up.data(), nullptr, seq_len, H, I, up);
  for (std::size_t i = 0; i < gate.size(); ++i) gate[i] = silu(gate[i]) * up[i];
  linear_forward(gate.data(), w.mlp_down.data(), nullptr, seq_len, I, H, mlp_out);
}

void WemmModel::forward(const std::vector<int> &input_ids, WemmForwardTrace &trace) const {
  const int L = static_cast<int>(input_ids.size());
  if (L <= 0) throw std::runtime_error("empty token sequence");
  if (L > config_.max_tokens) throw std::runtime_error("input exceeds model max_tokens");
  for (const int id : input_ids) {
    if (id < 0 || id >= config_.vocab_size) throw std::runtime_error("token id out of vocabulary range");
  }
  if (input_ids.back() != config_.embedding_token_id) {
    throw std::runtime_error("final valid token must be <embedding> (id " +
                             std::to_string(config_.embedding_token_id) + ")");
  }
  const int H = config_.hidden_size;
  trace = WemmForwardTrace{};
  trace.seq_len = L;
  trace.input_ids = input_ids;
  trace.layers.resize(static_cast<std::size_t>(config_.num_hidden_layers));

  // Token embedding via mmap row lookup (BF16 -> FP32 widening per row).
  std::vector<float> hidden(static_cast<std::size_t>(L) * H);
  for (int t = 0; t < L; ++t) {
    std::vector<float> row;
    std::string row_error;
    if (!source_->row_to_float32(embed_name_, input_ids[t], &row, &row_error)) {
      throw std::runtime_error(row_error);
    }
    std::copy(row.begin(), row.end(), hidden.begin() + static_cast<std::size_t>(t) * H);
  }
  trace.token_embeddings = hidden;

  std::vector<float> cos_table, sin_table;
  make_rope_tables(0, L, cos_table, sin_table);

  std::vector<float> normed, mixer, post_mix, post_normed, mlp_out;
  for (int li = 0; li < config_.num_hidden_layers; ++li) {
    const LayerWeights &w = layers_[static_cast<std::size_t>(li)];
    WemmLayerTrace &lt = trace.layers[static_cast<std::size_t>(li)];
    lt.type = w.type;
    lt.input = hidden;
    rmsnorm_rows(hidden.data(), w.input_layernorm.data(), L, H, config_.rms_norm_eps, true, normed);
    if (w.type == "linear_attention") {
      run_gdn_layer(w, normed, L, mixer);
    } else {
      run_attention_layer(w, normed, L, cos_table, sin_table, mixer);
    }
    lt.mixer = mixer;
    post_mix.resize(hidden.size());
    for (std::size_t i = 0; i < hidden.size(); ++i) post_mix[i] = hidden[i] + mixer[i];
    rmsnorm_rows(post_mix.data(), w.post_attention_layernorm.data(), L, H, config_.rms_norm_eps, true,
                 post_normed);
    run_mlp(w, post_normed, L, mlp_out);
    hidden.resize(post_mix.size());
    for (std::size_t i = 0; i < hidden.size(); ++i) hidden[i] = post_mix[i] + mlp_out[i];
    lt.output = hidden;
  }

  rmsnorm_rows(hidden.data(), final_norm_weight_.data(), L, H, config_.rms_norm_eps, true, trace.final_norm);
  trace.last_token_hidden.assign(trace.final_norm.end() - H, trace.final_norm.end());
  fill_pooling_outputs(config_, trace);
}

void WemmModel::make_rope_tables(int start_position, int length, std::vector<float> &cos_table,
                                 std::vector<float> &sin_table) const {
  const int rotary_dim = config_.rotary_dim;
  const int half = rotary_dim / 2;
  std::vector<float> inv_freq(static_cast<std::size_t>(half));
  for (int i = 0; i < half; ++i) {
    const double exponent = static_cast<double>(2 * i) / static_cast<double>(rotary_dim);
    inv_freq[static_cast<std::size_t>(i)] =
        static_cast<float>(1.0 / std::pow(static_cast<double>(config_.rope_theta), exponent));
  }
  cos_table.resize(static_cast<std::size_t>(length) * rotary_dim);
  sin_table.resize(static_cast<std::size_t>(length) * rotary_dim);
  for (int t = 0; t < length; ++t) {
    const int position = start_position + t;
    for (int i = 0; i < half; ++i) {
      const float freq = static_cast<float>(position) * inv_freq[static_cast<std::size_t>(i)];
      const float c = std::cos(freq);
      const float s = std::sin(freq);
      cos_table[static_cast<std::size_t>(t) * rotary_dim + i] = c;
      cos_table[static_cast<std::size_t>(t) * rotary_dim + half + i] = c;
      sin_table[static_cast<std::size_t>(t) * rotary_dim + i] = s;
      sin_table[static_cast<std::size_t>(t) * rotary_dim + half + i] = s;
    }
  }
}

void WemmModel::process_chunk(const std::vector<int> &chunk_ids, WemmChunkState &state,
                              std::vector<float> &chunk_final_norm, WemmForwardTrace *trace,
                              bool capture_hidden_states) const {
  const int C = static_cast<int>(chunk_ids.size());
  const int H = config_.hidden_size;
  const int start_position = state.position;
  const bool capture = trace != nullptr && capture_hidden_states;
  std::vector<float> hidden(static_cast<std::size_t>(C) * H);
  for (int t = 0; t < C; ++t) {
    std::vector<float> row;
    std::string row_error;
    if (!source_->row_to_float32(embed_name_, chunk_ids[static_cast<std::size_t>(t)], &row, &row_error)) {
      throw std::runtime_error(row_error);
    }
    std::copy(row.begin(), row.end(), hidden.begin() + static_cast<std::size_t>(t) * H);
  }
  if (capture) trace->token_embeddings.insert(trace->token_embeddings.end(), hidden.begin(), hidden.end());

  std::vector<float> cos_table, sin_table;
  make_rope_tables(start_position, C, cos_table, sin_table);

  std::vector<float> normed, mixer, post_mix, post_normed, mlp_out;
  for (int li = 0; li < config_.num_hidden_layers; ++li) {
    const LayerWeights &w = layers_[static_cast<std::size_t>(li)];
    WemmLayerTrace *lt = capture ? &trace->layers[static_cast<std::size_t>(li)] : nullptr;
    if (lt != nullptr) {
      lt->type = w.type;
      lt->input.insert(lt->input.end(), hidden.begin(), hidden.end());
    }
    rmsnorm_rows(hidden.data(), w.input_layernorm.data(), C, H, config_.rms_norm_eps, true, normed);
    if (w.type == "linear_attention") {
      run_gdn_chunk(w, normed, C, state.gdn[static_cast<std::size_t>(li)], mixer);
    } else {
      run_attention_chunk(w, normed, C, cos_table, sin_table, start_position,
                          state.attention[static_cast<std::size_t>(li)], mixer);
    }
    if (lt != nullptr) lt->mixer.insert(lt->mixer.end(), mixer.begin(), mixer.end());
    post_mix.resize(hidden.size());
    for (std::size_t i = 0; i < hidden.size(); ++i) post_mix[i] = hidden[i] + mixer[i];
    rmsnorm_rows(post_mix.data(), w.post_attention_layernorm.data(), C, H, config_.rms_norm_eps, true,
                 post_normed);
    run_mlp(w, post_normed, C, mlp_out);
    hidden.resize(post_mix.size());
    for (std::size_t i = 0; i < hidden.size(); ++i) hidden[i] = post_mix[i] + mlp_out[i];
    if (lt != nullptr) lt->output.insert(lt->output.end(), hidden.begin(), hidden.end());
  }
  rmsnorm_rows(hidden.data(), final_norm_weight_.data(), C, H, config_.rms_norm_eps, true,
               chunk_final_norm);
  state.position = start_position + C;
  if (capture) trace->final_norm.insert(trace->final_norm.end(), chunk_final_norm.begin(), chunk_final_norm.end());
  if (trace != nullptr) {
    trace->chunk_end_positions.push_back(state.position);
    trace->chunk_end_hidden.emplace_back(chunk_final_norm.end() - H, chunk_final_norm.end());
  }
}

void WemmModel::forward_chunked(const std::vector<int> &input_ids, int chunk_size,
                                WemmForwardTrace &trace, bool capture_hidden_states) const {
  const int L = static_cast<int>(input_ids.size());
  if (L <= 0) throw std::runtime_error("empty token sequence");
  if (L > config_.max_tokens) throw std::runtime_error("input exceeds model max_tokens");
  if (chunk_size <= 0) throw std::runtime_error("chunk size must be positive");
  for (const int id : input_ids) {
    if (id < 0 || id >= config_.vocab_size) throw std::runtime_error("token id out of vocabulary range");
  }
  if (input_ids.back() != config_.embedding_token_id) {
    throw std::runtime_error("final valid token must be <embedding> (id " +
                             std::to_string(config_.embedding_token_id) + ")");
  }
  const int H = config_.hidden_size;
  trace = WemmForwardTrace{};
  trace.seq_len = L;
  trace.input_ids = input_ids;
  if (capture_hidden_states) {
    const std::size_t total = static_cast<std::size_t>(L) * H;
    trace.token_embeddings.reserve(total);
    trace.final_norm.reserve(total);
    trace.layers.resize(static_cast<std::size_t>(config_.num_hidden_layers));
    for (WemmLayerTrace &lt : trace.layers) {
      lt.input.reserve(total);
      lt.mixer.reserve(total);
      lt.output.reserve(total);
    }
  }
  WemmChunkState state(config_, L);
  state.reset();
  std::vector<float> chunk_final_norm;
  for (int offset = 0; offset < L; offset += chunk_size) {
    const int end = std::min(L, offset + chunk_size);
    std::vector<int> chunk(input_ids.begin() + offset, input_ids.begin() + end);
    process_chunk(chunk, state, chunk_final_norm, &trace, capture_hidden_states);
  }
  trace.last_token_hidden.assign(chunk_final_norm.end() - H, chunk_final_norm.end());
  fill_pooling_outputs(config_, trace);
}

}  // namespace ghostane
