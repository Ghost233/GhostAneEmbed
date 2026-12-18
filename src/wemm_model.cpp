#include "wemm_model.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <utility>

#include "json_dom.h"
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

}  // namespace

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
  require(cfg.architectures.find("WeMMEmbeddingOmniModel") != std::string::npos ||
              cfg.architectures.find("WeMMOmniEmbedding") != std::string::npos,
          "unsupported architectures [" + cfg.architectures + "] (expected WeMMEmbeddingOmniModel)");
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
  cfg.embedding_token_id = root.at("embedding_token_id").as_int();
  cfg.output_dimension = root.at("embedding_dimension").as_int();
  cfg.mrl_dimensions = read_int_array(root.at("matryoshka_dimensions"), "matryoshka_dimensions");
  const Json &inference = root.at("embedding_inference");
  cfg.pooling_normalization = inference.at("pooling_normalization").as_string();
  cfg.max_tokens = inference.at("max_tokens").as_int();

  require(cfg.hidden_size == 1024, "hidden_size " + std::to_string(cfg.hidden_size) + " != 1024");
  require(cfg.num_hidden_layers == 24, "num_hidden_layers " + std::to_string(cfg.num_hidden_layers) + " != 24");
  require(static_cast<int>(cfg.layer_types.size()) == cfg.num_hidden_layers, "layer_types length mismatch");
  for (const std::string &type : cfg.layer_types) {
    require(type == "linear_attention" || type == "full_attention", "unsupported layer type " + type);
  }
  require(cfg.linear_layers() == 18 && cfg.full_attention_layers() == 6,
          "expected 18 linear_attention + 6 full_attention layers, got " +
              std::to_string(cfg.linear_layers()) + "+" + std::to_string(cfg.full_attention_layers()));
  require(cfg.num_attention_heads == 8 && cfg.num_key_value_heads == 2 && cfg.head_dim == 256,
          "unsupported full-attention geometry");
  require(cfg.linear_num_key_heads == 16 && cfg.linear_num_value_heads == 16 &&
              cfg.linear_key_head_dim == 128 && cfg.linear_value_head_dim == 128 &&
              cfg.linear_conv_kernel_dim == 4,
          "unsupported GDN geometry");
  require(cfg.hidden_act == "silu", "unsupported hidden_act " + cfg.hidden_act);
  require(cfg.attn_output_gate, "attn_output_gate must be true");
  require(!cfg.attention_bias, "attention_bias must be false");
  require(cfg.pooling_normalization == "bf16_prefix",
          "unsupported pooling_normalization " + cfg.pooling_normalization + " (expected bf16_prefix)");
  require(cfg.embedding_token_id >= 0 && cfg.embedding_token_id < cfg.vocab_size,
          "embedding_token_id out of range");
  require(cfg.output_dimension > 0 && cfg.output_dimension <= cfg.hidden_size, "invalid embedding_dimension");
  require(!cfg.mrl_dimensions.empty(), "matryoshka_dimensions must not be empty");
  for (const int dim : cfg.mrl_dimensions) {
    require(dim > 0 && dim <= cfg.output_dimension, "MRL dimension out of range");
  }
  require(cfg.max_tokens > 0, "max_tokens must be positive");
  return cfg;
}

WemmModel::WemmModel(const std::string &model_dir) : model_dir_(model_dir) {
  config_ = load_wemm_config(model_dir);
  weights_path_ = model_dir + "/model.safetensors";
  weights_ = SafetensorsFile::open_readonly(weights_path_);
  embed_name_ = "model.language_model.embed_tokens.weight";

  auto expect2d = [&](const std::string &name, std::int64_t rows, std::int64_t cols) {
    const SafetensorInfo &info = weights_.info(name);
    if (info.shape.size() != 2 || info.shape[0] != rows || info.shape[1] != cols) {
      throw std::runtime_error("tensor '" + name + "' has unexpected shape");
    }
  };
  auto expect1d = [&](const std::string &name, std::int64_t cols) {
    const SafetensorInfo &info = weights_.info(name);
    if (info.shape.size() != 1 || info.shape[0] != cols) {
      throw std::runtime_error("tensor '" + name + "' has unexpected shape");
    }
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
    w.input_layernorm = weights_.to_float32(lname + "input_layernorm.weight");
    w.post_attention_layernorm = weights_.to_float32(lname + "post_attention_layernorm.weight");
    w.mlp_gate = weights_.to_float32(lname + "mlp.gate_proj.weight");
    w.mlp_up = weights_.to_float32(lname + "mlp.up_proj.weight");
    w.mlp_down = weights_.to_float32(lname + "mlp.down_proj.weight");
    if (w.type == "linear_attention") {
      const int key_dim = config_.linear_num_key_heads * config_.linear_key_head_dim;
      const int value_dim = config_.linear_num_value_heads * config_.linear_value_head_dim;
      const int conv_dim = key_dim * 2 + value_dim;
      expect2d(lname + "linear_attn.in_proj_qkv.weight", conv_dim, H);
      expect2d(lname + "linear_attn.in_proj_z.weight", value_dim, H);
      expect2d(lname + "linear_attn.in_proj_b.weight", config_.linear_num_value_heads, H);
      expect2d(lname + "linear_attn.in_proj_a.weight", config_.linear_num_value_heads, H);
      expect2d(lname + "linear_attn.out_proj.weight", H, value_dim);
      const SafetensorInfo &conv = weights_.info(lname + "linear_attn.conv1d.weight");
      if (conv.shape.size() != 3 || conv.shape[0] != conv_dim || conv.shape[1] != 1 ||
          conv.shape[2] != config_.linear_conv_kernel_dim) {
        throw std::runtime_error("tensor '" + lname + "linear_attn.conv1d.weight' has unexpected shape");
      }
      expect1d(lname + "linear_attn.A_log", config_.linear_num_value_heads);
      expect1d(lname + "linear_attn.dt_bias", config_.linear_num_value_heads);
      expect1d(lname + "linear_attn.norm.weight", config_.linear_value_head_dim);
      w.in_proj_qkv = weights_.to_float32(lname + "linear_attn.in_proj_qkv.weight");
      w.in_proj_z = weights_.to_float32(lname + "linear_attn.in_proj_z.weight");
      w.in_proj_b = weights_.to_float32(lname + "linear_attn.in_proj_b.weight");
      w.in_proj_a = weights_.to_float32(lname + "linear_attn.in_proj_a.weight");
      w.conv1d = weights_.to_float32(lname + "linear_attn.conv1d.weight");
      w.a_log = weights_.to_float32(lname + "linear_attn.A_log");
      w.dt_bias = weights_.to_float32(lname + "linear_attn.dt_bias");
      w.gdn_norm = weights_.to_float32(lname + "linear_attn.norm.weight");
      w.out_proj = weights_.to_float32(lname + "linear_attn.out_proj.weight");
    } else {
      const int q_out = config_.num_attention_heads * config_.head_dim * 2;
      const int kv_out = config_.num_key_value_heads * config_.head_dim;
      expect2d(lname + "self_attn.q_proj.weight", q_out, H);
      expect2d(lname + "self_attn.k_proj.weight", kv_out, H);
      expect2d(lname + "self_attn.v_proj.weight", kv_out, H);
      expect2d(lname + "self_attn.o_proj.weight", H, config_.num_attention_heads * config_.head_dim);
      expect1d(lname + "self_attn.q_norm.weight", config_.head_dim);
      expect1d(lname + "self_attn.k_norm.weight", config_.head_dim);
      w.q_proj = weights_.to_float32(lname + "self_attn.q_proj.weight");
      w.k_proj = weights_.to_float32(lname + "self_attn.k_proj.weight");
      w.v_proj = weights_.to_float32(lname + "self_attn.v_proj.weight");
      w.o_proj = weights_.to_float32(lname + "self_attn.o_proj.weight");
      w.q_norm = weights_.to_float32(lname + "self_attn.q_norm.weight");
      w.k_norm = weights_.to_float32(lname + "self_attn.k_norm.weight");
    }
  }
  const std::string norm_name = "model.language_model.norm.weight";
  expect1d(norm_name, H);
  final_norm_weight_ = weights_.to_float32(norm_name);
}

void WemmModel::run_gdn_layer(const LayerWeights &w, const std::vector<float> &normed, int seq_len,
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
  causal_conv1d_silu(qkv.data(), w.conv1d.data(), seq_len, conv_dim, config_.linear_conv_kernel_dim, mixed);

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
  gated_delta_recurrence(q.data(), k.data(), v.data(), g.data(), beta.data(), seq_len, heads,
                         key_head_dim, value_head_dim, core);

  // Qwen3_5RMSNormGated over each head's value_head_dim: plain weight, then SiLU(z).
  const int rows = seq_len * heads;
  std::vector<float> gated;
  rmsnorm_rows(core.data(), w.gdn_norm.data(), rows, value_head_dim, config_.rms_norm_eps, false, gated);
  for (std::size_t i = 0; i < gated.size(); ++i) gated[i] *= silu(z[i]);

  linear_forward(gated.data(), w.out_proj.data(), nullptr, seq_len, value_dim, H, mixer);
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
  const int kv_stride = kv_heads * head_dim;

  std::vector<float> qg, key_raw, value_raw;
  linear_forward(normed.data(), w.q_proj.data(), nullptr, seq_len, H, q_stride * 2, qg);
  linear_forward(normed.data(), w.k_proj.data(), nullptr, seq_len, H, kv_stride, key_raw);
  linear_forward(normed.data(), w.v_proj.data(), nullptr, seq_len, H, kv_stride, value_raw);

  std::vector<float> query(static_cast<std::size_t>(seq_len) * q_stride);
  std::vector<float> gate(static_cast<std::size_t>(seq_len) * q_stride);
  for (int t = 0; t < seq_len; ++t) {
    const float *row = qg.data() + static_cast<std::size_t>(t) * q_stride * 2;
    for (int h = 0; h < q_heads; ++h) {
      std::copy(row + h * head_dim * 2, row + h * head_dim * 2 + head_dim,
                query.begin() + static_cast<std::size_t>(t) * q_stride + h * head_dim);
      std::copy(row + h * head_dim * 2 + head_dim, row + h * head_dim * 2 + head_dim * 2,
                gate.begin() + static_cast<std::size_t>(t) * q_stride + h * head_dim);
    }
  }
  std::vector<float> query_normed, key_normed;
  rmsnorm_rows(query.data(), w.q_norm.data(), seq_len * q_heads, head_dim, config_.rms_norm_eps, true,
               query_normed);
  rmsnorm_rows(key_raw.data(), w.k_norm.data(), seq_len * kv_heads, head_dim, config_.rms_norm_eps, true,
               key_normed);
  apply_partial_rope(query_normed.data(), cos_table.data(), sin_table.data(), seq_len, q_heads, head_dim,
                     config_.rotary_dim);
  apply_partial_rope(key_normed.data(), cos_table.data(), sin_table.data(), seq_len, kv_heads, head_dim,
                     config_.rotary_dim);
  std::vector<float> attn_out;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  full_attention_gated(query_normed.data(), key_normed.data(), value_raw.data(), gate.data(), seq_len,
                       q_heads, kv_heads, head_dim, scale, attn_out);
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
    const std::vector<float> row = weights_.row_to_float32(embed_name_, input_ids[t]);
    std::copy(row.begin(), row.end(), hidden.begin() + static_cast<std::size_t>(t) * H);
  }
  trace.token_embeddings = hidden;

  // Rotary tables for positions 0..L-1 on the partial rotary dims.
  const int rotary_dim = config_.rotary_dim;
  const int half = rotary_dim / 2;
  std::vector<float> inv_freq(static_cast<std::size_t>(half));
  for (int i = 0; i < half; ++i) {
    const double exponent = static_cast<double>(2 * i) / static_cast<double>(rotary_dim);
    inv_freq[static_cast<std::size_t>(i)] = static_cast<float>(1.0 / std::pow(static_cast<double>(config_.rope_theta), exponent));
  }
  std::vector<float> cos_table(static_cast<std::size_t>(L) * rotary_dim);
  std::vector<float> sin_table(static_cast<std::size_t>(L) * rotary_dim);
  for (int t = 0; t < L; ++t) {
    for (int i = 0; i < half; ++i) {
      const float freq = static_cast<float>(t) * inv_freq[static_cast<std::size_t>(i)];
      const float c = std::cos(freq);
      const float s = std::sin(freq);
      cos_table[static_cast<std::size_t>(t) * rotary_dim + i] = c;
      cos_table[static_cast<std::size_t>(t) * rotary_dim + half + i] = c;
      sin_table[static_cast<std::size_t>(t) * rotary_dim + i] = s;
      sin_table[static_cast<std::size_t>(t) * rotary_dim + half + i] = s;
    }
  }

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
  trace.native_embedding = mrl_prefix_pool(trace.last_token_hidden.data(), H, config_.output_dimension, 0);
  std::vector<int> dims = config_.mrl_dimensions;
  std::sort(dims.begin(), dims.end());
  dims.erase(std::unique(dims.begin(), dims.end()), dims.end());
  if (std::find(dims.begin(), dims.end(), config_.output_dimension) == dims.end()) {
    dims.push_back(config_.output_dimension);
    std::sort(dims.begin(), dims.end());
  }
  trace.pooled.clear();
  for (const int dim : dims) {
    trace.pooled.emplace_back(dim, mrl_prefix_pool(trace.last_token_hidden.data(), H, config_.output_dimension, dim));
  }
}

}  // namespace ghostane
