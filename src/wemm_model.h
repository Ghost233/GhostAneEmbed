#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "wemm_weights.h"
#include "wemm_mlx_source.h"
#include "wemm_video.h"

namespace ghostane {

// Validated subset of the checkpoint config.json used by the WeMM text tower.
struct WemmConfig {
  int hidden_size = 0;
  int num_hidden_layers = 0;
  int num_attention_heads = 0;
  int num_key_value_heads = 0;
  int head_dim = 0;
  int linear_num_key_heads = 0;
  int linear_num_value_heads = 0;
  int linear_key_head_dim = 0;
  int linear_value_head_dim = 0;
  int linear_conv_kernel_dim = 0;
  int intermediate_size = 0;
  float rms_norm_eps = 1e-6f;
  float rope_theta = 1e7f;
  int rotary_dim = 0;
  int vocab_size = 0;
  int embedding_token_id = -1;
  int output_dimension = 0;
  std::vector<int> mrl_dimensions;
  std::string pooling_normalization;
  std::string pooling_type;
  std::vector<std::string> layer_types;
  int max_tokens = 0;
  int max_frames = 64;  // embedding_inference.max_frames (video frames sampled at 1 fps)
  // T54h: video sampling/preprocessing/prompt rules for this checkpoint family.
  // Omni 0.9B keeps its embedding_inference rules; non-audio WeMM-Embedding VL
  // checkpoints use the official qwen-vl-utils + Qwen3VLProcessor video rules.
  WemmVideoRules video_rules;
  bool attention_bias = false;
  bool attn_output_gate = false;
  bool tie_word_embeddings = false;
  std::string hidden_act;
  std::string architectures;
  bool has_audio = true;
  int linear_layers() const;
  int full_attention_layers() const;
};

// Returns true when config.json identifies a non-audio WeMM-Embedding VL
// checkpoint (Qwen3_5ForConditionalGeneration + auto_map referencing WeMMEmbedding).
bool is_wemm_vl_config_json(const std::string &config_json_path);

// Reads the <embedding> special token id from model_dir/tokenizer.json added_tokens.
bool read_wemm_embedding_token_id_from_tokenizer(const std::string &model_dir, int *out_id,
                                                 std::string *error);

// Parses config.json from model_dir and validates it describes a supported
// WeMM-Embedding-Omni or non-audio WeMM-Embedding VL text tower.
// Throws std::runtime_error on mismatch.
WemmConfig load_wemm_config(const std::string &model_dir);

// Validates WeMM text-trunk geometry invariants (0.9B/2B/3B/4B/5B/9B and
// compatible Qwen3.5 hybrid configs), layer pattern, native pooling contract and
// MRL/embedding limits. Used both by safetensors config.json and GGUF import.
bool validate_wemm_config(const WemmConfig &config, std::string *error);

// Canonical serving model ID derived from validated config. Preserves
// "wemm-embedding-omni-0.9b" for Omni 0.9B, maps Omni 3B/5B/9B distinctly, and
// maps non-audio VL checkpoints (!has_audio) to "wemm-embedding-2b/4b/9b".
std::string wemm_model_name(const WemmConfig &config);

// Canonical metadata function_name. Preserves "wemm_ane_24l_64" for 0.9B.
std::string wemm_function_name(const WemmConfig &config, int bucket_tokens);

struct WemmLayerTrace {
  std::string type;  // "linear_attention" or "full_attention"
  std::vector<float> input;   // [L, hidden]
  std::vector<float> mixer;   // [L, hidden] (output of linear_attn/self_attn before residual)
  std::vector<float> output;  // [L, hidden] (decoder layer output)
};

struct WemmForwardTrace {
  int seq_len = 0;
  std::vector<int> input_ids;
  std::vector<float> token_embeddings;  // [L, hidden]
  std::vector<WemmLayerTrace> layers;
  std::vector<float> final_norm;        // [L, hidden]
  std::vector<float> last_token_hidden; // [hidden]
  std::vector<std::pair<int, std::vector<float>>> pooled;  // (dimension, vector)
  std::vector<float> native_embedding;
  // Chunked execution only: final-norm hidden [hidden] at the end of every
  // processed chunk (chunk_end_positions holds the exclusive end offset).
  std::vector<int> chunk_end_positions;
  std::vector<std::vector<float>> chunk_end_hidden;
};

// Per-request recurrent state for chunked WeMM execution: 18 GDN causal-conv
// history buffers + FP32 recurrence matrices, 6 full-attention KV caches, and
// the absolute position offset. It is owned by one request; reset() returns it
// to the zero-initial state so consecutive requests cannot contaminate each
// other.
struct WemmChunkState {
  struct GdnLayerState {
    std::vector<float> conv_state;       // [conv_dim, kernel_size - 1], raw qkv history
    std::vector<float> recurrent_state;  // [heads, key_dim, value_dim] FP32
  };
  struct AttentionLayerState {
    std::vector<float> key_cache;    // [kv_heads, head_dim, capacity], RoPE-applied keys
    std::vector<float> value_cache;  // [kv_heads, capacity, head_dim]
    int cached_tokens = 0;
    int capacity = 0;
  };
  int position = 0;
  std::vector<GdnLayerState> gdn;            // indexed by layer index
  std::vector<AttentionLayerState> attention;  // indexed by layer index

  WemmChunkState() = default;
  WemmChunkState(const WemmConfig &config, int reserved_positions);
  void reset();
};

// CPU FP32 reference implementation of the WeMM text tower. Weights are read
// from a read-only memory-mapped safetensors file and widened to FP32; the GDN
// recurrence state and attention math stay in FP32 throughout.
class WemmModel {
 public:
  explicit WemmModel(const std::string &model_dir);

  const WemmConfig &config() const { return config_; }
  const std::string &model_dir() const { return model_dir_; }
  const std::string &weights_path() const { return weights_path_; }
  const SafetensorsFile &weights() const { return weights_; }

  // Runs the full 24-layer forward for a single unpadded sequence.
  void forward(const std::vector<int> &input_ids, WemmForwardTrace &trace) const;

  // Runs the full 24-layer forward chunk by chunk while carrying GDN conv/
  // recurrence state, absolute RoPE positions and full-attention KV caches
  // across chunk boundaries. A fresh request state is created and cleared
  // internally for every call. When capture_hidden_states is false only the
  // final-token hidden/pooled outputs and chunk-boundary final-norm hiddens are
  // populated, keeping long-sequence memory bounded.
  void forward_chunked(const std::vector<int> &input_ids, int chunk_size, WemmForwardTrace &trace,
                       bool capture_hidden_states = true) const;

 private:
  struct LayerWeights {
    std::string type;
    std::vector<float> input_layernorm;
    std::vector<float> post_attention_layernorm;
    std::vector<float> mlp_gate;
    std::vector<float> mlp_up;
    std::vector<float> mlp_down;
    // linear_attention (GDN)
    std::vector<float> in_proj_qkv;
    std::vector<float> in_proj_z;
    std::vector<float> in_proj_b;
    std::vector<float> in_proj_a;
    std::vector<float> conv1d;
    std::vector<float> a_log;
    std::vector<float> dt_bias;
    std::vector<float> gdn_norm;
    std::vector<float> out_proj;
    // full_attention
    std::vector<float> q_proj;
    std::vector<float> k_proj;
    std::vector<float> v_proj;
    std::vector<float> o_proj;
    std::vector<float> q_norm;
    std::vector<float> k_norm;
  };

  void run_gdn_layer(const LayerWeights &w, const std::vector<float> &normed, int seq_len,
                     std::vector<float> &mixer) const;
  void run_gdn_chunk(const LayerWeights &w, const std::vector<float> &normed, int seq_len,
                     WemmChunkState::GdnLayerState &state, std::vector<float> &mixer) const;
  void run_attention_layer(const LayerWeights &w, const std::vector<float> &normed, int seq_len,
                           const std::vector<float> &cos_table, const std::vector<float> &sin_table,
                           std::vector<float> &mixer) const;
  void project_attention(const LayerWeights &w, const std::vector<float> &normed, int seq_len,
                         const std::vector<float> &cos_table, const std::vector<float> &sin_table,
                         std::vector<float> &query_normed, std::vector<float> &key_normed,
                         std::vector<float> &value_raw, std::vector<float> &gate) const;
  void run_attention_chunk(const LayerWeights &w, const std::vector<float> &normed, int seq_len,
                           const std::vector<float> &cos_table, const std::vector<float> &sin_table,
                           int past_length, WemmChunkState::AttentionLayerState &state,
                           std::vector<float> &mixer) const;
  void run_mlp(const LayerWeights &w, const std::vector<float> &post_normed, int seq_len,
               std::vector<float> &mlp_out) const;
  void make_rope_tables(int start_position, int length, std::vector<float> &cos_table,
                        std::vector<float> &sin_table) const;
  void process_chunk(const std::vector<int> &chunk_ids, WemmChunkState &state,
                     std::vector<float> &chunk_final_norm, WemmForwardTrace *trace,
                     bool capture_hidden_states) const;

  std::string model_dir_;
  std::string weights_path_;
  WemmConfig config_;
  SafetensorsFile weights_;
  std::unique_ptr<WemmWeightSource> source_;
  std::string embed_name_;
  std::vector<LayerWeights> layers_;
  std::vector<float> final_norm_weight_;
};

}  // namespace ghostane
