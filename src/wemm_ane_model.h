#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "wemm_model.h"
#include "ane_quant.h"

namespace ghostane {

// Short-text bucket compiled into the persistent ANE trunk kernels (T23).
// Token count includes the native user-turn template and trailing <embedding>.
constexpr int kWemmShortBucketTokens = 64;

struct WemmKernelStat {
  std::string tag;
  int input_features = 0;
  int output_features = 0;
  int spatial_length = 0;
  double compile_ms = 0.0;
  double load_ms = 0.0;
  std::string weight_precision = "fp16";
  std::string activation_precision = "fp16";
  std::string activation_kernel;  // W8A8: shared unit-scale ANE activation qdq kernel id
  int activation_channels = 0;  // W8A8 calibrated per-input-channel scale count
  std::string activation_scale_hash;  // W8A8 FNV-1a 64-bit per-channel scale vector hash hex
  int private_models = 1;  // resident private ANE models contributed by this kernel entry
  std::size_t cached_weight_bytes = 0;
  std::size_t fp16_equivalent_weight_bytes = 0;
};

struct WemmPrepareStats {
  int layers = 0;
  int gdn_layers = 0;
  int full_attention_layers = 0;
  int kernel_count = 0;
  double weight_prepare_ms = 0.0;
  double ane_compile_ms = 0.0;
  double ane_load_ms = 0.0;
  double total_prepare_ms = 0.0;
  // Prepared weight cache: --cache-dir/wemm-ane-fp16 for original/fp16,
  // --cache-dir/wemm-ane-w8a16, wemm-ane-w8a8, and wemm-ane-w4a16.
  // Cache keys cover the read-only config hash, full weights SHA-256, profile
  // and short bucket; a warm hit verifies the source stat gate and all blobs.
  bool cache_enabled = false;
  bool cache_hit = false;
  std::string cache_status = "disabled";
  std::string cache_key;
  std::string cache_dir;
  std::string source_weights_sha256;
  // Multi-shard safetensors only: sorted (rel_path, sha256) pairs covering
  // model.safetensors.index.json and every shard (empty for single-file/GGUF).
  std::vector<std::pair<std::string, std::string>> source_weight_files;
  std::string requested_quant = "original";
  std::string source_dtype = "bf16-safetensors";
  std::string effective_profile = "ane-fp16+cpu-fp32";
  std::string weight_conversion = "bf16-source-to-required-ane-fp16-no-lower-bit-requant";
  // T29b: actual weight precision/storage and prepared weight-size accounting.
  std::string weight_precision = "fp16";
  std::string activation_precision = "fp16";
  std::string weight_quantization = "none";
  std::string weight_storage = "fp16-row-major-ane-weight-file";
  // T30b W8A8 only: calibrated activation identity and additional private-ANE
  // shared unit-scale quantize/dequantize kernels (one weightless model per
  // unique input_features shape; 3 shared models for official WeMM-0.9B).
  std::string activation_calibration;
  int activation_quant_kernel_count = 0;
  int ane_model_count = 0;
  std::vector<WemmKernelStat> activation_kernels;
  std::size_t cached_weight_bytes = 0;
  std::size_t fp16_equivalent_weight_bytes = 0;
  double weight_blob_reduction_ratio = 0.0;
  double cache_lookup_ms = 0.0;
  double weights_hash_ms = 0.0;
  double cache_read_ms = 0.0;
  double cache_write_ms = 0.0;
  std::vector<WemmKernelStat> kernels;
};

struct WemmRequestStats {
  int token_count = 0;
  int sequence_chunks = 0;
  int image_tokens = 0;
  int audio_tokens = 0;
  int video_tokens = 0;
  int ane_layers = 0;
  // Actual private ANE model evaluations: W8A8 counts both the activation
  // quantize/dequantize kernel and the affine-dequantized int8-weight conv
  // kernel per projection; other profiles count one conv evaluation per kernel.
  int ane_kernel_evaluations = 0;
  int ane_activation_kernel_evaluations = 0;
  double embedding_lookup_ms = 0.0;
  double cpu_aux_ms = 0.0;
  double ane_eval_ms = 0.0;
  double ane_pack_ms = 0.0;
  double ane_unpack_ms = 0.0;
  double final_norm_pool_ms = 0.0;
  double forward_ms = 0.0;
};

// T32 auto selection needs the same read-only input identity that /props
// reports as weight_source_sha256 before choosing a cache key/profile. When
// prehashed is true WemmAneModel reuses these hashes instead of re-reading the
// multi-GB safetensors source a second time.
struct WemmSourceIdentity {
  bool prehashed = false;
  std::string config_sha256;
  std::string weights_sha256;
  std::string tokenizer_sha256;
  std::vector<std::pair<std::string, std::string>> weight_files;
  double weights_hash_ms = 0.0;
};

// Input for the stateful chunked ANE forward used by multimodal (image+text)
// sequences that can exceed the compile-time 64-token short bucket. Every
// token is still projected by the same 96 real private-ANE FP16 kernels; the
// sequence is processed in chunks of at most kWemmShortBucketTokens while
// carrying GDN conv/recurrence state and full-attention KV caches in CPU FP32.
struct WemmSequenceInput {
  std::vector<int> input_ids;  // L token ids, final valid token <embedding>
  // Optional per-token 3-D MRoPE positions (T,H,W). When all three are empty
  // positions default to 0..L-1; when any is set all must have length L.
  std::vector<int> position_t;
  std::vector<int> position_h;
  std::vector<int> position_w;
  // Optional masked-scatter replacement: rows whose input id equals
  // image_token_id consume consecutive rows of image_embeddings [N, hidden].
  int image_token_id = -1;
  std::vector<float> image_embeddings;
  // T41: same masked-scatter contract for audio placeholder tokens
  // (<|audio_pad|>, id 248076) consumed sequentially by the stateful trunk.
  int audio_token_id = -1;
  std::vector<float> audio_embeddings;
  // T42: same masked-scatter contract for video placeholder tokens
  // (<|video_pad|>, id 248057), consumed in timestamped block order.
  int video_token_id = -1;
  std::vector<float> video_embeddings;
};

// WeMM-Embedding-Omni-0.9B text trunk executed as 24 mixed layers with all
// heavy linear projections and MLP on the private AppleNeuralEngine backend,
// while GDN recurrence state and lightweight auxiliary math stay CPU FP32.
// Weights are read from the read-only safetensors source; original/fp16 widen
// them to ANE FP16, explicit w8a16 stores per-output-channel symmetric int8
// weights (fp16 scales/activations), w8a8 adds shared unit-scale ANE activation qdq
// with per-input-channel fp16 scales, and w4a16 stores packed signed-int4 weights.
class WemmAneModel {
 public:
  explicit WemmAneModel(const std::string &model_dir, const std::string &cache_dir = {},
                         AneQuantMode quant = AneQuantMode::kOriginal,
                         const AneQuantPolicy *resolved_policy = nullptr,
                         const WemmSourceIdentity *source_identity = nullptr);
  ~WemmAneModel();
  WemmAneModel(const WemmAneModel &) = delete;
  WemmAneModel &operator=(const WemmAneModel &) = delete;

  const WemmConfig &config() const;
  const WemmPrepareStats &prepare_stats() const;

  // Runs the full 24-layer trunk for one tokenized short sequence ending in
  // <embedding>. dimension=0 returns the native output_dimension vector; a
  // positive MRL dimension d (1..output_dimension) returns the native
  // bf16_prefix MRL vector of width d (truncate the bf16 prefix to d, then L2-
  // normalize that prefix in bf16 precision).
  void forward_short(const std::vector<int> &input_ids, std::vector<float> *native_embedding,
                     WemmRequestStats *stats, int dimension = 0) const;

  // Stateful chunked full 24-layer forward for native image+text templates
  // (and in principle any length up to model max_tokens). Output is the same
  // bf16_prefix L2-normalized embedding computed from the last valid
  // <embedding> token, at the native width or at MRL dimension d.
  void forward_sequence(const WemmSequenceInput &input, std::vector<float> *native_embedding,
                        WemmRequestStats *stats, int dimension = 0) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ghostane
