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
  // Prepared FP16 weight-repack cache (under --cache-dir/wemm-ane-fp16).
  // Cache keys cover the read-only config hash, full weights SHA-256, profile
  // and short bucket; a warm hit verifies the source stat gate and all blobs.
  bool cache_enabled = false;
  bool cache_hit = false;
  std::string cache_status = "disabled";
  std::string cache_key;
  std::string cache_dir;
  std::string source_weights_sha256;
  std::string requested_quant = "original";
  std::string source_dtype = "bf16-safetensors";
  std::string effective_profile = "ane-fp16+cpu-fp32";
  std::string weight_conversion = "bf16-source-to-required-ane-fp16-no-lower-bit-requant";
  double cache_lookup_ms = 0.0;
  double weights_hash_ms = 0.0;
  double cache_read_ms = 0.0;
  double cache_write_ms = 0.0;
  std::vector<WemmKernelStat> kernels;
};

struct WemmRequestStats {
  int token_count = 0;
  int ane_layers = 0;
  int ane_kernel_evaluations = 0;
  double embedding_lookup_ms = 0.0;
  double cpu_aux_ms = 0.0;
  double ane_eval_ms = 0.0;
  double ane_pack_ms = 0.0;
  double ane_unpack_ms = 0.0;
  double final_norm_pool_ms = 0.0;
  double forward_ms = 0.0;
};

// WeMM-Embedding-Omni-0.9B text trunk executed as 24 mixed layers with all
// heavy linear projections and MLP on the private AppleNeuralEngine backend,
// while GDN recurrence state and lightweight auxiliary math stay CPU FP32.
// Weights are read from the read-only safetensors source and widened to FP16
// for ANE; the source directory is never modified.
class WemmAneModel {
 public:
  explicit WemmAneModel(const std::string &model_dir, const std::string &cache_dir = {},
                         AneQuantMode quant = AneQuantMode::kOriginal);
  ~WemmAneModel();
  WemmAneModel(const WemmAneModel &) = delete;
  WemmAneModel &operator=(const WemmAneModel &) = delete;

  const WemmConfig &config() const;
  const WemmPrepareStats &prepare_stats() const;

  // Runs the full 24-layer trunk for one tokenized short sequence ending in
  // <embedding>, returning the native bf16_prefix L2-normalized embedding.
  void forward_short(const std::vector<int> &input_ids, std::vector<float> *native_embedding,
                     WemmRequestStats *stats) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ghostane
