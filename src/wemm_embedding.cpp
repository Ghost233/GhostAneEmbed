#include "wemm_embedding.h"

#include <sys/resource.h>
#include <sys/stat.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "cli.h"
#include "ane_quant.h"
#include "json_dom.h"
#include "wemm_tokenizer.h"
#include "wemm_weights.h"

namespace ghostane {
namespace {

bool file_exists(const std::string &path) {
  struct stat st {};
  return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

bool dir_exists(const std::string &path) {
  struct stat st {};
  return ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

double peak_rss_mb() {
  struct rusage usage {};
  if (::getrusage(RUSAGE_SELF, &usage) != 0) return 0.0;
  // macOS reports ru_maxrss in bytes.
  return static_cast<double>(usage.ru_maxrss) / (1024.0 * 1024.0);
}

std::string read_small_file(const std::string &path) {
  FILE *file = std::fopen(path.c_str(), "rb");
  if (file == nullptr) return {};
  std::string text;
  char buffer[4096];
  std::size_t got = 0;
  while ((got = std::fread(buffer, 1, sizeof(buffer), file)) > 0) text.append(buffer, got);
  std::fclose(file);
  return text;
}

}  // namespace

bool looks_like_wemm_model_directory(const std::string &model_dir) {
  if (!dir_exists(model_dir)) return false;
  // An explicit EmbeddingGemma 2 Core ML package always wins.
  if (dir_exists(model_dir + "/EmbeddingGemma2Text.mlpackage")) return false;
  if (file_exists(model_dir + "/config.json") && file_exists(model_dir + "/model.safetensors")) return true;
  const std::string config_text = read_small_file(model_dir + "/config.json");
  if (config_text.find("WeMMEmbeddingOmniModel") != std::string::npos ||
      config_text.find("WeMMOmniEmbedding") != std::string::npos) {
    return true;
  }
  return false;
}

bool validate_wemm_model_directory(const std::string &model_dir, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    return false;
  };
  if (!dir_exists(model_dir)) return fail("WeMM model directory does not exist: '" + model_dir + "'");
  for (const char *name : {"config.json", "tokenizer.json", "model.safetensors"}) {
    const std::string path = model_dir + "/" + name;
    if (!file_exists(path)) {
      return fail("directory without a compatible WeMM-Embedding-Omni-0.9B checkpoint: missing '" +
                  std::string(name) + "' in '" + model_dir + "'");
    }
  }
  try {
    (void)load_wemm_config(model_dir);
  } catch (const std::exception &e) {
    return fail(std::string("invalid WeMM model configuration: ") + e.what());
  }
  try {
    (void)SafetensorsFile::open_readonly(model_dir + "/model.safetensors");
  } catch (const std::exception &e) {
    return fail(std::string("read-only WeMM safetensors source rejected: ") + e.what());
  }
  return true;
}

struct WemmEmbeddingEngine::Impl {
  WemmEmbeddingInfo info;
  ModelMetadata metadata;
  WemmTokenizer tokenizer;
  std::unique_ptr<WemmAneModel> model;
};

WemmEmbeddingEngine::WemmEmbeddingEngine() : impl_(std::make_unique<Impl>()) {}
WemmEmbeddingEngine::~WemmEmbeddingEngine() = default;

std::shared_ptr<const WemmEmbeddingEngine> WemmEmbeddingEngine::load(
    const WemmEmbeddingOptions &options, std::string *error) {
  auto fail = [&](const std::string &message) -> std::shared_ptr<const WemmEmbeddingEngine> {
    if (error != nullptr) *error = message;
    return nullptr;
  };
  std::string validation_error;
  if (!validate_wemm_model_directory(options.model_dir, &validation_error)) {
    return fail(validation_error);
  }
  const double total_start = now_ms();
  std::shared_ptr<WemmEmbeddingEngine> engine(new WemmEmbeddingEngine());
  Impl &s = *engine->impl_;
  s.info.model_dir = options.model_dir;

  const double tokenizer_start = now_ms();
  try {
    s.tokenizer = WemmTokenizer::load(options.model_dir + "/tokenizer.json");
  } catch (const std::exception &e) {
    return fail(std::string("failed to load WeMM tokenizer.json: ") + e.what());
  }
  s.info.tokenizer_load_ms = now_ms() - tokenizer_start;
  s.info.vocab_size = s.tokenizer.vocab_size();
  s.info.embedding_token_id = s.tokenizer.embedding_token_id();

  if (!ane_quant_is_implemented(options.quant)) {
    return fail("requested --ane-quant mode is not implemented by this build");
  }
  const AneQuantPolicy quant_policy = ane_quant_policy(AneQuantBackend::kWemmAnE, options.quant);
  std::unique_ptr<WemmAneModel> model;
  try {
    model = std::make_unique<WemmAneModel>(options.model_dir, options.cache_dir, options.quant);
  } catch (const std::exception &e) {
    return fail(std::string("WeMM 24-layer ANE trunk preparation failed: ") + e.what());
  }
  const WemmPrepareStats &prepare = model->prepare_stats();
  s.info.layers = prepare.layers;
  s.info.gdn_layers = prepare.gdn_layers;
  s.info.full_attention_layers = prepare.full_attention_layers;
  s.info.kernel_count = prepare.kernel_count;
  s.info.weight_prepare_ms = prepare.weight_prepare_ms;
  s.info.ane_compile_ms = prepare.ane_compile_ms;
  s.info.ane_load_ms = prepare.ane_load_ms;
  s.info.prepare = prepare;
  const WemmConfig &cfg = model->config();
  s.info.output_dimension = cfg.output_dimension;
  s.info.bucket_tokens = kWemmShortBucketTokens;
  s.info.embedding_token_id = cfg.embedding_token_id;
  s.info.vocab_size = cfg.vocab_size;
  s.info.requested_quant = quant_policy.requested_quant;
  s.info.source_dtype = prepare.source_dtype;
  s.info.effective_profile = quant_policy.effective_profile;
  s.info.weight_conversion = quant_policy.weight_conversion;
  if (s.tokenizer.embedding_token_id() != cfg.embedding_token_id) {
    return fail("tokenizer <embedding> id " + std::to_string(s.tokenizer.embedding_token_id()) +
                " does not match config embedding_token_id " + std::to_string(cfg.embedding_token_id));
  }
  s.model = std::move(model);

  s.metadata.model = s.info.model_name;
  s.metadata.context_length = static_cast<std::size_t>(kWemmShortBucketTokens);
  s.metadata.modalities = {"text"};
  s.metadata.default_dimensions = static_cast<std::size_t>(cfg.output_dimension);
  s.metadata.mrl_dimensions = {};
  s.metadata.normalization = "bf16_prefix";
  // T05b: real native pooling is last over the final valid token, which the
  // request path requires to be the trailing <embedding> marker; normalization
  // follows the checkpoint's embedding_inference.pooling_normalization.
  s.metadata.pooling = "last";
  s.metadata.pooling_normalization = cfg.pooling_normalization;
  s.metadata.pooling_marker = "<embedding>";
  s.metadata.pooling_marker_token_id = cfg.embedding_token_id;
  s.metadata.profile = quant_policy.effective_profile;
  s.metadata.compute_units = "privateANE+CPU";
  s.metadata.requested_quant = quant_policy.requested_quant;
  s.metadata.source_dtype = prepare.source_dtype;
  s.metadata.effective_profile = quant_policy.effective_profile;
  s.metadata.weight_conversion = quant_policy.weight_conversion;
  s.metadata.function_name = "wemm_ane_24l_64";
  s.metadata.bucket_tokens = static_cast<std::size_t>(kWemmShortBucketTokens);
  const std::string config_sha = sha256_file(options.model_dir + "/config.json");
  const std::string tokenizer_sha = sha256_file(options.model_dir + "/tokenizer.json");
  const std::string weights_sha =
      prepare.source_weights_sha256.empty() ? prepare.cache_key : prepare.source_weights_sha256;
  s.metadata.weight_source_files = {
      {"config.json", config_sha},
      {"model.safetensors", weights_sha},
      {"tokenizer.json", tokenizer_sha},
  };
  s.metadata.weight_source_sha256 = compute_weight_source_sha256(s.metadata.weight_source_files);

  const double total_end = now_ms();
  s.info.total_prepare_ms = total_end - total_start;
  s.info.peak_rss_mb = peak_rss_mb();
  std::fprintf(stderr,
               "%s: wemm ANE trunk prepared: layers=%d (gdn=%d full_attention=%d) kernels=%d "
               "profile=ane-fp16+cpu-fp32 bucket=%d output_dim=%d tokenizer_load_ms=%.1f "
               "weight_prepare_ms=%.1f ane_compile_ms=%.1f ane_load_ms=%.1f total_prepare_ms=%.1f "
               "peak_rss_mb=%.1f cache_hit=%s cache_enabled=%d cache_status=%s cache_key=%s "
               "cache_lookup_ms=%.1f weights_hash_ms=%.1f cache_read_ms=%.1f cache_write_ms=%.1f "
               "source_weights_sha256=%s\n",
               kProgramName, prepare.layers, prepare.gdn_layers, prepare.full_attention_layers,
               prepare.kernel_count, kWemmShortBucketTokens, cfg.output_dimension,
               s.info.tokenizer_load_ms, prepare.weight_prepare_ms, prepare.ane_compile_ms,
               prepare.ane_load_ms, s.info.total_prepare_ms, s.info.peak_rss_mb,
               prepare.cache_hit ? "true" : "false", prepare.cache_enabled ? 1 : 0,
               prepare.cache_status.c_str(),
               prepare.cache_key.empty() ? "none" : prepare.cache_key.c_str(), prepare.cache_lookup_ms,
               prepare.weights_hash_ms, prepare.cache_read_ms, prepare.cache_write_ms,
               prepare.source_weights_sha256.empty() ? "none" : prepare.source_weights_sha256.c_str());
  for (std::size_t i = 0; i < prepare.kernels.size(); ++i) {
    const WemmKernelStat &k = prepare.kernels[i];
    std::fprintf(stderr,
                 "%s: wemm kernel %03zu/%03d %-24s %4d->%4d L=%d compile_ms=%.1f load_ms=%.1f\n",
                 kProgramName, i + 1, prepare.kernel_count, k.tag.c_str(), k.input_features,
                 k.output_features, k.spatial_length, k.compile_ms, k.load_ms);
  }
  std::fprintf(stderr,
               "%s: wemm ANE kernels: device=ane+cpu profile=ane-fp16+cpu-fp32 trunk_ane="
               "24_layers_all_linear_mlp gdn_state_dtype=fp32 cpu_aux=gdn_recurrence_attention_softmax_rope_rmsnorm_gate_residual_"
               "embedding_lookup_pooling formal_ane_success=true\n",
               kProgramName);
  std::fprintf(stderr,
               "%s: wemm ane quant: requested_quant=%s source_dtype=%s effective_profile=%s "
               "profile=ane-fp16+cpu-fp32 weight_conversion=%s\n",
               kProgramName, s.info.requested_quant.c_str(), s.info.source_dtype.c_str(),
               s.info.effective_profile.c_str(), s.info.weight_conversion.c_str());
  return engine;
}

const std::string &WemmEmbeddingEngine::model_name() const { return impl_->info.model_name; }
const ModelMetadata &WemmEmbeddingEngine::metadata() const { return impl_->metadata; }
std::size_t WemmEmbeddingEngine::embedding_dimension() const {
  return static_cast<std::size_t>(impl_->info.output_dimension);
}
const WemmEmbeddingInfo &WemmEmbeddingEngine::info() const { return impl_->info; }
const WemmConfig &WemmEmbeddingEngine::config() const { return impl_->model->config(); }

EmbedResultKind WemmEmbeddingEngine::embed_raw_text(const std::string &text, EmbeddingVector *out,
                                                    std::string *error) const {
  Impl &s = *impl_;
  const double request_start = now_ms();
  std::vector<int> token_ids;
  std::string tokenize_error;
  if (!s.tokenizer.encode_prompt(text, &token_ids, &tokenize_error)) {
    if (error != nullptr) *error = "WeMM tokenization failed: " + tokenize_error;
    return EmbedResultKind::kInternalError;
  }
  const double tokenize_ms = now_ms() - request_start;
  const int token_count = static_cast<int>(token_ids.size());
  if (token_count <= 0) {
    if (error != nullptr) *error = "WeMM tokenization produced no tokens";
    return EmbedResultKind::kInternalError;
  }
  if (token_ids.back() != s.info.embedding_token_id) {
    if (error != nullptr) {
      *error = "tokenized input does not end with <embedding> token id " +
               std::to_string(s.info.embedding_token_id);
    }
    return EmbedResultKind::kInternalError;
  }
  if (token_count > s.info.bucket_tokens) {
    if (error != nullptr) {
      *error = "input is too long: " + std::to_string(token_count) + " tokens (native WeMM user-turn "
               "template plus trailing <embedding> marker) exceeds the " +
               std::to_string(s.info.bucket_tokens) +
               "-token short-text bucket; long-context chunked serving is not implemented in this "
               "build (no silent truncation)";
    }
    std::fprintf(stderr,
                 "%s: wemm request rejected: tokens=%d limit=%d tokenize_ms=%.3f total_ms=%.3f\n",
                 kProgramName, token_count, s.info.bucket_tokens, tokenize_ms, now_ms() - request_start);
    return EmbedResultKind::kRejected;
  }
  WemmRequestStats stats;
  std::vector<float> values;
  try {
    s.model->forward_short(token_ids, &values, &stats);
  } catch (const std::exception &e) {
    if (error != nullptr) *error = std::string("WeMM ANE forward failed: ") + e.what();
    std::fprintf(stderr, "%s: wemm request error: %s\n", kProgramName, e.what());
    return EmbedResultKind::kInternalError;
  }
  if (static_cast<int>(values.size()) != s.info.output_dimension) {
    if (error != nullptr) *error = "WeMM forward returned a wrong-sized or non-finite embedding";
    return EmbedResultKind::kInternalError;
  }
  for (const float value : values) {
    if (!std::isfinite(value)) {
      if (error != nullptr) *error = "WeMM forward returned a non-finite embedding";
      return EmbedResultKind::kInternalError;
    }
  }
  out->values = std::move(values);
  out->token_count = static_cast<std::size_t>(token_count);
  const double total_ms = now_ms() - request_start;
  std::fprintf(stderr,
               "%s: wemm native pooling: strategy=last marker=%s marker_token_id=%d final_token_id=%d "
               "final_token_matches=true normalization=%s\n",
               kProgramName, s.metadata.pooling_marker.c_str(), s.info.embedding_token_id,
               static_cast<int>(token_ids.back()), s.metadata.pooling_normalization.c_str());
  const double accounted = stats.ane_eval_ms + stats.ane_pack_ms + stats.ane_unpack_ms +
                           stats.cpu_aux_ms + stats.embedding_lookup_ms +
                           stats.final_norm_pool_ms;
  std::fprintf(stderr,
               "%s: wemm request ok: tokens=%d dim=%d ane_layers=%d ane_kernels=%d "
               "tokenize_ms=%.3f forward_ms=%.3f total_ms=%.3f ane_eval_ms=%.3f ane_pack_ms=%.3f "
               "ane_unpack_ms=%.3f cpu_aux_ms=%.3f embedding_lookup_ms=%.3f final_norm_pool_ms=%.3f "
               "other_ms=%.3f peak_rss_mb=%.1f\n",
               kProgramName, token_count, s.info.output_dimension, stats.ane_layers,
               stats.ane_kernel_evaluations, tokenize_ms, stats.forward_ms, total_ms,
               stats.ane_eval_ms, stats.ane_pack_ms, stats.ane_unpack_ms, stats.cpu_aux_ms,
               stats.embedding_lookup_ms, stats.final_norm_pool_ms,
               stats.forward_ms - accounted, peak_rss_mb());
  return EmbedResultKind::kOk;
}

}  // namespace ghostane
