#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "embedding_http.h"
#include "quant_selection.h"
#include "wemm_ane_model.h"
#include "wemm_interleave.h"

namespace ghostane {

class WemmVisionTower;
class MetricsRegistry;

// Classifies and validates an explicit -mm/--mmproj GGUF companion resource
// paired with a WeMM GGUF text pack: clip/mmproj -> kVision, wemm_audio -> kAudio.
enum class WemmGgufMmprojKind { kInvalid, kVision, kAudio };
WemmGgufMmprojKind classify_and_validate_wemm_mmproj(const std::string &path, std::string *error);

// T54b: resolves the explicit WeMM GGUF companion resources before any ANE
// work. A single -mm/--mmproj is auto-classified exactly as before (vision
// clip mmproj -> vision tower, wemm_audio -> audio tower). --audio-mmproj
// names the audio resource explicitly and may be paired with -mm/--mmproj
// naming the vision clip mmproj so both towers mount on one text pack.
// Duplicate audio resources, a vision mmproj passed as --audio-mmproj or any
// unreadable/mismatched/corrupt resource is rejected with a diagnostic naming
// the offending option and file.
struct WemmGgufCompanions {
  std::string vision_mmproj;
  std::string audio_mmproj;
};
bool resolve_wemm_gguf_companions(const std::string &mmproj, const std::string &audio_mmproj,
                                  WemmGgufCompanions *out, std::string *error);

struct WemmEmbeddingOptions {
  std::string model_dir;
  // T44a/T44b: optional read-only WeMM-0.9B GGUF vision mmproj (clip) or audio
  // projection GGUF (wemm_audio) passed via -mm/--mmproj, valid only with a WeMM
  // GGUF language text pack. Empty keeps text-only GGUF behavior (modalities=[text]).
  std::string mmproj;
  // T54b: optional explicit WeMM audio GGUF projection resource (audio.gguf,
  // wemm_audio) paired with a WeMM GGUF text pack. Alone it is equivalent to
  // mmproj=<audio.gguf>; with mmproj=<vision.gguf> both towers mount together.
  std::string audio_mmproj;
  // Cache root for prepared WeMM weight blobs: <cache_dir>/wemm-ane-fp16 for
  // original/fp16/auto-fp16, <cache_dir>/wemm-ane-w8a16 for w8a16,
  // <cache_dir>/wemm-ane-w8a8 for w8a8 and <cache_dir>/wemm-ane-w4a16 for w4a16
  // (including T53d auto-selected profiles; auto has its own key/index under the
  // actual mode root with requested_quant=auto).
  // Private ANE in-memory models are still compiled per process; the cache
  // removes BF16 source reads, widening/fusion and full-weight rehashing on a
  // validated warm hit.
  std::string cache_dir;
  // T28/T29b: serving request mode (--ane-quant, default original).
  // original/fp16 execute ANE FP16 weights; w8a16 executes native private-ANE
  // int8 weights (w8a16), int8 weights + per-input-channel calibrated int8 activations (w8a8),
  // and packed signed-int4 weights (w4a16), each with isolated cache namespaces.
  AneQuantMode quant = AneQuantMode::kOriginal;
  // T32 replayable measurement records consulted only by explicit auto; explicit
  // original/fp16 ignore them.
  QuantRecordSet quant_records;
  // T24 serving context: -c/--ctx-size tokens (0 = model config max_tokens,
  // 32768 for WeMM-Embedding-Omni-0.9B) and explicit --allow-truncate policy.
  // Text longer than the effective limit is evaluated as stateful 64-token
  // chunks up to the model maximum; overlong input rejects by default.
  std::size_t ctx_size = 0;
  bool allow_truncate = false;
  // T54d: media tower lifecycle policy. Default false keeps the vision/audio
  // CPU towers unloaded until the first media request; true (--preload-all /
  // --preload-modalities) prepares every available tower before readiness.
  bool preload_all = false;
  // T54d: idle-unload window in seconds for loaded WeMM media towers (0
  // disables automatic release). The private-ANE text trunk stays resident.
  int modality_idle_timeout_seconds = 0;
  // Optional lifecycle observation sink (/metrics), nullptr for standalone use.
  MetricsRegistry *metrics = nullptr;
};

struct WemmEmbeddingInfo {
  std::string model_name = "wemm-embedding-omni-0.9b";
  std::string model_dir;
  int output_dimension = 1024;
  int bucket_tokens = kWemmShortBucketTokens;
  // T24: effective context (resolved -c), model maximum (config max_tokens)
  // and explicit truncation policy reported by /props, /v1/models and logs.
  std::size_t context_length = kWemmShortBucketTokens;
  std::size_t max_context_length = 32768;
  bool allow_truncate = false;
  std::string truncation_policy = "reject-overlong";
  int layers = 24;
  int gdn_layers = 18;
  int full_attention_layers = 6;
  int kernel_count = 0;
  int vocab_size = 0;
  int embedding_token_id = 248077;
  double tokenizer_load_ms = 0.0;
  double weight_prepare_ms = 0.0;
  bool vision_available = false;
  std::string vision_state = "unavailable";
  std::string vision_detail;
  std::string vision_profile = "cpu-fp32";
  std::string vision_compute_units = "cpu";
  std::string vision_source_format = "safetensors";
  std::string vision_source_path;
  std::string vision_source_file = "model.safetensors";
  std::string vision_source_sha256;
  std::string vision_source_dtype = "bf16-safetensors";
  std::string vision_architecture;
  std::string vision_projector_type;
  std::size_t vision_source_tensors = 0;
  std::vector<std::pair<std::string, std::size_t>> vision_tensor_type_counts;
  int vision_blocks = 0;
  int vision_hidden = 0;
  int vision_out_hidden = 0;
  std::size_t vision_weight_tensors = 0;
  std::size_t vision_weight_bytes_fp32 = 0;
  std::size_t vision_peak_rss_bytes = 0;
  double vision_load_ms = 0.0;
  bool audio_available = false;
  std::string audio_state = "unavailable";
  std::string audio_detail;
  std::string audio_profile = "cpu-fp32";
  std::string audio_compute_units = "cpu";
  std::string audio_format = "safetensors";
  std::string audio_source_dtype = "bf16-safetensors";
  std::string audio_resource_path;
  std::string audio_architecture;
  std::string audio_protocol;
  std::string audio_config_sha256;
  std::string audio_source_config_sha256;
  std::string audio_weight_source;
  std::size_t audio_resource_bytes = 0;
  int audio_whisper_layers = 0;
  int audio_qformer_layers = 0;
  int audio_hidden = 0;
  int audio_out_hidden = 0;
  int audio_mel_bins = 0;
  std::size_t audio_weight_tensors = 0;
  std::size_t audio_weight_bytes_fp32 = 0;
  std::size_t audio_peak_rss_bytes = 0;
  double audio_load_ms = 0.0;
  double ane_compile_ms = 0.0;
  double ane_load_ms = 0.0;
  double total_prepare_ms = 0.0;
  double peak_rss_mb = 0.0;
  std::string requested_quant = "original";
  std::string source_dtype = "bf16-safetensors";
  std::string effective_profile = "ane-fp16+cpu-fp32";
  std::string weight_conversion = "bf16-source-to-required-ane-fp16-no-lower-bit-requant";
  std::string weight_precision = "fp16";
  std::string activation_precision = "fp16";
  std::string weight_quantization = "none";
  std::string weight_storage = "fp16-row-major-ane-weight-file";
  std::string activation_calibration;
  WemmPrepareStats prepare;
};

// Auto-detects a WeMM-Embedding-Omni-0.9B model directory (config.json +
// model.safetensors), distinct from an EmbeddingGemma 2 Core ML package, so
// `ghost-ane-embed -m <dir>` selects the right backend without a new flag.
bool looks_like_wemm_model_directory(const std::string &model_dir);

// Fast, read-only validation before the HTTP server enters loading state.
bool validate_wemm_model_directory(const std::string &model_dir, std::string *error);

// Formal WeMM 0.9B text embedding driver (T23/T24/T25b/T25c): native user-turn template
// + trailing <embedding> marker, 24-layer mixed trunk with all heavy linear
// projections/MLP on the private ANE backend, CPU FP32 GDN state/attention
// auxiliary math, and native bf16_prefix MRL output: 1024-d by default, or
// one of the config-declared dimensions [64, 128, 256, 512, 1024], each
// produced by truncating the bf16 prefix to d before bf16 L2 normalization.
// Short inputs <=64 tokens keep the 64-token short bucket; longer text up to
// the resolved -c context limit (model max_tokens 32768) runs stateful
// 64-token chunks carrying GDN/KV state, with overlong rejection or explicit
// --allow-truncate. String-array batches evaluate every sample independently
// with fresh zero-initialized GDN/attention state at the requested MRL width.
class WemmEmbeddingEngine final : public EmbeddingBackend {
 public:
  static std::shared_ptr<const WemmEmbeddingEngine> load(const WemmEmbeddingOptions &options,
                                                         std::string *error);
  ~WemmEmbeddingEngine() override;

  const std::string &model_name() const override;
  const ModelMetadata &metadata() const override;
  // Thread-safe snapshot with live modality_towers / audio_resource.loaded
  // state for /props, /v1/models and embeddings request validation.
  ModelMetadata metadata_copy() const override;
  std::size_t embedding_dimension() const;
  EmbedResultKind embed_raw_text(const std::string &text, EmbeddingVector *out,
                                 std::string *error) const override;
  // T25c: POST /v1/embeddings accepts a JSON array of raw-text strings.
  bool supports_text_batches() const override { return true; }
  // T43b: one sample may interleave multiple images, multiple audio sources
  // and text in any order (ordered flat parts and messages content parts).
  bool supports_interleaved_media() const override { return true; }
  // T25c: tokenizes/validates every element before any forward so an overlong
  // item rejects the whole batch (400) naming its index and produces no partial
  // vectors. Valid items then run in input order under one inference lock, each
  // through forward_short with fresh zero-initialized 18 GDN + 6 attention
  // states; dimensions=0 selects the native default, otherwise every item pools
  // natively at the requested MRL dimension.
  // T25d: every all-text batch (raw/query/document/prompt_name, including
  // per-item input_type in flat object arrays) is routed and tokenized for the
  // whole batch before any ANE forward, under one inference lock. Any rejected
  // item clears the output and names its index; valid items run in input order
  // with fresh zero-initialized state at the homogeneous requested MRL width.
  EmbedResultKind embed_text_batch(const std::vector<TextRequest> &requests,
                                   std::vector<EmbeddingVector> *out,
                                   std::string *error) const override;
  // T25a + T25b: data-driven WeMM task semantics (unwrapping rendered user
  // turns with official _plain_text() rules and applying configured
  // query/document/prompt_name instructions once) at request.dimensions MRL.
  EmbedResultKind embed_text(const TextRequest &request, EmbeddingVector *out,
                             std::string *error) const override;
  // One flat single-image/image+text or single-audio/audio+text sample.
  // T35: ordered multi-image documents remain explicitly rejected here.
  // Image: CPU FP32 WeMM vision tower + merger/projector, native WeMM
  // <|vision_start|><|image_pad|>*N<|vision_end|> template. Audio: CPU FP32
  // Whisper encoder + Q-Former + audio_proj, native <|audio|> template with
  // standalone grouping timestamps. Both then run the 24-layer private ANE
  // text trunk in stateful 64-token chunks with 3-D MRoPE positions and
  // masked-scatter image/audio embeddings. Image decoding uses the shared
  // ImageIO/CoreGraphics module; audio uses AudioToolbox via audio_decode.
  EmbedResultKind embed_multimodal(const MultimodalRequest &request, EmbeddingVector *out,
                                   std::string *error) const override;

  const WemmEmbeddingInfo &info() const;
  const WemmConfig &config() const;

 private:
  WemmEmbeddingEngine();
  EmbedResultKind embed_raw_text_at_dimension(const std::string &text, std::size_t dimension,
                                              EmbeddingVector *out, std::string *error) const;
  // T25c/T24 shared single/batch helpers; callers hold impl_->inference_mutex.
  // Tokenizes with the native template, then applies the T24 context plan:
  // overlong rejects unless --allow-truncate is on. original_count reports the
  // pre-truncation real count; token_ids holds the evaluated sequence.
  EmbedResultKind prepare_text_locked(const std::string &text, std::vector<int> *token_ids,
                                      int *original_count, bool *truncated,
                                      std::string *error) const;
  // Runs the 64-token short bucket unchanged, or stateful 64-token chunks with
  // GDN conv/recurrence state, RoPE offset and full-attention KV caches for
  // >64 tokens. Each request owns fresh zero-initialized state.
  EmbedResultKind forward_text_locked(const std::vector<int> &token_ids, double tokenize_ms,
                                      double request_start, std::size_t requested_dimension,
                                      int original_token_count, bool truncated,
                                      EmbeddingVector *out, std::string *error) const;
  // T41: one flat audio-only or audio+text sample. Caller holds inference_mutex.
  EmbedResultKind embed_audio_request(const MultimodalRequest &request, std::size_t requested_dimension,
                                      EmbeddingVector *out, std::string *error) const;
  // T42: one flat video-only or video+text sample (visual frames only).
  // Caller holds inference_mutex.
  EmbedResultKind embed_video_request(const MultimodalRequest &request, std::size_t requested_dimension,
                                      EmbeddingVector *out, std::string *error) const;
  // T43a: one flat video sample with use_audio_in_video=true. Decodes the
  // video's own audio track, runs the CPU FP32 vision and audio towers, and
  // scatters both video_pad and audio_pad embeddings into the private-ANE
  // stateful text trunk under the official joint timestamp/MRoPE template.
  // Caller holds inference_mutex.
  EmbedResultKind embed_video_audio_request(const MultimodalRequest &request,
                                            std::size_t requested_dimension,
                                            EmbeddingVector *out, std::string *error) const;
  // T43b: ordered multi-image / multi-audio / mixed image+audio+text sample.
  // Renders the native official-placeholder prompt, projects every media item
  // in order, builds per-image 3-D MRoPE with sequential audio positions and
  // scatters both <|image_pad|> and <|audio_pad|> into the private ANE trunk.
  // Caller holds inference_mutex.
  EmbedResultKind embed_interleaved_request(const MultimodalRequest &request,
                                            const std::vector<WemmInterleaveMedia> &media,
                                            std::size_t requested_dimension, EmbeddingVector *out,
                                            std::string *error) const;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ghostane
