#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "embedding_http.h"
#include "ane_quant.h"
#include "gemma_text_buckets.h"
#include "quant_selection.h"

namespace ghostane {

class MetricsRegistry;

class GemmaTokenizer;

struct GemmaEmbeddingOptions {
  std::string model_dir;
  std::string cache_dir;
  std::string mmproj;  // explicit -mm/--mmproj vision package; empty = auto-discover
  // T28/T29a/T30a: serving request mode (--ane-quant, default original).
  // original and fp16 use the source fp16 ML Program; w8a16 and w8a8 are
  // implemented only for the read-only official high-precision safetensors
  // directory. w8a16 emits int8 per-output-channel affine-dequantized linear
  // weights with fp16 activations; w8a8 additionally inserts native MIL
  // quantize(int8)/dequantize(fp16) at every weight-int8 linear input with
  // calibrated per-input-channel int8 activation scales.
  // T28/T29a: serving request mode (--ane-quant, default original). original
  // and fp16 use the source fp16 ML Program; w8a16 is implemented only for the
  // read-only official high-precision safetensors directory and emits int8
  // per-output-channel affine-dequantized linear weights with fp16 activations.
  // T31a adds w4a16 for the same read-only official safetensors source:
  // nibble-packed int4 per-output-channel symmetric linear weights with fp16 scales
  // and fp16 activations.
  AneQuantMode quant = AneQuantMode::kOriginal;
  // T32 replayable measurement records consulted only by explicit auto; explicit
  // original/fp16 ignore them.
  QuantRecordSet quant_records;
  // T13b --pack-only: after preparation/load, revalidate the published cache
  // entry checksums (manifest, compiled artifact and generated assets) so a
  // complete pack is only reported valid when a later serving process will
  // reuse it as a cache hit.
  bool verify_cache_entry = false;
  // T07: serving context size (-c/--ctx-size; 0 = model default = largest
  // text bucket present in the package) and explicit truncation policy.
  std::size_t ctx_size = 0;
  bool allow_truncate = false;
  bool prepare_gguf_text_buckets = false;  // Serving readiness requires all reachable text graphs.
  // T39a: serving lifecycle observation and explicit preload policy.
  // metrics is optional (nullptr for standalone use); preload_all defaults false
  // so modality towers remain lazy unless the operator explicitly opts in.
  MetricsRegistry *metrics = nullptr;
  bool preload_all = false;
  // T39b: idle-unload window for EmbeddingGemma 2 media towers (vision/audio
  // and the shared multimodal text bucket). 0 disables automatic release.
  int modality_idle_timeout_seconds = 0;
};

struct GemmaEmbeddingInfo {
  std::string model_name = "embeddinggemma-2";
  std::string function_name = "embed_64";
  std::size_t bucket_tokens = 64;
  std::string package_path;
  std::string compiled_model_path;
  std::string compute_plan_summary;
  std::size_t compute_plan_ops = 0;
  std::size_t compute_plan_neural_engine_ops = 0;
  double compute_plan_neural_engine_weight = 0.0;
  std::size_t compute_plan_unassigned_ops = 0;
  double compute_plan_unassigned_weight = 0.0;
  // T13a compiled Core ML cache diagnostics. The cache manifest and compiled
  // artifact live under a content-addressed entry selected by cache_key.
  std::string cache_key;
  std::string cache_source_fingerprint;
  std::string cache_manifest_path;
  std::string cache_decision;  // hit | miss | invalid
  std::string cache_action;    // load | compile
  std::string cache_reason;
  std::string cache_profile = "fp16";
  std::string cache_compute_units = "cpuAndNeuralEngine";
  // T07 text context / length buckets discovered in the loaded package.
  std::size_t context_limit = 0;
  std::size_t max_context_length = 0;
  bool allow_truncate = false;
  std::vector<GemmaTextBucket> text_buckets;
  double cache_validate_ms = 0.0;
  double cache_compile_ms = 0.0;
  double cache_load_ms = 0.0;
  double cache_total_ms = 0.0;
  int cache_compile_calls = 0;
  // T13b --pack-only post-preparation integrity verification.
  bool pack_verified = false;
  std::string pack_validation_reason;
  std::string cache_os_version;
  // T34 vision front end: declared availability is decided at startup from
  // read-only resource presence; the tower itself is compiled/loaded lazily.
  bool vision_available = false;
  std::string vision_state = "unavailable";  // unavailable | unloaded | loaded
  std::string vision_source;
  std::string vision_detail;
  std::string vision_package_path;
  std::string vision_position_embeddings_path;
  std::string vision_function = "vision_280";
  // T36 audio front end: lazy Core ML audio tower (audio_512) and native mel.
  bool audio_available = false;
  std::string audio_state = "unavailable";
  std::string audio_source;
  std::string audio_detail;
  std::string audio_package_path;
  std::string audio_function = "audio_512";
  int audio_bucket_tokens = 512;
  int audio_last_valid_tokens = 0;
  // T37 video front end: vision_140 per sampled frame, sampled at fps=1 with
  // max_frames=32 and uniform overflow; text sequences use available buckets up
  // to 8192 tokens. The vision tower stays lazy.
  std::string video_function = "vision_140";
  std::string video_state = "unavailable";  // unavailable | unloaded | loaded
  std::string video_last_vision_function;
  std::string video_last_text_function;
  std::size_t video_last_text_bucket_tokens = 0;
  int video_last_frames = 0;
  int video_last_soft_tokens_per_frame = 0;
  int video_loaded_frames = 0;
  double video_last_decode_ms = 0.0;
  double video_last_preprocess_ms = 0.0;
  double video_last_vision_ms = 0.0;
  double video_last_text_ms = 0.0;
  // T14 native safetensors -> Core ML conversion diagnostics.
  bool raw_safetensors_mode = false;
  bool gguf_mode = false;
  bool mlx_mode = false;
  std::string conversion_decision;  // generated | cache-hit | not-applicable
  int conversion_calls = 0;
  double conversion_ms = 0.0;
  std::string conversion_report_path;
  std::string source_model_sha256;
  std::string source_config_sha256;
  std::string source_tokenizer_sha256;
  std::string source_gguf_sha256;
  std::string gguf_source_dtype;
  std::string mlx_source_dtype;
  std::size_t mlx_quantized_modules = 0;
  std::size_t weight_tensors = 0;
  std::uint64_t weight_elements = 0;
  std::uint64_t weight_overflow_count = 0;
  std::uint64_t weight_nonfinite_count = 0;
  double weight_max_abs = 0.0;
  std::size_t graph_operations = 0;
  std::size_t weight_blobs = 0;
  std::uint64_t model_bytes = 0;
  std::uint64_t raw_weight_bytes = 0;
  // T29a W8A16 compression diagnostics parsed from conversion_report.json.
  std::string weight_precision = "fp16";
  std::string activation_precision = "fp16";
  std::string weight_quantization = "none";
  std::string activation_quantization = "none";
  std::string activation_scope;
  std::string activation_calibration;
  std::string activation_scale_decomposition;
  std::uint64_t quantized_source_tensors = 0;
  std::uint64_t quantized_source_elements = 0;
  std::uint64_t affine_dequantize_ops = 0;
  std::uint64_t int8_weight_payload_bytes = 0;
  // T31a W4A16 compression diagnostics parsed from conversion_report.json.
  std::uint64_t blockwise_shift_scale_ops = 0;
  std::uint64_t packed_int4_payload_bytes = 0;
  std::uint64_t int4_blocks = 0;
  std::uint64_t zero_weight_blocks = 0;
  std::uint64_t scale_bytes = 0;
  std::uint64_t logical_zero_point_bytes = 0;
  std::uint64_t zero_weight_rows = 0;
  std::uint64_t clipped_weight_values = 0;
  double max_abs_quantization_error = 0.0;
  double rms_quantization_error = 0.0;
  // T30a W8A8 activation quantization diagnostics parsed from conversion_report.json.
  std::uint64_t activation_quantize_ops = 0;
  std::uint64_t activation_dequantize_ops = 0;
  std::uint64_t activation_quantized_linear_ops = 0;
  std::uint64_t activation_total_weight_linear_ops = 0;
  std::uint64_t activation_scale_channels = 0;
  std::uint64_t activation_scale_bytes = 0;
  std::uint64_t activation_logical_zero_point_bytes = 0;
};

// Fast, read-only validation of a compatible EmbeddingGemma 2 Core ML model
// directory before the HTTP server starts its loading phase. Checks required
// package/vocabulary files and sizes; does not compile or load anything.
bool validate_gemma_model_directory(const std::string &model_dir, std::string *error);

// EmbeddingGemma 2 single-text driver: native tokenizer.json tokenization,
// external BF16 embedding table lookup and the Core ML fp16 ML Program text
// length buckets (embed_64 loaded at startup, longer buckets lazily from the
// same multi-function artifact) executed with MLComputeUnitsCPUAndNeuralEngine.
class GemmaEmbeddingEngine final : public EmbeddingBackend {
 public:
  static std::shared_ptr<const GemmaEmbeddingEngine> load(const GemmaEmbeddingOptions &options,
                                                          std::string *error);
  ~GemmaEmbeddingEngine() override;

  const std::string &model_name() const override;
  const ModelMetadata &metadata() const override;
  ModelMetadata metadata_copy() const override;
  EmbedResultKind embed_raw_text(const std::string &text, EmbeddingVector *out,
                                 std::string *error) const override;
  bool supports_text_batches() const override { return true; }
  // T54a1: ordered audio (and text/image/audio) content parts are accepted in
  // messages and share the T38 media context path; missing audio towers still
  // return the backend's explicit HTTP 501 diagnostic.
  bool supports_ordered_message_audio() const override { return true; }
  EmbedResultKind embed_text(const TextRequest &request, EmbeddingVector *out,
                             std::string *error) const override;
  EmbedResultKind embed_multimodal(const MultimodalRequest &request, EmbeddingVector *out,
                                   std::string *error) const override;

  // T39a: compile/load every available media modality tower (vision, audio)
  // and, when any media tower is available, the shared embed_512 multimodal
  // text bucket. Called by load() before readiness when preload_all is set.
  bool preload_all_towers(std::string *error);

  const GemmaTokenizer *tokenizer() const;
  const GemmaEmbeddingInfo &info() const;
  const std::string &compute_plan_summary() const;

 private:
  GemmaEmbeddingEngine();
  // T38: runs already-assembled float rows (ordinary token embeddings, media
  // soft tokens and paired markers) through the planned text length bucket.
  EmbedResultKind run_media_rows(const GemmaTextBucket &bucket, const std::vector<float> &rows, std::size_t row_count,
                                 std::vector<float> *values, std::string *error) const;
  // T35 multi-image document path: ordered <|image|> positions across 2+ images.
  EmbedResultKind embed_images(const MultimodalRequest &request, EmbeddingVector *out, std::string *error) const;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ghostane
