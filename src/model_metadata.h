#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "http_server.h"
#include "readiness.h"
#include "ane_quant.h"
#include "quant_selection.h"

namespace ghostane {

class EmbeddingBackend;

// T39a: per-modality tower lifecycle status reported by the model driver at
// /props, /v1/models and /metrics. `state` uses the T11 vocabulary
// (unavailable/unloaded/loading/loaded/unloading); `loaded` is true only
// while the tower is actually loaded/resident. Missing towers are explicit
// unavailable/false rather than omitted or claimed loaded.
struct ModalityTowerStatus {
  std::string name;
  bool available = false;
  bool loaded = false;
  std::string state = "unavailable";
};

// T54c1/T54c2: companion or native media tower provenance. Reports where each
// tower came from (same MLX model.safetensors, explicit --mmproj, auto-
// discovered package, or honestly unavailable), its resolved per-tower source
// dtype and quantized/high-precision module counts. Observation only; actual
// source bytes are bound into weight_source_files/IndexSignature separately.
struct MediaSourceStatus {
  std::string name;  // vision | audio
  bool available = false;
  std::string source;  // mlx-native | explicit | auto | unavailable
  std::string package_path;
  std::string function_name;
  std::string detail;
  std::string source_dtype;
  std::size_t quantized_modules = 0;
  std::size_t high_precision_modules = 0;
};

// T44a: honest vision source metadata for /props and /v1/models. Reports the
// resource that actually supplied the WeMM vision tower (read-only safetensors
// checkpoint, separate read-only GGUF clip mmproj, or none) together with its
// fingerprint, per-tensor source types and CPU FP32 execution facts. Never
// used as an ANE claim; the text trunk's ANE profile remains separate.
struct VisionSourceMetadata {
  bool available = false;
  std::string state = "unavailable";
  std::string format = "none";
  std::string file;
  std::string sha256;
  std::string source_dtype;
  std::string architecture;
  std::string projector_type;
  std::string profile = "cpu-fp32";
  std::string compute_units = "cpu";
  std::string execution = "accelerate-cblas-sgemm+scalar-fp32";
  int blocks = 0;
  int hidden = 0;
  int out_hidden = 0;
  std::size_t source_tensors = 0;
  std::size_t weight_tensors = 0;
  std::size_t weight_bytes_fp32 = 0;
  std::vector<std::pair<std::string, std::size_t>> tensor_type_counts;
  std::string detail;
};

// Capability description of the single loaded embedding model. It is also the
// input to the deterministic IndexSignature: model id, output dimensions,
// normalization protocol, read-only weight source fingerprint, execution
// profile and compute units must all change the signature when they differ.
struct ModelLengthBucket {
  std::string function;
  std::size_t tokens = 0;
  std::size_t slots = 0;
  std::string schedule;  // packed_square | packed_window | long_window
};

// T44b: provenance of an independent WeMM audio GGUF projection resource
// loaded alongside a GGUF text pack. Present only when such a resource is
// active; the safetensors-in-directory path keeps its legacy metadata shape.
struct AudioResourceMetadata {
  bool present = false;
  std::string format;
  std::string architecture;
  std::string protocol;
  std::string source_dtype;
  std::string file;
  std::string sha256;
  std::string config_sha256;
  std::string source_config_sha256;
  std::string weight_source;
  std::string profile;
  std::string compute_units;
  int whisper_layers = 0;
  int qformer_layers = 0;
  std::size_t weight_tensors = 0;
  std::size_t weight_bytes_fp32 = 0;
  std::size_t resource_bytes = 0;
  bool loaded = false;
};

struct ModelMetadata {
  std::string model = "embeddinggemma-2";
  // T04: optional instance-scoped alias from -a/--alias. Empty means the
  // instance is addressed by its canonical model id. `model` always stays
  // the canonical underlying model id, so IndexSignatures never depend on
  // a local alias; the exposed id is exposed_model_id(metadata).
  std::string alias;
  std::size_t context_length = 64;  // effective serving context (-c, 0 = model default)
  std::size_t max_context_length = 64;  // largest length bucket available in the model
  std::vector<ModelLengthBucket> length_buckets;  // available text length buckets, ascending
  bool allow_truncate = false;  // explicit --allow-truncate serving policy
  std::vector<std::string> modalities = {"text"};
  // T39a lifecycle observation only; never part of IndexSignature preimages.
  std::vector<ModalityTowerStatus> modality_towers;
  // T44b independent audio GGUF resource provenance (optional).
  AudioResourceMetadata audio_resource;
  // T54c1/T54c2 media source provenance (empty when no media tower is
  // available, keeping text-only metadata shape unchanged). Observation only;
  // actual source bytes are bound into weight_source_files/IndexSignature separately.
  std::vector<MediaSourceStatus> media_sources;
  std::size_t default_dimensions = 768;
  std::vector<std::size_t> mrl_dimensions = {128, 256, 512, 768};
  std::string normalization = "l2";
  // T05b native pooling capability: the real strategy name (same vocabulary
  // as --pooling), its post-pooling normalization, and for last-token
  // pooling over a dedicated marker token the marker text and token id.
  std::string pooling = "mean";
  std::string pooling_normalization = "l2";
  std::string pooling_marker;
  int pooling_marker_token_id = -1;
  std::string weight_source_sha256;
  std::vector<std::pair<std::string, std::string>> weight_source_files;
  // T44a: WeMM vision source metadata; absent for backends that do not report it.
  std::optional<VisionSourceMetadata> vision_source;
  std::string profile = "fp16";
  std::string compute_units = "cpuAndNeuralEngine";
  std::string function_name = "embed_64";
  std::size_t bucket_tokens = 64;
  // T28 requested execution mode (original | fp16), actual read-only source
  // dtype, effective execution profile (distinct from the request mode) and
  // concrete source->execution weight conversion route.
  std::string requested_quant = "original";
  std::string source_dtype = kGemmaSourceDtype;
  std::string effective_profile = kGemmaEffectiveProfile;
  std::string weight_conversion = "source-fp16-passthrough-no-requantization";
  // T29a: separate compressed weight representation from activation precision.
  std::string weight_precision = "fp16";
  std::string activation_precision = "fp16";
  std::string weight_quantization = "none";
  // T30a: independent activation quantization reporting (non-empty only when
  // activation quantization is active; omitted from legacy responses otherwise).
  std::string activation_quantization = "none";
  std::string activation_scope;
  std::string activation_calibration;
  std::string activation_scale_decomposition;
  std::string weight_storage;
  // T32 explicit auto selection report (empty decision for explicit modes).
  QuantSelectionReport quant_selection;
};

inline constexpr const char *kWeightSourceAggregateScheme = "GhostAneEmbed|weight-source-v1";
inline constexpr const char *kIndexSignatureScheme = "GhostAneEmbed|index-signature-v1";

// Canonical SHA-256 over the sorted (relative path, sha256 hex) pairs of the
// read-only model source files. Order of the input vector is irrelevant.
std::string compute_weight_source_sha256(
    const std::vector<std::pair<std::string, std::string>> &components);

// T04: the model id this instance exposes to clients: the alias when one was
// configured, otherwise the canonical underlying model id. IndexSignature
// preimages keep using metadata.model directly and are unaffected by alias.
std::string exposed_model_id(const ModelMetadata &metadata);

// Canonical text preimage and its SHA-256 signature for one output dimension.
std::string index_signature_preimage(const ModelMetadata &metadata, std::size_t dimensions);
std::string compute_index_signature(const ModelMetadata &metadata, std::size_t dimensions);

bool is_supported_dimensions(const ModelMetadata &metadata, std::size_t dimensions);
bool validate_dimensions(const ModelMetadata &metadata, long long requested, std::size_t *out,
                         std::string *error);

// Truncates the leading N values of a native embedding and L2-normalizes them
// in double precision before returning float32 values.
bool normalize_mrl(const std::vector<float> &native_values, std::size_t dimensions,
                   std::vector<float> *out, std::string *error);

// Ready responses for GET /props and GET /v1/models. Both share one capability
// document including the default and per-dimension IndexSignatures.
std::string render_model_metadata_json(const ModelMetadata &metadata);
std::string render_model_list_json(const ModelMetadata &metadata);
// T32: compact JSON object for metadata.quant_selection; empty string when the
// requested mode was explicit (quant_selection.decision is empty).
std::string render_quant_selection_json(const ModelMetadata &metadata);
std::optional<HttpResponse> handle_model_metadata_request(const HttpRequest &request,
                                                          const EmbeddingBackend *backend,
                                                          ReadinessState readiness,
                                                          const std::string &instance_alias = {});

}  // namespace ghostane
