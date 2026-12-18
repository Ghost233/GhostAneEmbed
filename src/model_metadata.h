#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "http_server.h"
#include "readiness.h"
#include "ane_quant.h"

namespace ghostane {

class EmbeddingBackend;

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

struct ModelMetadata {
  std::string model = "embeddinggemma-2";
  std::size_t context_length = 64;  // effective serving context (-c, 0 = model default)
  std::size_t max_context_length = 64;  // largest length bucket available in the model
  std::vector<ModelLengthBucket> length_buckets;  // available text length buckets, ascending
  bool allow_truncate = false;  // explicit --allow-truncate serving policy
  std::vector<std::string> modalities = {"text"};
  std::size_t default_dimensions = 768;
  std::vector<std::size_t> mrl_dimensions = {128, 256, 512, 768};
  std::string normalization = "l2";
  std::string weight_source_sha256;
  std::vector<std::pair<std::string, std::string>> weight_source_files;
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
};

inline constexpr const char *kWeightSourceAggregateScheme = "GhostAneEmbed|weight-source-v1";
inline constexpr const char *kIndexSignatureScheme = "GhostAneEmbed|index-signature-v1";

// Canonical SHA-256 over the sorted (relative path, sha256 hex) pairs of the
// read-only model source files. Order of the input vector is irrelevant.
std::string compute_weight_source_sha256(
    const std::vector<std::pair<std::string, std::string>> &components);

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
std::optional<HttpResponse> handle_model_metadata_request(const HttpRequest &request,
                                                          const EmbeddingBackend *backend,
                                                          ReadinessState readiness);

}  // namespace ghostane
