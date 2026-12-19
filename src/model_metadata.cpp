#include "model_metadata.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>

#include "embedding_http.h"
#include "json.h"
#include "wemm_weights.h"

namespace ghostane {

namespace {

std::string json_number(double value) {
  char buffer[64];
  const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value);
  if (result.ec == std::errc()) return std::string(buffer, result.ptr);
  std::snprintf(buffer, sizeof(buffer), "%.17g", value);
  return std::string(buffer);
}

}  // namespace

std::string exposed_model_id(const ModelMetadata &metadata) {
  return metadata.alias.empty() ? metadata.model : metadata.alias;
}

std::string compute_weight_source_sha256(
    const std::vector<std::pair<std::string, std::string>> &components) {
  std::vector<std::pair<std::string, std::string>> sorted = components;
  std::sort(sorted.begin(), sorted.end());
  std::string preimage = kWeightSourceAggregateScheme;
  for (const auto &entry : sorted) {
    preimage += "|" + entry.first + "=" + entry.second;
  }
  return sha256_bytes(preimage);
}

std::string index_signature_preimage(const ModelMetadata &metadata, std::size_t dimensions) {
  std::string preimage = std::string(kIndexSignatureScheme) + "|model=" + metadata.model +
                          "|dimensions=" + std::to_string(dimensions) +
                          "|normalization=" + metadata.normalization +
                          "|weight_source_sha256=" + metadata.weight_source_sha256 +
                          "|profile=" + metadata.profile + "|compute_units=" + metadata.compute_units;
  // T27/T53b1/T53b2/T26: legacy default sources (Gemma fp16 ML Program / WeMM
  // BF16) keep the exact v1 preimage. Non-default sources such as MLX affine/
  // MXFP4/MXFP8/NVFP4/mixed packages (mlx-*) and WeMM GGUF text packs
  // (*-gguf) append source_dtype so each source dtype is isolated across every
  // MRL dimension.
  const bool wemm_gguf_source =
      metadata.source_dtype.size() > 5 &&
      metadata.source_dtype.compare(metadata.source_dtype.size() - 5, 5, "-gguf") == 0;
  // T16c: EmbeddingGemma 2 GGUF sources (including UD mixed recipes) also
  // append their actual per-tensor source_dtype so recipes never share an
  // IndexSignature even when converted weight artifacts coincide.
  const bool gemma_gguf_source = metadata.model == "embeddinggemma-2" && wemm_gguf_source;
  const bool wemm_model = metadata.model.rfind("wemm-embedding-", 0) == 0;
  if ((wemm_model &&
       (metadata.source_dtype.rfind("mlx-", 0) == 0 || wemm_gguf_source)) ||
      gemma_gguf_source) {
    preimage += "|source_dtype=" + metadata.source_dtype;
  }
  // T28: original (the default) keeps the exact v1 preimage for compatibility.
  // Explicit fp16 appends requested_quant, so original and fp16 signatures
  // never collide even though both resolve to the same effective fp16 profile.
  if (!metadata.requested_quant.empty() && metadata.requested_quant != "original") {
    preimage += "|requested_quant=" + metadata.requested_quant;
  }
  return preimage;
}

std::string compute_index_signature(const ModelMetadata &metadata, std::size_t dimensions) {
  return sha256_bytes(index_signature_preimage(metadata, dimensions));
}

bool is_supported_dimensions(const ModelMetadata &metadata, std::size_t dimensions) {
  for (const std::size_t supported : metadata.mrl_dimensions) {
    if (supported == dimensions) return true;
  }
  return false;
}

bool validate_dimensions(const ModelMetadata &metadata, long long requested, std::size_t *out,
                         std::string *error) {
  std::string supported;
  for (const std::size_t dimension : metadata.mrl_dimensions) {
    if (!supported.empty()) supported += ", ";
    supported += std::to_string(dimension);
  }
  if (requested <= 0 ||
      !is_supported_dimensions(metadata, static_cast<std::size_t>(requested))) {
    if (error) {
      *error = "'dimensions' value " + std::to_string(requested) +
               " is not supported; supported dimensions are [" + supported + "]";
    }
    return false;
  }
  const std::size_t value = static_cast<std::size_t>(requested);
  if (out) *out = value;
  return true;
}

bool normalize_mrl(const std::vector<float> &native_values, std::size_t dimensions,
                   std::vector<float> *out, std::string *error) {
  if (dimensions == 0 || dimensions > native_values.size()) {
    if (error) {
      *error = "'dimensions' cannot select " + std::to_string(dimensions) +
               " values from a " + std::to_string(native_values.size()) + "-dimensional output";
    }
    return false;
  }
  double norm_squared = 0.0;
  for (std::size_t i = 0; i < dimensions; ++i) {
    const float value = native_values[i];
    if (!std::isfinite(value)) {
      if (error) *error = "embedding contains a non-finite value; cannot L2-normalize MRL dimensions";
      return false;
    }
    norm_squared += static_cast<double>(value) * static_cast<double>(value);
  }
  const double norm = std::sqrt(norm_squared);
  if (!(norm > 0.0) || !std::isfinite(norm)) {
    if (error) *error = "embedding leading dimensions have zero norm; cannot L2-normalize MRL dimensions";
    return false;
  }
  std::vector<float> normalized(dimensions);
  for (std::size_t i = 0; i < dimensions; ++i) {
    normalized[i] = static_cast<float>(static_cast<double>(native_values[i]) / norm);
  }
  if (out) *out = std::move(normalized);
  return true;
}

std::string render_model_metadata_json(const ModelMetadata &metadata) {
  const std::string exposed = exposed_model_id(metadata);
  std::string body = "{";
  body += "\"object\":\"model\"";
  // T04: id/model are the instance-bound external id (alias when set).
  // alias and underlying_model make the binding explicit while keeping the
  // canonical model identity observable for operations and indexing.
  body += ",\"id\":" + json::quote(exposed);
  body += ",\"model\":" + json::quote(exposed);
  body += ",\"alias\":" + json::quote(metadata.alias);
  body += ",\"underlying_model\":" + json::quote(metadata.model);
  body += ",\"owned_by\":\"ghostane\"";
  body += ",\"context_length\":" + std::to_string(metadata.context_length);
  // Every model reports its effective -c limit and real maximum, plus the
  // explicit truncation policy. WeMM uses this without Gemma length_buckets;
  // Gemma keeps its bucket list below.
  body += ",\"max_context_length\":" + std::to_string(metadata.max_context_length);
  body += ",\"allow_truncate\":";
  body += metadata.allow_truncate ? "true" : "false";
  body += ",\"truncation_policy\":" + json::quote(metadata.allow_truncate ? "explicit-truncate-to-context-limit" : "reject-overlong");
  body += ",\"modalities\":[";
  for (std::size_t i = 0; i < metadata.modalities.size(); ++i) {
    if (i != 0) body += ",";
    body += json::quote(metadata.modalities[i]);
  }
  body += "]";
  body += ",\"modality_towers\":{";
  for (std::size_t i = 0; i < metadata.modality_towers.size(); ++i) {
    const ModalityTowerStatus &tower = metadata.modality_towers[i];
    if (i != 0) body += ",";
    body += json::quote(tower.name) + ":{";
    body += "\"available\":" + std::string(tower.available ? "true" : "false");
    body += ",\"loaded\":" + std::string(tower.loaded ? "true" : "false");
    body += ",\"state\":" + json::quote(tower.state);
    body += "}";
  }
  body += "}";
  if (!metadata.media_sources.empty()) {
    body += ",\"media_sources\":{";
    for (std::size_t i = 0; i < metadata.media_sources.size(); ++i) {
      const MediaSourceStatus &source = metadata.media_sources[i];
      if (i != 0) body += ",";
      body += json::quote(source.name) + ":{";
      body += "\"available\":" + std::string(source.available ? "true" : "false");
      body += ",\"source\":" + json::quote(source.source);
      body += ",\"package\":" + json::quote(source.package_path);
      body += ",\"function\":" + json::quote(source.function_name);
      body += ",\"detail\":" + json::quote(source.detail);
      body += "}";
    }
  }
  if (metadata.audio_resource.present) {
    const AudioResourceMetadata &audio = metadata.audio_resource;
    body += ",\"audio_resource\":{";
    body += "\"available\":true";
    body += ",\"loaded\":";
    body += audio.loaded ? "true" : "false";
    body += ",\"format\":" + json::quote(audio.format);
    body += ",\"architecture\":" + json::quote(audio.architecture);
    body += ",\"protocol\":" + json::quote(audio.protocol);
    body += ",\"source_dtype\":" + json::quote(audio.source_dtype);
    body += ",\"file\":" + json::quote(audio.file);
    body += ",\"sha256\":" + json::quote(audio.sha256);
    body += ",\"config_sha256\":" + json::quote(audio.config_sha256);
    body += ",\"source_config_sha256\":" + json::quote(audio.source_config_sha256);
    body += ",\"weight_source\":" + json::quote(audio.weight_source);
    body += ",\"profile\":" + json::quote(audio.profile);
    body += ",\"compute_units\":" + json::quote(audio.compute_units);
    body += ",\"whisper_layers\":" + std::to_string(audio.whisper_layers);
    body += ",\"qformer_layers\":" + std::to_string(audio.qformer_layers);
    body += ",\"weight_tensors\":" + std::to_string(audio.weight_tensors);
    body += ",\"weight_bytes_fp32\":" + std::to_string(audio.weight_bytes_fp32);
    body += ",\"resource_bytes\":" + std::to_string(audio.resource_bytes);
    body += "}";
  }
  body += ",\"output_dimensions\":" + std::to_string(metadata.default_dimensions);
  body += ",\"mrl_dimensions\":[";
  for (std::size_t i = 0; i < metadata.mrl_dimensions.size(); ++i) {
    if (i != 0) body += ",";
    body += std::to_string(metadata.mrl_dimensions[i]);
  }
  body += "]";
  body += ",\"normalization\":" + json::quote(metadata.normalization);
  body += ",\"pooling\":" + json::quote(metadata.pooling.empty() ? "mean" : metadata.pooling);
  body += ",\"pooling_normalization\":" +
          json::quote(metadata.pooling_normalization.empty() ? metadata.normalization
                                                              : metadata.pooling_normalization);
  if (!metadata.pooling_marker.empty()) {
    body += ",\"pooling_marker\":" + json::quote(metadata.pooling_marker);
    body += ",\"pooling_marker_token_id\":" + std::to_string(metadata.pooling_marker_token_id);
  }
  body += ",\"profile\":" + json::quote(metadata.profile);
  body += ",\"compute_units\":" + json::quote(metadata.compute_units);
  body += ",\"requested_quant\":" + json::quote(metadata.requested_quant.empty() ? "original" : metadata.requested_quant);
  body += ",\"source_dtype\":" + json::quote(metadata.source_dtype);
  body += ",\"effective_profile\":" +
          json::quote(metadata.effective_profile.empty() ? metadata.profile : metadata.effective_profile);
  body += ",\"weight_conversion\":" + json::quote(metadata.weight_conversion);
  body += ",\"weight_precision\":" + json::quote(metadata.weight_precision.empty() ? "fp16" : metadata.weight_precision);
  body += ",\"activation_precision\":" +
          json::quote(metadata.activation_precision.empty() ? "fp16" : metadata.activation_precision);
  body += ",\"weight_quantization\":" +
          json::quote(metadata.weight_quantization.empty() ? "none" : metadata.weight_quantization);
  if (!metadata.activation_quantization.empty() && metadata.activation_quantization != "none") {
    body += ",\"activation_quantization\":" + json::quote(metadata.activation_quantization);
  }
  if (!metadata.activation_scope.empty()) {
    body += ",\"activation_scope\":" + json::quote(metadata.activation_scope);
  }
  if (!metadata.activation_calibration.empty()) {
    body += ",\"activation_calibration\":" + json::quote(metadata.activation_calibration);
  }
  if (!metadata.activation_scale_decomposition.empty()) {
    body += ",\"activation_scale_decomposition\":" + json::quote(metadata.activation_scale_decomposition);
  }
  const std::string quant_selection_json = render_quant_selection_json(metadata);
  if (!quant_selection_json.empty()) body += ",\"quant_selection\":" + quant_selection_json;
  if (!metadata.weight_storage.empty()) {
    body += ",\"weight_storage\":" + json::quote(metadata.weight_storage);
  }
  body += ",\"function\":" + json::quote(metadata.function_name);
  body += ",\"bucket_tokens\":" + std::to_string(metadata.bucket_tokens);
  if (!metadata.length_buckets.empty()) {
    body += ",\"length_buckets\":[";
    for (std::size_t i = 0; i < metadata.length_buckets.size(); ++i) {
      const ModelLengthBucket &bucket = metadata.length_buckets[i];
      if (i != 0) body += ",";
      body += "{\"function\":" + json::quote(bucket.function) + ",\"tokens\":" + std::to_string(bucket.tokens) +
              ",\"slots\":" + std::to_string(bucket.slots) + ",\"schedule\":" + json::quote(bucket.schedule) + "}";
    }
    body += "]";
  }
  body += ",\"weight_source_sha256\":" + json::quote(metadata.weight_source_sha256);
  body += ",\"weight_source_files\":{";
  std::vector<std::pair<std::string, std::string>> sorted = metadata.weight_source_files;
  std::sort(sorted.begin(), sorted.end());
  for (std::size_t i = 0; i < sorted.size(); ++i) {
    if (i != 0) body += ",";
    body += json::quote(sorted[i].first) + ":" + json::quote(sorted[i].second);
  }
  body += "}";
  if (metadata.vision_source.has_value()) {
    const VisionSourceMetadata &vision = *metadata.vision_source;
    body += ",\"vision_source\":{";
    body += "\"available\":" + std::string(vision.available ? "true" : "false");
    body += ",\"state\":" + json::quote(vision.state);
    body += ",\"format\":" + json::quote(vision.format);
    body += ",\"file\":" + json::quote(vision.file);
    body += ",\"sha256\":" + json::quote(vision.sha256);
    body += ",\"source_dtype\":" + json::quote(vision.source_dtype);
    body += ",\"architecture\":" + json::quote(vision.architecture);
    body += ",\"projector_type\":" + json::quote(vision.projector_type);
    body += ",\"profile\":" + json::quote(vision.profile);
    body += ",\"compute_units\":" + json::quote(vision.compute_units);
    body += ",\"execution\":" + json::quote(vision.execution);
    body += ",\"blocks\":" + std::to_string(vision.blocks);
    body += ",\"hidden\":" + std::to_string(vision.hidden);
    body += ",\"out_hidden\":" + std::to_string(vision.out_hidden);
    body += ",\"source_tensors\":" + std::to_string(vision.source_tensors);
    body += ",\"weight_tensors\":" + std::to_string(vision.weight_tensors);
    body += ",\"weight_bytes_fp32\":" + std::to_string(vision.weight_bytes_fp32);
    std::vector<std::pair<std::string, std::size_t>> counts = vision.tensor_type_counts;
    std::sort(counts.begin(), counts.end());
    body += ",\"tensor_type_counts\":{";
    for (std::size_t i = 0; i < counts.size(); ++i) {
      if (i != 0) body += ",";
      body += json::quote(counts[i].first) + ":" + std::to_string(counts[i].second);
    }
    body += "}";
    body += ",\"detail\":" + json::quote(vision.detail);
    body += "}";
  }
  body += ",\"index_signature_algorithm\":\"sha256\"";
  body += ",\"index_signature_scheme\":" + json::quote(kIndexSignatureScheme);
  body += ",\"index_signature\":";
  body += json::quote(compute_index_signature(metadata, metadata.default_dimensions));
  body += ",\"index_signature_preimage\":";
  body += json::quote(index_signature_preimage(metadata, metadata.default_dimensions));
  body += ",\"index_signatures\":{";
  std::vector<std::size_t> dimensions = metadata.mrl_dimensions;
  std::sort(dimensions.begin(), dimensions.end());
  dimensions.erase(std::unique(dimensions.begin(), dimensions.end()), dimensions.end());
  for (std::size_t i = 0; i < dimensions.size(); ++i) {
    if (i != 0) body += ",";
    body += json::quote(std::to_string(dimensions[i])) + ":" +
            json::quote(compute_index_signature(metadata, dimensions[i]));
  }
  body += "}";
  if (!metadata.media_sources.empty()) {
    body += ",\"media_sources\":{";
    for (std::size_t i = 0; i < metadata.media_sources.size(); ++i) {
      const MediaSourceStatus &source = metadata.media_sources[i];
      if (i != 0) body += ",";
      body += json::quote(source.name) + ":{";
      body += "\"available\":" + std::string(source.available ? "true" : "false");
      body += ",\"source\":" + json::quote(source.source);
      body += ",\"package\":" + json::quote(source.package_path);
      body += ",\"function\":" + json::quote(source.function_name);
      body += ",\"detail\":" + json::quote(source.detail);
      body += ",\"source_dtype\":" + json::quote(source.source_dtype);
      body += ",\"quantized_modules\":" + std::to_string(source.quantized_modules);
      body += ",\"high_precision_modules\":" + std::to_string(source.high_precision_modules);
      body += "}";
    }
    body += "}";
  }
  body += "}";
  return body;
}

std::string render_model_list_json(const ModelMetadata &metadata) {
  return "{\"object\":\"list\",\"data\":[" + render_model_metadata_json(metadata) + "]}";
}

std::string render_quant_selection_json(const ModelMetadata &metadata) {
  const QuantSelectionReport &report = metadata.quant_selection;
  if (report.decision.empty()) return "";
  std::string body = "{\"requested_quant\":\"auto\"";
  body += ",\"decision\":" + json::quote(report.decision);
  body += ",\"reason\":" + json::quote(report.reason);
  body += ",\"detail\":" + json::quote(report.detail);
  body += ",\"input_version\":" + json::quote(report.input_version);
  if (!report.device.empty()) body += ",\"device\":" + json::quote(report.device);
  body += ",\"records_source\":" + (report.records_provided ? json::quote(report.records_source) : "null");
  body += ",\"records_provided\":";
  body += report.records_provided ? "true" : "false";
  body += ",\"records_total\":" + std::to_string(report.total_records);
  body += ",\"matching_records\":" + std::to_string(report.matching_records);
  body += ",\"unique_profiles\":" + std::to_string(report.unique_profiles);
  body += ",\"selected_profile\":" +
          (report.selected_profile.empty() ? std::string("null") : json::quote(report.selected_profile));
  body += ",\"qualified_candidates\":[";
  for (std::size_t i = 0; i < report.qualified_candidates.size(); ++i) {
    const QuantCandidate &candidate = report.qualified_candidates[i];
    if (i != 0) body += ",";
    body += "{\"effective_profile\":" + json::quote(candidate.effective_profile);
    body += ",\"p50_latency_ms\":" + json_number(candidate.p50_latency_ms);
    body += ",\"throughput_vectors_per_second\":" + json_number(candidate.throughput_vectors_per_second);
    body += ",\"record_count\":" + std::to_string(candidate.record_count);
    body += ",\"request_names\":[";
    for (std::size_t j = 0; j < candidate.request_names.size(); ++j) {
      if (j != 0) body += ",";
      body += json::quote(candidate.request_names[j]);
    }
    body += "]}";
  }
  body += "],\"rejected\":[";
  for (std::size_t i = 0; i < report.rejected.size(); ++i) {
    const QuantRejection &rejection = report.rejected[i];
    if (i != 0) body += ",";
    body += "{\"effective_profile\":" + json::quote(rejection.effective_profile);
    body += ",\"reason\":" + json::quote(rejection.reason);
    body += ",\"detail\":" + json::quote(rejection.detail) + "}";
  }
  body += "]}";
  return body;
}

std::optional<HttpResponse> handle_model_metadata_request(const HttpRequest &request,
                                                          const EmbeddingBackend *backend,
                                                          ReadinessState readiness,
                                                          const std::string &instance_alias) {
  const std::string path = request.path();
  if (path != "/props" && path != "/v1/models") return std::nullopt;
  if (request.method != "GET") {
    return HttpResponse{405, "application/json",
                        "{\"error\":\"method not allowed: use GET " + path + "\"}"};
  }
  if (backend == nullptr || readiness != ReadinessState::kReady) {
    if (readiness == ReadinessState::kLoading) {
      return HttpResponse{503, "application/json",
                          R"({"status":"loading","ready":false,"error":"model is loading"})"};
    }
    return HttpResponse{503, "application/json",
                        R"({"status":"not_loaded","ready":false,"error":"embedding model not loaded: start the service with -m <model-directory>"})"};
  }
  // Work on a per-request copy; the loaded engine and its canonical metadata
  // stay untouched, and the alias only changes the exposed instance binding.
  ModelMetadata metadata = backend->metadata_copy();
  if (!instance_alias.empty()) metadata.alias = instance_alias;
  const std::string body = path == "/props" ? render_model_metadata_json(metadata)
                                            : render_model_list_json(metadata);
  return HttpResponse{200, "application/json", body};
}

}  // namespace ghostane
