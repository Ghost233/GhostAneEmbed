#include "embedding_http.h"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "json.h"
#include "model_metadata.h"

namespace ghostane {
namespace {

HttpResponse json_error(int status, const std::string &message) {
  return {status, "application/json", "{\"error\":" + json::quote(message) + "}"};
}

bool format_float(float value, std::string *out) {
  if (!std::isfinite(value)) return false;
  char buffer[64];
  const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value, std::chars_format::general, 9);
  if (result.ec == std::errc()) {
    out->assign(buffer, static_cast<std::size_t>(result.ptr - buffer));
    return true;
  }
  const int written = std::snprintf(buffer, sizeof(buffer), "%.9g", static_cast<double>(value));
  if (written <= 0 || written >= static_cast<int>(sizeof(buffer))) return false;
  out->assign(buffer, static_cast<std::size_t>(written));
  return true;
}

}  // namespace

std::optional<HttpResponse> handle_embedding_request(const HttpRequest &request,
                                                     const EmbeddingBackend *backend,
                                                     ReadinessState readiness) {
  const std::string path = request.path();
  if (path != "/v1/embeddings") return std::nullopt;
  if (request.method != "POST") {
    return json_error(405, "method not allowed: use POST /v1/embeddings");
  }
  if (backend == nullptr || readiness != ReadinessState::kReady) {
    if (readiness == ReadinessState::kLoading) return json_error(503, "model is loading");
    return json_error(503, "model not loaded: start the service with -m <model-directory>");
  }

  std::string parse_error;
  const std::optional<json::Value> parsed = json::parse(request.body, &parse_error);
  if (!parsed.has_value()) return json_error(400, "invalid JSON: " + parse_error);
  if (parsed->type != json::Value::Type::Object) return json_error(400, "request body must be a JSON object");

  for (const auto &member : parsed->object) {
    const std::string &key = member.first;
    if (key == "input" || key == "model" || key == "encoding_format" || key == "input_type" ||
        key == "dimensions") {
      continue;
    }
    if (key == "messages") {
      return json_error(400, "'messages' is not supported in this build (use a single raw text input)");
    }
    return json_error(400, "unknown field '" + key + "'");
  }

  const json::Value *input = parsed->find("input");
  if (input == nullptr) return json_error(400, "'input' is required and must be a string");
  if (input->type == json::Value::Type::Array) {
    return json_error(400, "'input' must be a single string; batch input arrays are rejected in this build");
  }
  if (input->type != json::Value::Type::String) return json_error(400, "'input' must be a string");

  if (const json::Value *input_type = parsed->find("input_type")) {
    if (input_type->type != json::Value::Type::String) return json_error(400, "'input_type' must be a string");
    if (input_type->string != "raw") {
      return json_error(400, "'input_type' '" + input_type->string +
                               "' is not supported in this build; only 'raw' is supported (task prefixes are "
                               "not implemented)");
    }
  }

  std::string response_model = backend->model_name();
  if (const json::Value *model = parsed->find("model")) {
    if (model->type != json::Value::Type::String || model->string.empty()) {
      return json_error(400, "'model' must be a non-empty string when present");
    }
    response_model = model->string;
  }

  if (const json::Value *format = parsed->find("encoding_format")) {
    if (format->type != json::Value::Type::String) return json_error(400, "'encoding_format' must be a string");
    if (format->string != "float") {
      return json_error(400, "encoding_format '" + format->string +
                               "' is not supported; only 'float' is supported");
    }
  }

  const ModelMetadata &metadata = backend->metadata();
  std::size_t requested_dimensions = metadata.default_dimensions;
  if (const json::Value *dimensions = parsed->find("dimensions")) {
    if (dimensions->type != json::Value::Type::Number || !dimensions->number_is_integer) {
      return json_error(400,
                        "'dimensions' must be an integer choosing one of the supported MRL dimensions");
    }
    std::string dimensions_error;
    if (!validate_dimensions(metadata, dimensions->integer, &requested_dimensions, &dimensions_error)) {
      return json_error(400, dimensions_error);
    }
  }

  EmbeddingVector result;
  std::string backend_error;
  const EmbedResultKind kind = backend->embed_raw_text(input->string, &result, &backend_error);
  if (kind == EmbedResultKind::kRejected) {
    return json_error(400, backend_error.empty() ? "embedding request rejected" : backend_error);
  }
  if (kind != EmbedResultKind::kOk) {
    return json_error(500, backend_error.empty() ? "embedding inference failed" : backend_error);
  }
  if (result.values.size() != metadata.default_dimensions) {
    return json_error(500, "model returned " + std::to_string(result.values.size()) +
                               " dimensions; expected " + std::to_string(metadata.default_dimensions));
  }
  for (const float value : result.values) {
    if (!std::isfinite(value)) return json_error(500, "model returned a non-finite embedding");
  }
  std::vector<float> output_values;
  if (metadata.normalization == "bf16_prefix" && requested_dimensions == metadata.default_dimensions) {
    // WeMM native pooling already applies bf16_prefix L2 normalization.
    double norm_squared = 0.0;
    for (const float value : result.values) {
      norm_squared += static_cast<double>(value) * static_cast<double>(value);
    }
    if (!(norm_squared > 0.0) || !std::isfinite(norm_squared)) {
      return json_error(500, "model output cannot be normalized: zero norm");
    }
    output_values = result.values;
  } else {
    // Official EmbeddingGemma 2 MRL rule: keep the leading d dimensions of the
    // native vector and L2-normalize them again before returning float32 values.
    std::string normalization_error;
    if (!normalize_mrl(result.values, requested_dimensions, &output_values, &normalization_error)) {
      return json_error(500, "model output cannot be normalized: " + normalization_error);
    }
  }

  const int64_t tokens = static_cast<int64_t>(result.token_count);
  std::string body;
  body.reserve(192 + output_values.size() * 14);
  body += "{\"model\":" + json::quote(response_model);
  body += ",\"dimensions\":" + std::to_string(requested_dimensions);
  body += ",\"normalization\":" + json::quote(metadata.normalization);
  body += ",\"requested_quant\":" +
          json::quote(metadata.requested_quant.empty() ? "original" : metadata.requested_quant);
  body += ",\"source_dtype\":" + json::quote(metadata.source_dtype);
  body += ",\"effective_profile\":" +
          json::quote(metadata.effective_profile.empty() ? metadata.profile : metadata.effective_profile);
  body += ",\"profile\":" + json::quote(metadata.profile);
  body += ",\"weight_conversion\":" + json::quote(metadata.weight_conversion);
  body += ",\"index_signature\":" + json::quote(compute_index_signature(metadata, requested_dimensions));
  body += ",\"object\":\"list\",\"usage\":{\"prompt_tokens\":" + std::to_string(tokens) +
          ",\"total_tokens\":" + std::to_string(tokens) + "},\"data\":[{\"object\":\"embedding\",";
  body += "\"index\":0,\"embedding\":[";
  for (std::size_t i = 0; i < output_values.size(); ++i) {
    if (i != 0) body.push_back(',');
    std::string number;
    if (!format_float(output_values[i], &number)) return json_error(500, "model returned a non-finite embedding");
    body += number;
  }
  body += "]}]}";
  return HttpResponse{200, "application/json", body};
}

}  // namespace ghostane
