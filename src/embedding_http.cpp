#include "embedding_http.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "image_decode.h"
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

struct FlatPart {
  bool has_text = false;
  std::string text;
  bool has_image = false;
  std::string image;
};

bool parse_flat_part(const json::Value &value, FlatPart *part, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  if (value.type != json::Value::Type::Object) {
    return fail("'input' array entries must be flat objects with 'text' and/or 'image' fields in this build");
  }
  for (const auto &member : value.object) {
    const std::string &key = member.first;
    if (key == "text") {
      if (member.second.type != json::Value::Type::String) return fail("'text' must be a string");
      if (part->has_text) return fail("duplicate 'text' field in input object");
      part->has_text = true;
      part->text = member.second.string;
    } else if (key == "image") {
      if (member.second.type != json::Value::Type::String) {
        if (member.second.type == json::Value::Type::Array) {
          return fail("multiple images are not supported in this build; 'image' must be a single local path or "
                      "data:image/...;base64,... URI string");
        }
        return fail("'image' must be a string containing a local image path or data:image/...;base64,... URI");
      }
      if (part->has_image) return fail("duplicate 'image' field in input object");
      part->has_image = true;
      part->image = member.second.string;
    } else if (key == "input_type") {
      if (member.second.type != json::Value::Type::String || member.second.string != "raw") {
        return fail("'input_type' inside input objects only supports 'raw' in this build");
      }
    } else if (key == "audio" || key == "video" || key == "use_audio_in_video") {
      return fail("'" + key + "' input is not supported in this build; only text and one image are supported");
    } else {
      return fail("unknown field '" + key + "' in input object");
    }
  }
  if (!part->has_text && !part->has_image) {
    return fail("input object must contain 'text' and/or 'image'");
  }
  return true;
}

void append_piece(std::string *prompt, const std::string &piece) {
  if (piece.empty()) return;
  if (!prompt->empty() && prompt->back() != ' ') prompt->push_back(' ');
  *prompt += piece;
}

// Builds the canonical official prompt text for one flat single-image sample.
// Text containing the literal <|image|> placeholder keeps that position;
// otherwise a single image part is represented by an appended/spaced
// <|image|> placeholder in part order.
std::string canonical_multimodal_prompt(const std::vector<FlatPart> &parts) {
  bool has_explicit_placeholder = false;
  for (const FlatPart &part : parts) {
    if (part.has_text && part.text.find("<|image|>") != std::string::npos) has_explicit_placeholder = true;
  }
  std::string prompt;
  if (has_explicit_placeholder) {
    for (const FlatPart &part : parts) {
      if (part.has_text) append_piece(&prompt, part.text);
    }
    return prompt;
  }
  for (const FlatPart &part : parts) {
    if (part.has_text) append_piece(&prompt, part.text);
    if (part.has_image) append_piece(&prompt, "<|image|>");
  }
  return prompt;
}

}  // namespace

EmbedResultKind EmbeddingBackend::embed_raw_text_batch(const std::vector<std::string> &texts,
                                                    std::vector<EmbeddingVector> *out,
                                                    std::string *error) const {
  out->clear();
  out->reserve(texts.size());
  for (std::size_t i = 0; i < texts.size(); ++i) {
    EmbeddingVector item;
    std::string item_error;
    const EmbedResultKind kind = embed_raw_text(texts[i], &item, &item_error);
    if (kind != EmbedResultKind::kOk) {
      if (error) {
        if (item_error.empty()) {
          item_error = kind == EmbedResultKind::kRejected
                           ? "embedding request rejected"
                           : (kind == EmbedResultKind::kNotImplemented ? "input is not implemented in this build"
                                                                        : "embedding inference failed");
        }
        *error = "batch element at index " + std::to_string(i) + ": " + item_error;
      }
      return kind;
    }
    out->push_back(std::move(item));
  }
  return EmbedResultKind::kOk;
}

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
  if (input->type != json::Value::Type::String && input->type != json::Value::Type::Object &&
      input->type != json::Value::Type::Array) {
    return json_error(400, "'input' must be a string or a flat image/image+text object");
  }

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

  // Parse text-only string input vs flat multimodal input. Arrays of strings
  // are evaluated as independent raw-text samples on backends that support
  // text batches; arrays of flat objects carry ordered multimodal parts.
  bool multimodal = false;
  MultimodalRequest multimodal_request;
  std::vector<std::string> raw_texts;
  if (input->type == json::Value::Type::String) {
    raw_texts.push_back(input->string);
  } else if (input->type == json::Value::Type::Object) {
    FlatPart part;
    std::string flat_error;
    if (!parse_flat_part(*input, &part, &flat_error)) return json_error(400, flat_error);
    if (!part.has_image) {
      raw_texts.push_back(part.text);
    } else {
      std::vector<FlatPart> parts = {part};
      multimodal_request.image = part.image;
      multimodal_request.text = canonical_multimodal_prompt(parts);
      multimodal = true;
    }
  } else {
    if (input->array.empty()) {
      if (!backend->supports_text_batches()) {
        return json_error(400, "'input' must be a single string; batch input arrays are not supported by this backend");
      }
      return json_error(400, "'input' must not be an empty array");
    }
    if (input->array.front().type == json::Value::Type::String) {
      if (!backend->supports_text_batches()) {
        return json_error(400, "'input' must be a single string; batch input arrays are not supported by this backend");
      }
      raw_texts.reserve(input->array.size());
      for (std::size_t i = 0; i < input->array.size(); ++i) {
        if (input->array[i].type != json::Value::Type::String) {
          return json_error(400, "'input' string batch element at index " + std::to_string(i) +
                                 " must be a string");
        }
        raw_texts.push_back(input->array[i].string);
      }
    } else {
      std::vector<FlatPart> parts;
      int images = 0;
      for (const json::Value &entry : input->array) {
        FlatPart part;
        std::string flat_error;
        if (!parse_flat_part(entry, &part, &flat_error)) return json_error(400, flat_error);
        if (part.has_image) ++images;
        parts.push_back(part);
      }
      if (images == 0) {
        return json_error(400, "'input' array of flat objects must contain exactly one image in this build "
                               "(text-only multi-sample batches are not supported)");
      }
      if (images > 1) {
        return json_error(400, "'input' contains multiple images; only one image per flat request is supported in this "
                               "build (interleaved multi-image inputs are not implemented)");
      }
      for (const FlatPart &part : parts) {
        if (part.has_image) multimodal_request.image = part.image;
      }
      multimodal_request.text = canonical_multimodal_prompt(parts);
      multimodal = true;
    }
  }

  if (multimodal) {
    std::string source_error;
    if (!validate_image_source_reference(multimodal_request.image, &source_error)) {
      return json_error(400, source_error);
    }
  }

  const bool batch_text = !multimodal && input->type == json::Value::Type::Array;
  std::vector<EmbeddingVector> results;
  std::string backend_error;
  EmbedResultKind kind = EmbedResultKind::kInternalError;
  if (batch_text) {
    kind = backend->embed_raw_text_batch(raw_texts, &results, &backend_error);
  } else {
    results.resize(1);
    kind = multimodal ? backend->embed_multimodal(multimodal_request, &results[0], &backend_error)
                       : backend->embed_raw_text(raw_texts[0], &results[0], &backend_error);
  }
  if (kind == EmbedResultKind::kRejected) {
    return json_error(400, backend_error.empty() ? "embedding request rejected" : backend_error);
  }
  if (kind == EmbedResultKind::kNotImplemented) {
    return json_error(501, backend_error.empty() ? "multimodal input is not implemented in this build" : backend_error);
  }
  if (kind != EmbedResultKind::kOk) {
    return json_error(500, backend_error.empty() ? "embedding inference failed" : backend_error);
  }
  const std::size_t expected_results = multimodal ? std::size_t{1} : raw_texts.size();
  if (results.size() != expected_results) {
    return json_error(500, "embedding backend returned " + std::to_string(results.size()) +
                               " vectors for " + std::to_string(expected_results) + " samples");
  }

  std::vector<std::vector<float>> output_vectors(results.size());
  int64_t prompt_tokens = 0;
  for (std::size_t item = 0; item < results.size(); ++item) {
    const auto item_error = [&](int status, const std::string &message) {
      if (!batch_text) return json_error(status, message);
      return json_error(status, "batch element at index " + std::to_string(item) + ": " + message);
    };
    const EmbeddingVector &result = results[item];
    if (result.values.size() != metadata.default_dimensions) {
      return item_error(500, "model returned " + std::to_string(result.values.size()) +
                             " dimensions; expected " + std::to_string(metadata.default_dimensions));
    }
    for (const float value : result.values) {
      if (!std::isfinite(value)) return item_error(500, "model returned a non-finite embedding");
    }
    std::vector<float> output_values;
    if (metadata.normalization == "bf16_prefix" && requested_dimensions == metadata.default_dimensions) {
      // WeMM native pooling already applies bf16_prefix L2 normalization.
      double norm_squared = 0.0;
      for (const float value : result.values) {
        norm_squared += static_cast<double>(value) * static_cast<double>(value);
      }
      if (!(norm_squared > 0.0) || !std::isfinite(norm_squared)) {
        return item_error(500, "model output cannot be normalized: zero norm");
      }
      output_values = result.values;
    } else {
      // Official EmbeddingGemma 2 MRL rule: keep the leading d dimensions of the
      // native vector and L2-normalize them again before returning float32 values.
      std::string normalization_error;
      if (!normalize_mrl(result.values, requested_dimensions, &output_values, &normalization_error)) {
        return item_error(500, "model output cannot be normalized: " + normalization_error);
      }
    }
    if (result.token_count > static_cast<std::size_t>(std::numeric_limits<int64_t>::max() - prompt_tokens)) {
      return item_error(500, "batch token count exceeds the supported range");
    }
    prompt_tokens += static_cast<int64_t>(result.token_count);
    output_vectors[item] = std::move(output_values);
  }

  const int64_t tokens = prompt_tokens;
  std::string body;
  body.reserve(192 + output_vectors.size() * 48 + output_vectors.size() * requested_dimensions * 14);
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
          ",\"total_tokens\":" + std::to_string(tokens) + "},\"data\":[";
  for (std::size_t item = 0; item < output_vectors.size(); ++item) {
    if (item != 0) body.push_back(',');
    const std::vector<float> &output_values = output_vectors[item];
    body += "{\"object\":\"embedding\",\"index\":" + std::to_string(item) + ",\"embedding\":[";
    for (std::size_t i = 0; i < output_values.size(); ++i) {
      if (i != 0) body.push_back(',');
      std::string number;
      if (!format_float(output_values[i], &number)) {
        return json_error(500, "batch element at index " + std::to_string(item) + ": model returned a non-finite embedding");
      }
      body += number;
    }
    body += "]}";
  }
  body += "]}";
  return HttpResponse{200, "application/json", body};
}

}  // namespace ghostane
