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
#include "video_decode.h"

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
  bool has_video = false;
  std::string video;
  bool has_use_audio_in_video = false;
};

bool parse_flat_part(const json::Value &value, FlatPart *part, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  if (value.type != json::Value::Type::Object) {
    return fail("'input' array entries must be flat objects with 'text', 'image' and/or 'video' fields in this build");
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
    } else if (key == "video") {
      if (member.second.type != json::Value::Type::String) {
        if (member.second.type == json::Value::Type::Array) {
          return fail("multiple videos are not supported in this build; 'video' must be a single local video file path "
                      "or data:video/...;base64,... URI string");
        }
        return fail("'video' must be a string containing a local video file path or data:video/...;base64,... URI");
      }
      if (part->has_video) return fail("duplicate 'video' field in input object");
      part->has_video = true;
      part->video = member.second.string;
    } else if (key == "input_type") {
      if (member.second.type != json::Value::Type::String || member.second.string != "raw") {
        return fail("'input_type' inside input objects only supports 'raw' in this build");
      }
    } else if (key == "use_audio_in_video") {
      if (member.second.type != json::Value::Type::Boolean) {
        return fail("'use_audio_in_video' must be a boolean");
      }
      if (member.second.boolean) {
        return fail("'use_audio_in_video': true is not supported in this build; audio+video joint encoding is not "
                    "implemented yet (video requests encode sampled video frames only)");
      }
      part->has_use_audio_in_video = true;
    } else if (key == "audio") {
      return fail("'audio' input is not supported in this build; only text, one image or one video are supported");
    } else {
      return fail("unknown field '" + key + "' in input object");
    }
  }
  if (!part->has_text && !part->has_image && !part->has_video) {
    return fail("input object must contain 'text', 'image' and/or 'video'");
  }
  return true;
}

void append_piece(std::string *prompt, const std::string &piece) {
  if (piece.empty()) return;
  if (!prompt->empty() && prompt->back() != ' ') prompt->push_back(' ');
  *prompt += piece;
}

// Builds the canonical official prompt text for one flat single-media sample.
// Text containing the literal placeholder keeps that position; otherwise the
// single image/video placeholder is appended/spaced in part order.
std::string canonical_multimodal_prompt(const std::vector<FlatPart> &parts, const std::string &placeholder) {
  bool has_explicit_placeholder = false;
  for (const FlatPart &part : parts) {
    if (part.has_text && part.text.find(placeholder) != std::string::npos) has_explicit_placeholder = true;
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
    if ((placeholder == "<|image|>" && part.has_image) || (placeholder == "<|video|>" && part.has_video)) {
      append_piece(&prompt, placeholder);
    }
  }
  return prompt;
}

}  // namespace

std::optional<HttpResponse> handle_embedding_request(const HttpRequest &request,
                                                     const EmbeddingBackend *backend,
                                                     ReadinessState readiness,
                                                     const std::string &instance_alias) {
  const std::string path = request.path();
  if (path != "/v1/embeddings") return std::nullopt;
  if (request.method != "POST") {
    return json_error(405, "method not allowed: use POST /v1/embeddings");
  }
  if (backend == nullptr || readiness != ReadinessState::kReady) {
    if (readiness == ReadinessState::kLoading) return json_error(503, "model is loading");
    return json_error(503, "model not loaded: start the service with -m <model-directory>");
  }
  // T04: per-request metadata copy carrying this instance's alias. The engine
  // metadata and canonical model id (used by IndexSignature) are unchanged.
  ModelMetadata metadata = backend->metadata();
  if (!instance_alias.empty()) metadata.alias = instance_alias;
  const std::string served_model = exposed_model_id(metadata);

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
    return json_error(400, "'input' must be a string or a flat image/video object with optional text");
  }

  if (const json::Value *input_type = parsed->find("input_type")) {
    if (input_type->type != json::Value::Type::String) return json_error(400, "'input_type' must be a string");
    if (input_type->string != "raw") {
      return json_error(400, "'input_type' '" + input_type->string +
                               "' is not supported in this build; only 'raw' is supported (task prefixes are "
                               "not implemented)");
    }
  }

  std::string response_model = served_model;
  if (const json::Value *model = parsed->find("model")) {
    if (model->type != json::Value::Type::String || model->string.empty()) {
      return json_error(400, "'model' must be a non-empty string when present");
    }
    if (model->string != served_model) {
      std::string message = "model '" + model->string +
                            "' is not served by this instance; this instance only serves model '" +
                            served_model + "'";
      if (!metadata.alias.empty() && metadata.model != served_model) {
        message += " (instance alias '" + metadata.alias + "' for underlying model '" + metadata.model + "')";
      }
      message += "; each process binds one model at startup and never hot-switches models";
      return json_error(400, message);
    }
    response_model = served_model;
  }

  if (const json::Value *format = parsed->find("encoding_format")) {
    if (format->type != json::Value::Type::String) return json_error(400, "'encoding_format' must be a string");
    if (format->string != "float") {
      return json_error(400, "encoding_format '" + format->string +
                               "' is not supported; only 'float' is supported");
    }
  }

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

  // Parse text-only string input vs flat multimodal input. Batch arrays of
  // strings remain explicitly rejected in this build.
  bool multimodal = false;
  bool multimodal_is_video = false;
  MultimodalRequest multimodal_request;
  std::string raw_text;
  if (input->type == json::Value::Type::String) {
    raw_text = input->string;
  } else if (input->type == json::Value::Type::Object) {
    FlatPart part;
    std::string flat_error;
    if (!parse_flat_part(*input, &part, &flat_error)) return json_error(400, flat_error);
    if (part.has_image && part.has_video) {
      return json_error(400, "cannot mix 'image' and 'video' in one flat input in this build; send one media item per "
                             "embedding sample");
    }
    if (part.has_use_audio_in_video && !part.has_video) {
      return json_error(400, "'use_audio_in_video' requires a 'video' field");
    }
    if (!part.has_image && !part.has_video) {
      raw_text = part.text;
    } else {
      std::vector<FlatPart> parts = {part};
      if (part.has_video) {
        multimodal_request.video = part.video;
        multimodal_request.text = canonical_multimodal_prompt(parts, "<|video|>");
        multimodal_is_video = true;
      } else {
        multimodal_request.image = part.image;
        multimodal_request.text = canonical_multimodal_prompt(parts, "<|image|>");
      }
      multimodal = true;
    }
  } else {
    // Array input: batch string arrays and empty arrays keep the T03 wording;
    // arrays of flat objects express ordered text/image/video parts of one sample.
    if (input->array.empty() || input->array.front().type == json::Value::Type::String) {
      return json_error(400, "'input' must be a single string; batch input arrays are rejected in this build");
    }
    std::vector<FlatPart> parts;
    int images = 0;
    int videos = 0;
    for (const json::Value &entry : input->array) {
      FlatPart part;
      std::string flat_error;
      if (!parse_flat_part(entry, &part, &flat_error)) return json_error(400, flat_error);
      if (part.has_image) ++images;
      if (part.has_video) ++videos;
      parts.push_back(part);
    }
    if (images > 0 && videos > 0) {
      return json_error(400, "cannot mix 'image' and 'video' in one flat input in this build; send one media item per "
                             "embedding sample");
    }
    if (images == 0 && videos == 0) {
      return json_error(400, "'input' array of flat objects must contain exactly one image or video in this build "
                             "(text-only multi-sample batches are not supported)");
    }
    if (images > 1) {
      return json_error(400, "'input' contains multiple images; only one image per flat request is supported in this "
                             "build (interleaved multi-image inputs are not implemented)");
    }
    if (videos > 1) {
      return json_error(400, "'input' contains multiple videos; only one video per flat request is supported in this "
                             "build (interleaved multi-video inputs are not implemented)");
    }
    if (videos == 0) {
      bool flag_without_video = false;
      for (const FlatPart &part : parts) flag_without_video = flag_without_video || part.has_use_audio_in_video;
      if (flag_without_video) return json_error(400, "'use_audio_in_video' requires a 'video' field");
    }
    for (const FlatPart &part : parts) {
      if (part.has_image) multimodal_request.image = part.image;
      if (part.has_video) multimodal_request.video = part.video;
    }
    multimodal_is_video = videos > 0;
    multimodal_request.text = canonical_multimodal_prompt(parts, multimodal_is_video ? "<|video|>" : "<|image|>");
    multimodal = true;
  }

  if (multimodal) {
    std::string source_error;
    const bool source_ok = multimodal_is_video
                               ? validate_video_source_reference(multimodal_request.video, &source_error)
                               : validate_image_source_reference(multimodal_request.image, &source_error);
    if (!source_ok) {
      return json_error(400, source_error);
    }
  }

  EmbeddingVector result;
  std::string backend_error;
  EmbedResultKind kind = EmbedResultKind::kInternalError;
  if (multimodal) {
    kind = backend->embed_multimodal(multimodal_request, &result, &backend_error);
  } else {
    kind = backend->embed_raw_text(raw_text, &result, &backend_error);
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
