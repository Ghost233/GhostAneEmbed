#include "embedding_http.h"
#include "metrics.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "audio_decode.h"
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

enum class FlatMediaField { kImage, kAudio, kVideo };

struct FlatPart {
  bool has_text = false;
  std::string text;
  bool has_image = false;
  std::string image;
  bool has_input_type = false;
  TextInputType input_type = TextInputType::kRaw;
  bool has_audio = false;
  std::string audio;
  bool has_video = false;
  std::string video;
  bool has_use_audio_in_video = false;
  bool use_audio_in_video = false;
  // Media fields in the order they appeared in the flat object. Text always
  // precedes this part's media when building the canonical shared prompt.
  std::vector<FlatMediaField> media_order;
};

bool parse_text_input_type(const json::Value &value, TextInputType *out, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  if (value.type != json::Value::Type::String) {
    return fail("'input_type' must be a string choosing one of raw, query or document");
  }
  if (value.string == "raw") {
    *out = TextInputType::kRaw;
  } else if (value.string == "query") {
    *out = TextInputType::kQuery;
  } else if (value.string == "document") {
    *out = TextInputType::kDocument;
  } else {
    return fail("'input_type' '" + value.string +
                "' is not supported; supported values are raw, query and document");
  }
  return true;
}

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
          return fail("multiple images in one flat 'image' field are not supported; send each image as an "
                      "ordered input part or a messages image content part ('image' must be a single local path or "
                      "data:image/...;base64,... URI string)");
        }
        return fail("'image' must be a string containing a local image path or data:image/...;base64,... URI");
      }
      if (part->has_image) return fail("duplicate 'image' field in input object");
      part->has_image = true;
      part->image = member.second.string;
      part->media_order.push_back(FlatMediaField::kImage);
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
      part->media_order.push_back(FlatMediaField::kVideo);
    } else if (key == "input_type") {
      if (part->has_input_type) return fail("duplicate 'input_type' field in input object");
      std::string type_error;
      if (!parse_text_input_type(member.second, &part->input_type, &type_error)) {
        return fail(type_error + " inside input objects");
      }
      part->has_input_type = true;
    } else if (key == "use_audio_in_video") {
      if (member.second.type != json::Value::Type::Boolean) {
        return fail("'use_audio_in_video' must be a boolean");
      }
      part->has_use_audio_in_video = true;
      part->use_audio_in_video = member.second.boolean;
    } else if (key == "audio") {
      if (member.second.type != json::Value::Type::String) {
        if (member.second.type == json::Value::Type::Array) {
          return fail("multiple audio inputs are not supported in this build; 'audio' must be a single local path or "
                      "data:audio/...;base64,... URI string");
        }
        return fail("'audio' must be a string containing a local audio path or data:audio/...;base64,... URI");
      }
      if (part->has_audio) return fail("duplicate 'audio' field in input object");
      part->has_audio = true;
      part->audio = member.second.string;
      part->media_order.push_back(FlatMediaField::kAudio);
    } else {
      return fail("unknown field '" + key + "' in input object");
    }
  }
  if (!part->has_text && !part->has_image && !part->has_audio && !part->has_video) {
    return fail("input object must contain 'text', 'image', 'audio' and/or 'video'");
  }
  return true;
}

void append_piece(std::string *prompt, const std::string &piece) {
  if (piece.empty()) return;
  if (!prompt->empty() && prompt->back() != ' ') prompt->push_back(' ');
  *prompt += piece;
}

struct SharedMediaPrompt {
  std::string text;
  std::vector<MultimodalMediaItem> media;
};

// T38: builds one canonical shared prompt for all media in one embedding
// sample. Text keeps an explicit literal placeholder at its exact position;
// otherwise each media placeholder is appended after the text of the flat
// part that owns it, in media-field order. use_audio_in_video=true contributes
// <|audio|> immediately after its <|video|> marker for the video's audio track.
SharedMediaPrompt canonical_shared_media_prompt(const std::vector<FlatPart> &parts) {
  bool explicit_placeholder[3] = {false, false, false};
  for (const FlatPart &part : parts) {
    if (!part.has_text) continue;
    if (part.text.find("<|image|>") != std::string::npos) explicit_placeholder[0] = true;
    if (part.text.find("<|audio|>") != std::string::npos) explicit_placeholder[1] = true;
    if (part.text.find("<|video|>") != std::string::npos) explicit_placeholder[2] = true;
  }
  SharedMediaPrompt out;
  for (const FlatPart &part : parts) {
    if (part.has_text) append_piece(&out.text, part.text);
    for (const FlatMediaField field : part.media_order) {
      switch (field) {
        case FlatMediaField::kImage:
          if (!explicit_placeholder[0]) append_piece(&out.text, "<|image|>");
          out.media.push_back(MultimodalMediaItem{MultimodalMediaKind::kImage, part.image});
          break;
        case FlatMediaField::kAudio:
          if (!explicit_placeholder[1]) append_piece(&out.text, "<|audio|>");
          out.media.push_back(MultimodalMediaItem{MultimodalMediaKind::kAudio, part.audio});
          break;
        case FlatMediaField::kVideo:
          if (!explicit_placeholder[2]) append_piece(&out.text, "<|video|>");
          out.media.push_back(MultimodalMediaItem{MultimodalMediaKind::kVideo, part.video});
          if (part.has_use_audio_in_video && part.use_audio_in_video) {
            if (!explicit_placeholder[1]) append_piece(&out.text, "<|audio|>");
            out.media.push_back(MultimodalMediaItem{MultimodalMediaKind::kAudioInVideo, part.video});
          }
          break;
      }
    }
  }
  return out;
}

void apply_shared_media_prompt(const SharedMediaPrompt &shared, MultimodalRequest *request) {
  request->text = shared.text;
  request->media = shared.media;
  for (const MultimodalMediaItem &item : shared.media) {
    switch (item.kind) {
      case MultimodalMediaKind::kImage:
        request->image = item.source;
        request->images.push_back(item.source);
        break;
      case MultimodalMediaKind::kAudio:
        request->audio = item.source;
        break;
      case MultimodalMediaKind::kVideo:
        request->video = item.source;
        break;
      case MultimodalMediaKind::kAudioInVideo:
        break;
    }
  }
}

// T35: canonical image prompt for one or more ordered images. Without explicit
// <|image|> placeholders every image part contributes its placeholder at the
// exact part position (after that part's text); with explicit placeholders the
// text keeps them and the placeholder count must equal the image count so each
// image maps to its own position in order.
bool build_image_prompt(const std::vector<FlatPart> &parts, std::size_t image_count, std::string *prompt,
                        std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  if (image_count == 0) return fail("image prompt requires at least one image part");
  bool has_explicit_placeholder = false;
  for (const FlatPart &part : parts) {
    if (part.has_text && part.text.find("<|image|>") != std::string::npos) has_explicit_placeholder = true;
  }
  prompt->clear();
  if (has_explicit_placeholder) {
    for (const FlatPart &part : parts) {
      if (part.has_text) append_piece(prompt, part.text);
    }
    std::size_t found = 0;
    for (std::size_t at = prompt->find("<|image|>"); at != std::string::npos;
         at = prompt->find("<|image|>", at + 9)) {
      ++found;
    }
    if (found != image_count) {
      return fail("explicit <|image|> placeholder count (" + std::to_string(found) +
                  ") must match the number of images (" + std::to_string(image_count) +
                  ") so every image keeps its position in order");
    }
    return true;
  }
  for (const FlatPart &part : parts) {
    if (part.has_text) append_piece(prompt, part.text);
    if (part.has_image) append_piece(prompt, "<|image|>");
  }
  return true;
}

// T43b: canonical prompt for one sample with any ordered mix of images, audio
// sources and text. Explicit <|image|>/<|audio|> placeholders keep their text
// positions (and their counts must match the ordered sources); otherwise each
// part's placeholders are appended after its text in media-field order. The
// returned media list is emitted in exact placeholder order so the backend can
// render native blocks and project every source in that same order.
bool build_interleaved_media_prompt(const std::vector<FlatPart> &parts, std::string *prompt,
                                    std::vector<MultimodalMediaItem> *media, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  for (const FlatPart &part : parts) {
    if (part.has_video) {
      return fail("video is not supported in the image/audio/text interleaved prompt builder");
    }
  }
  static const std::string kImageMarker = "<|image|>";
  static const std::string kAudioMarker = "<|audio|>";
  std::vector<std::string> image_sources;
  std::vector<std::string> audio_sources;
  bool explicit_image = false;
  bool explicit_audio = false;
  for (const FlatPart &part : parts) {
    if (part.has_image) image_sources.push_back(part.image);
    if (part.has_audio) audio_sources.push_back(part.audio);
    if (!part.has_text) continue;
    if (part.text.find(kImageMarker) != std::string::npos) explicit_image = true;
    if (part.text.find(kAudioMarker) != std::string::npos) explicit_audio = true;
  }
  auto count_markers = [](const std::string &text, const std::string &marker) {
    std::size_t count = 0;
    for (std::size_t at = text.find(marker); at != std::string::npos;
         at = text.find(marker, at + marker.size())) {
      ++count;
    }
    return count;
  };
  std::size_t found_images = 0, found_audios = 0;
  for (const FlatPart &part : parts) {
    if (!part.has_text) continue;
    found_images += count_markers(part.text, kImageMarker);
    found_audios += count_markers(part.text, kAudioMarker);
  }
  if (explicit_image && found_images != image_sources.size()) {
    return fail("explicit <|image|> placeholder count (" + std::to_string(found_images) +
                ") must match the number of images (" + std::to_string(image_sources.size()) +
                ") so every image keeps its position in order");
  }
  if (explicit_audio && found_audios != audio_sources.size()) {
    return fail("explicit <|audio|> placeholder count (" + std::to_string(found_audios) +
                ") must match the number of audio sources (" + std::to_string(audio_sources.size()) +
                ") so every audio keeps its position in order");
  }
  std::string built;
  for (const FlatPart &part : parts) {
    if (part.has_text) append_piece(&built, part.text);
    if (part.media_order.empty()) {
      if (part.has_image && !explicit_image) append_piece(&built, kImageMarker);
      if (part.has_audio && !explicit_audio) append_piece(&built, kAudioMarker);
      continue;
    }
    for (const FlatMediaField field : part.media_order) {
      if (field == FlatMediaField::kImage && !explicit_image) append_piece(&built, kImageMarker);
      else if (field == FlatMediaField::kAudio && !explicit_audio) append_piece(&built, kAudioMarker);
      else if (field == FlatMediaField::kVideo) {
        return fail("video is not supported in the image/audio/text interleaved prompt builder");
      }
    }
  }
  std::vector<MultimodalMediaItem> ordered;
  std::size_t image_cursor = 0, audio_cursor = 0;
  for (std::size_t pos = 0; pos < built.size();) {
    const std::size_t next_image = built.find(kImageMarker, pos);
    const std::size_t next_audio = built.find(kAudioMarker, pos);
    if (next_image == std::string::npos && next_audio == std::string::npos) break;
    if (next_image != std::string::npos && (next_audio == std::string::npos || next_image < next_audio)) {
      if (image_cursor >= image_sources.size()) {
        return fail("canonical prompt contains more <|image|> placeholders than image sources");
      }
      ordered.push_back(MultimodalMediaItem{MultimodalMediaKind::kImage, image_sources[image_cursor++]});
      pos = next_image + kImageMarker.size();
    } else {
      if (audio_cursor >= audio_sources.size()) {
        return fail("canonical prompt contains more <|audio|> placeholders than audio sources");
      }
      ordered.push_back(MultimodalMediaItem{MultimodalMediaKind::kAudio, audio_sources[audio_cursor++]});
      pos = next_audio + kAudioMarker.size();
    }
  }
  if (image_cursor != image_sources.size() || audio_cursor != audio_sources.size()) {
    return fail("canonical prompt placeholder count does not match ordered media sources (" +
                std::to_string(image_cursor) + "/" + std::to_string(image_sources.size()) + " images, " +
                std::to_string(audio_cursor) + "/" + std::to_string(audio_sources.size()) + " audio sources)");
  }
  if (prompt) *prompt = std::move(built);
  if (media) *media = std::move(ordered);
  return true;
}

void apply_ordered_media(const std::vector<MultimodalMediaItem> &ordered, MultimodalRequest *request) {
  request->media = ordered;
  request->images.clear();
  request->image.clear();
  request->audio.clear();
  request->video.clear();
  std::size_t audio_items = 0;
  for (const MultimodalMediaItem &item : ordered) {
    switch (item.kind) {
      case MultimodalMediaKind::kImage:
        request->images.push_back(item.source);
        break;
      case MultimodalMediaKind::kAudio:
        ++audio_items;
        break;
      case MultimodalMediaKind::kVideo:
        request->video = item.source;
        break;
      case MultimodalMediaKind::kAudioInVideo:
        break;
    }
  }
  if (request->images.size() == 1) request->image = request->images.front();
  if (audio_items == 1) {
    for (const MultimodalMediaItem &item : ordered) {
      if (item.kind == MultimodalMediaKind::kAudio) {
        request->audio = item.source;
        break;
      }
    }
  }
}

struct SamplePlan {
  bool multimodal = false;
  std::string text;
  std::vector<std::string> images;
  std::string audio;
  std::string video;
  // T43b: ordered image/audio media list in exact placeholder order.
  std::vector<MultimodalMediaItem> media;
  bool audio_in_video = false;
  TextInputType input_type = TextInputType::kRaw;
  bool has_input_type = false;
};

struct MessageGroupPlan {
  std::string prompt;
  std::vector<std::string> images;
  std::vector<MultimodalMediaItem> media;
  bool has_media() const { return !media.empty() || !images.empty(); }
  bool has_images() const { return !images.empty(); }
};

struct MessagesInput {
  std::vector<MessageGroupPlan> groups;
  bool batch = false;
  bool any_media = false;
};

bool is_supported_message_role(const std::string &role) {
  return role == "system" || role == "developer" || role == "user" || role == "assistant" || role == "tool";
}

// T33/T35: ordered messages content. Text parts keep their T33 single-space
// joining; image parts (type "image" with an "image" source, or the standard
// OpenAI-style "image_url" with a string/{"url"} source) insert one <|image|>
// placeholder at their exact content position. Images remain in content order
// for the model driver. Other media parts stay explicitly unsupported here.
bool collect_message_content_parts(const json::Value &content, const std::string &where,
                                   bool allow_audio, std::vector<FlatPart> *parts,
                                   std::vector<std::string> *images, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  if (content.type == json::Value::Type::String) {
    FlatPart part;
    part.has_text = true;
    part.text = content.string;
    parts->push_back(std::move(part));
    return true;
  }
  if (content.type != json::Value::Type::Array) {
    return fail(where + ": 'content' must be a string or an array of ordered content parts");
  }
  if (content.array.empty()) return fail(where + ": 'content' array must not be empty");
  for (std::size_t i = 0; i < content.array.size(); ++i) {
    const json::Value &part = content.array[i];
    const std::string part_where = where + " content part " + std::to_string(i);
    if (part.type != json::Value::Type::Object) {
      return fail(part_where + " must be an object with a string 'type'");
    }
    const json::Value *type = part.find("type");
    if (type == nullptr || type->type != json::Value::Type::String || type->string.empty()) {
      return fail(part_where + " must contain a non-empty string 'type'");
    }
    if (type->string == "text") {
      const json::Value *text = nullptr;
      for (const auto &member : part.object) {
        if (member.first == "type") continue;
        if (member.first == "text") {
          if (member.second.type != json::Value::Type::String) {
            return fail("'text' in " + part_where + " must be a string");
          }
          text = &member.second;
        } else {
          return fail("unknown field '" + member.first + "' in " + part_where);
        }
      }
      if (text == nullptr) return fail(part_where + " of type 'text' requires a string 'text' field");
      FlatPart flat;
      flat.has_text = true;
      flat.text = text->string;
      parts->push_back(std::move(flat));
      continue;
    }
    if (type->string == "image" || type->string == "image_url") {
      const std::string field = type->string == "image" ? "image" : "image_url";
      std::string source;
      bool have_source = false;
      for (const auto &member : part.object) {
        if (member.first == "type") continue;
        if (member.first != field) {
          return fail("unknown field '" + member.first + "' in " + part_where);
        }
        if (field == "image") {
          if (member.second.type != json::Value::Type::String) {
            if (member.second.type == json::Value::Type::Array) {
              return fail("multiple images in one messages image part are not supported in this build; use one "
                          "ordered image content part per image");
            }
            return fail("'image' in " + part_where +
                        " must be a string containing a local image path or data:image/...;base64,... URI");
          }
          source = member.second.string;
          have_source = true;
          continue;
        }
        // image_url: OpenAI-style {"image_url":{"url":"..."}} or a plain string.
        const json::Value &image_url = member.second;
        if (image_url.type == json::Value::Type::String) {
          source = image_url.string;
          have_source = true;
          continue;
        }
        if (image_url.type != json::Value::Type::Object) {
          return fail("'image_url' in " + part_where + " must be a string or an object with a string 'url'");
        }
        const json::Value *url = nullptr;
        for (const auto &url_member : image_url.object) {
          if (url_member.first != "url") {
            return fail("unknown field '" + url_member.first + "' in 'image_url' of " + part_where);
          }
          if (url_member.second.type != json::Value::Type::String) {
            return fail("'url' in 'image_url' of " + part_where + " must be a string");
          }
          url = &url_member.second;
        }
        if (url == nullptr) return fail(part_where + " of type 'image_url' requires 'image_url.url'");
        source = url->string;
        have_source = true;
      }
      if (!have_source) {
        return fail(part_where + " of type '" + type->string + "' requires a string '" + field + "' field");
      }
      FlatPart flat;
      flat.has_image = true;
      flat.image = source;
      flat.media_order.push_back(FlatMediaField::kImage);
      parts->push_back(std::move(flat));
      images->push_back(std::move(source));
      continue;
    }
    if (type->string == "audio" || type->string == "input_audio") {
      if (!allow_audio) {
        return fail("unsupported content part type '" + type->string + "' in " + where +
                    ": ordered messages support text and image parts only in this build; audio and video parts are "
                    "not implemented for messages");
      }
      const std::string field = type->string == "audio" ? "audio" : "input_audio";
      std::string source;
      bool have_source = false;
      for (const auto &member : part.object) {
        if (member.first == "type") continue;
        if (member.first != field) {
          return fail("unknown field '" + member.first + "' in " + part_where);
        }
        if (type->string == "audio") {
          if (member.second.type != json::Value::Type::String) {
            return fail("'audio' in " + part_where +
                        " must be a string containing a local audio path or data:audio/...;base64,... URI");
          }
          source = member.second.string;
          have_source = true;
          continue;
        }
        if (member.second.type == json::Value::Type::String) {
          source = member.second.string;
          have_source = true;
          continue;
        }
        if (member.second.type != json::Value::Type::Object) {
          return fail("'input_audio' in " + part_where +
                      " must be a string or an object with 'url', 'path' or 'data' and 'format'");
        }
        bool has_url = false, has_path = false, has_data = false, has_format = false;
        std::string url, path, data, format;
        for (const auto &sub : member.second.object) {
          if (sub.first == "url" || sub.first == "path" || sub.first == "data" || sub.first == "format") {
            if (sub.second.type != json::Value::Type::String) {
              return fail("'" + sub.first + "' in 'input_audio' of " + part_where + " must be a string");
            }
            if (sub.first == "url") { url = sub.second.string; has_url = true; }
            else if (sub.first == "path") { path = sub.second.string; has_path = true; }
            else if (sub.first == "data") { data = sub.second.string; has_data = true; }
            else { format = sub.second.string; has_format = true; }
          } else {
            return fail("unknown field '" + sub.first + "' in 'input_audio' of " + part_where);
          }
        }
        if (has_data) {
          if (has_url || has_path) {
            return fail("'input_audio' in " + part_where + " cannot combine 'data' with 'url' or 'path'");
          }
          if (!has_format || format.empty()) {
            return fail("'input_audio' in " + part_where + " with 'data' requires a non-empty 'format'");
          }
          bool safe_format = true;
          for (const char ch : format) {
            if (!((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') ||
                  ch == '+' || ch == '-' || ch == '.')) {
              safe_format = false;
              break;
            }
          }
          if (!safe_format) {
            return fail("'input_audio.format' in " + part_where + " contains unsupported characters");
          }
          if (data.rfind("data:audio/", 0) == 0) {
            source = data;
          } else {
            source = "data:audio/" + format + ";base64," + data;
          }
          have_source = true;
          continue;
        }
        if (has_url && has_path) {
          return fail("'input_audio' in " + part_where + " cannot contain both 'url' and 'path'");
        }
        if (has_url || has_path) {
          source = has_url ? url : path;
          have_source = true;
          continue;
        }
        return fail("'input_audio' in " + part_where + " requires 'url', 'path' or 'data' with 'format'");
      }
      if (!have_source) {
        return fail(part_where + " of type '" + type->string + "' requires a string '" + field + "' field");
      }
      FlatPart flat;
      flat.has_audio = true;
      flat.audio = source;
      flat.media_order.push_back(FlatMediaField::kAudio);
      parts->push_back(std::move(flat));
      continue;
    }
    if (allow_audio) {
      return fail("unsupported content part type '" + type->string + "' in " + where +
                  ": ordered messages support text, image and audio parts in this build; video and file parts are "
                  "not implemented for messages");
    }
    return fail("unsupported content part type '" + type->string + "' in " + where +
                ": ordered messages support text and image parts only in this build; audio and video parts are "
                "not implemented for messages");
  }
  return true;
}

bool parse_messages_group(const json::Value &group, const std::string &where, bool allow_audio,
                          bool interleaved_media,
                          MessageGroupPlan *out, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  if (group.type != json::Value::Type::Array) {
    return fail(where + " must be an array of {role, content} message objects");
  }
  if (group.array.empty()) return fail(where + " must not be empty");
  std::vector<FlatPart> parts;
  std::vector<std::string> images;
  for (std::size_t m = 0; m < group.array.size(); ++m) {
    const json::Value &message = group.array[m];
    const std::string message_where = where + " message " + std::to_string(m);
    if (message.type != json::Value::Type::Object) {
      return fail(message_where + " must be an object with 'role' and 'content'");
    }
    const json::Value *role = nullptr;
    const json::Value *content = nullptr;
    for (const auto &member : message.object) {
      if (member.first == "role") {
        role = &member.second;
      } else if (member.first == "content") {
        content = &member.second;
      } else {
        return fail("unknown field '" + member.first + "' in " + message_where +
                    "; only 'role' and 'content' are supported");
      }
    }
    if (role == nullptr) return fail(message_where + " is missing required 'role'");
    if (role->type != json::Value::Type::String || role->string.empty()) {
      return fail(message_where + ": 'role' must be a non-empty string");
    }
    if (!is_supported_message_role(role->string)) {
      return fail(message_where + ": unsupported 'role' '" + role->string +
                  "'; supported roles are system, developer, user, assistant and tool");
    }
    if (content == nullptr) return fail(message_where + " is missing required 'content'");
    if (!collect_message_content_parts(*content, message_where, allow_audio, &parts, &images, error)) {
      return false;
    }
  }
  bool any_media = false;
  bool any_audio = false;
  for (const FlatPart &part : parts) {
    if (part.has_image || part.has_audio) any_media = true;
    if (part.has_audio) any_audio = true;
  }
  std::string prompt;
  if (!any_media) {
    for (const FlatPart &part : parts) append_piece(&prompt, part.text);
    if (prompt.empty()) return fail(where + " must contain non-empty text content");
    out->prompt = std::move(prompt);
    return true;
  }
  if (!interleaved_media && !any_audio) {
    std::string prompt_error;
    if (!build_image_prompt(parts, images.size(), &prompt, &prompt_error)) {
      return fail(where + ": " + prompt_error);
    }
    out->prompt = std::move(prompt);
    out->images = std::move(images);
    return true;
  }
  std::vector<MultimodalMediaItem> media;
  std::string prompt_error;
  if (!build_interleaved_media_prompt(parts, &prompt, &media, &prompt_error)) {
    return fail(where + ": " + prompt_error);
  }
  out->prompt = std::move(prompt);
  out->images.clear();
  for (const MultimodalMediaItem &item : media) {
    if (item.kind == MultimodalMediaKind::kImage) out->images.push_back(item.source);
  }
  out->media = std::move(media);
  return true;
}

// T33/T35: messages may be one message-list group ([{role, content}, ...]) or a
// nested batch of independent message-list groups ([[{role, content}, ...], ...]).
// Each group becomes one embedding sample; message and content segment counts
// never become sample counts. A group with image content parts is one
// interleaved multi-image sample; text-only groups keep the exact T33 path.
bool parse_messages(const json::Value &messages, bool allow_audio, bool interleaved_media,
                    MessagesInput *out,
                    std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  out->groups.clear();
  out->batch = false;
  out->any_media = false;
  if (messages.type != json::Value::Type::Array) {
    return fail("'messages' must be an array of {role, content} message objects (one group) or an array of "
                "message-list groups (batch)");
  }
  if (messages.array.empty()) {
    return fail("'messages' must not be an empty array; send one non-empty message-list group or a non-empty "
                "array of groups");
  }
  const json::Value::Type first = messages.array.front().type;
  if (first == json::Value::Type::Object) {
    for (const json::Value &entry : messages.array) {
      if (entry.type != json::Value::Type::Object) {
        return fail("'messages' must not mix message objects and nested message-list groups");
      }
    }
    MessageGroupPlan group;
    if (!parse_messages_group(messages, "'messages'", allow_audio, interleaved_media, &group, error)) return false;
    out->any_media = group.has_media();
    out->groups.push_back(std::move(group));
    return true;
  }
  if (first == json::Value::Type::Array) {
    out->batch = true;
    out->groups.reserve(messages.array.size());
    for (std::size_t g = 0; g < messages.array.size(); ++g) {
      const json::Value &group = messages.array[g];
      const std::string where = "'messages' group " + std::to_string(g);
      if (group.type != json::Value::Type::Array) {
        return fail("'messages' must not mix message objects and nested message-list groups; " + where +
                    " is not an array");
      }
      MessageGroupPlan plan;
      if (!parse_messages_group(group, where, allow_audio, interleaved_media, &plan, error)) return false;
      out->any_media = out->any_media || plan.has_media();
      out->groups.push_back(std::move(plan));
    }
    return true;
  }
  return fail("'messages' entries must be {role, content} message objects (one group) or arrays of message "
              "objects (batch)");
}



}  // namespace

EmbedResultKind EmbeddingBackend::embed_text_batch(const std::vector<TextRequest> &requests,
                                                   std::vector<EmbeddingVector> *out,
                                                   std::string *error) const {
  if (out == nullptr) {
    if (error) *error = "null text batch embedding output";
    return EmbedResultKind::kInternalError;
  }
  out->clear();
  out->reserve(requests.size());
  for (std::size_t i = 0; i < requests.size(); ++i) {
    EmbeddingVector item;
    std::string item_error;
    const EmbedResultKind kind = embed_text(requests[i], &item, &item_error);
    if (kind != EmbedResultKind::kOk) {
      out->clear();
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

EmbedResultKind EmbeddingBackend::embed_raw_text_batch(const std::vector<std::string> &texts,
                                                    std::vector<EmbeddingVector> *out,
                                                    std::string *error,
                                                    std::size_t dimensions) const {
  // Compatibility wrapper over the task-aware batch seam: raw strings become
  // ordered raw TextRequests with the homogeneous validated MRL width.
  std::vector<TextRequest> requests;
  requests.reserve(texts.size());
  for (const std::string &text : texts) {
    TextRequest request;
    request.text = text;
    request.input_type = TextInputType::kRaw;
    request.dimensions = dimensions;
    requests.push_back(std::move(request));
  }
  return embed_text_batch(requests, out, error);
}

std::optional<HttpResponse> handle_embedding_request(const HttpRequest &request,
                                                     const EmbeddingBackend *backend,
                                                     ReadinessState readiness,
                                                     const std::string &instance_alias,
                                                     RequestTimer *timer) {
  const std::string path = request.path();
  if (path != "/v1/embeddings") return std::nullopt;
  if (request.method != "POST") {
    return json_error(405, "method not allowed: use POST /v1/embeddings");
  }
  if (backend == nullptr || readiness != ReadinessState::kReady) {
    if (readiness == ReadinessState::kLoading) return json_error(503, "model is loading");
    return json_error(503, "model not loaded: start the service with -m <model-directory>");
  }
  if (timer != nullptr) timer->embedding_stage(EmbeddingStage::kPreparing);
  // T04: per-request metadata copy carrying this instance's alias. The engine
  // metadata and canonical model id (used by IndexSignature) are unchanged.
  ModelMetadata metadata = backend->metadata_copy();
  if (!instance_alias.empty()) metadata.alias = instance_alias;
  const std::string served_model = exposed_model_id(metadata);

  std::string parse_error;
  const std::optional<json::Value> parsed = json::parse(request.body, &parse_error);
  if (!parsed.has_value()) return json_error(400, "invalid JSON: " + parse_error);
  if (parsed->type != json::Value::Type::Object) return json_error(400, "request body must be a JSON object");

  for (const auto &member : parsed->object) {
    const std::string &key = member.first;
    if (key == "input" || key == "messages" || key == "model" || key == "encoding_format" ||
        key == "input_type" || key == "prompt_name" || key == "dimensions" || key == "pooling") {
      continue;
    }
    return json_error(400, "unknown field '" + key + "'");
  }

  const json::Value *input = parsed->find("input");
  const json::Value *messages = parsed->find("messages");
  if (input != nullptr && messages != nullptr) {
    return json_error(400, "'input' and 'messages' are mutually exclusive; provide exactly one of them in a "
                           "single request");
  }
  if (input == nullptr && messages == nullptr) {
    return json_error(400, "one of 'input' or 'messages' is required and must be provided; 'input' and 'messages' "
                           "are mutually exclusive");
  }

  // T05b: per-request pooling may only restate the model's fixed native
  // strategy; any other value would change embedding semantics and is refused
  // with an explicit 400 before reaching the backend.
  if (const json::Value *pooling = parsed->find("pooling")) {
    if (pooling->type != json::Value::Type::String) {
      return json_error(400, "'pooling' must be a string when present");
    }
    if (pooling->string != metadata.pooling) {
      std::string message = "pooling value '" + pooling->string +
                            "' is rejected: it changes model pooling semantics; model '" + metadata.model +
                            "' only supports its native '" + metadata.pooling + "' pooling";
      if (!metadata.pooling_marker.empty()) {
        message += " over the final " + metadata.pooling_marker + " token (token id " +
                   std::to_string(metadata.pooling_marker_token_id) + ")";
      }
      message += "; omit 'pooling' or send the same native value";
      return json_error(400, message);
    }
  }

  if (input != nullptr && input->type != json::Value::Type::String && input->type != json::Value::Type::Object &&
      input->type != json::Value::Type::Array) {
    return json_error(400, "'input' must be a string or a flat image/video object with optional text");
  }

  bool has_top_input_type = false;
  TextInputType top_input_type = TextInputType::kRaw;
  if (const json::Value *input_type = parsed->find("input_type")) {
    has_top_input_type = true;
    std::string input_type_error;
    if (!parse_text_input_type(*input_type, &top_input_type, &input_type_error)) {
      return json_error(400, input_type_error);
    }
  }
  std::string prompt_name;
  if (const json::Value *prompt = parsed->find("prompt_name")) {
    if (prompt->type != json::Value::Type::String || prompt->string.empty()) {
      return json_error(400, "'prompt_name' must be a non-empty string naming a configured model prompt");
    }
    prompt_name = prompt->string;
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

  const bool interleaved_backend = backend->supports_interleaved_media();
  const bool ordered_message_audio = backend->supports_ordered_message_audio();
  MessagesInput messages_input;
  if (messages != nullptr) {
    std::string messages_error;
    if (!parse_messages(*messages, ordered_message_audio, interleaved_backend, &messages_input,
                        &messages_error)) {
      return json_error(400, messages_error);
    }
  }

  // Parse text-only string input vs flat / ordered / mixed-batch multimodal
  // input. Arrays of strings are independent raw-text samples. Arrays of flat
  // objects form one ordered multimodal document (T34/T35) with one vector;
  // an all-text object array is an ordered text sample batch. Arrays mixing
  // strings and flat objects are independent samples in input order (T35).
  bool multimodal = false;
  MultimodalRequest multimodal_request;
  multimodal_request.dimensions = requested_dimensions;
  std::vector<std::string> raw_texts;
  TextInputType effective_input_type = top_input_type;
  bool non_raw_part_input_type = false;
  bool batch_text = false;
  bool use_general = false;
  std::vector<SamplePlan> general_samples;
  std::size_t expected_samples = 0;

  // Converts one flat object into an independent sample for mixed / object
  // batches. The object may be text-only or carry one media kind; interleaved
  // multi-image documents are expressed as an all-object ordered part array.
  auto plan_flat_sample = [&](const FlatPart &part, SamplePlan *sample, std::string *sample_error) -> bool {
    auto fail = [&](const std::string &message) {
      if (sample_error) *sample_error = message;
      return false;
    };
    const int media_kinds = (part.has_image ? 1 : 0) + (part.has_audio ? 1 : 0) + (part.has_video ? 1 : 0);
    if (media_kinds > 1) {
      if (part.has_image && part.has_video) {
        return fail("cannot mix 'image' and 'video' in one flat input in this build; send one media item per "
                    "embedding sample");
      }
      if (part.has_audio && part.has_video) {
        return fail("cannot mix 'audio' and 'video' in one flat input in this build; send one media item per "
                    "embedding sample");
      }
      if (!interleaved_backend) {
        return fail("simultaneous audio and image inputs are not supported in this build; send audio-only, "
                    "audio+text, image-only or image+text requests");
      }
    }
    if (part.has_use_audio_in_video && !part.has_video) return fail("'use_audio_in_video' requires a 'video' field");
    if (!part.has_video && (part.has_image || part.has_audio)) {
      if (part.has_input_type && part.input_type != TextInputType::kRaw) non_raw_part_input_type = true;
      sample->multimodal = true;
      if (interleaved_backend) {
        std::string prompt_error;
        if (!build_interleaved_media_prompt({part}, &sample->text, &sample->media, &prompt_error)) {
          return fail(prompt_error);
        }
        std::size_t audio_items = 0;
        std::string single_audio;
        for (const MultimodalMediaItem &item : sample->media) {
          if (item.kind == MultimodalMediaKind::kImage) {
            sample->images.push_back(item.source);
          } else if (item.kind == MultimodalMediaKind::kAudio) {
            ++audio_items;
            single_audio = item.source;
          }
        }
        if (audio_items == 1) sample->audio = single_audio;
        return true;
      }
      if (part.has_audio) {
        sample->audio = part.audio;
        sample->text = canonical_shared_media_prompt({part}).text;
        return true;
      }
      sample->images = {part.image};
      std::string prompt_error;
      if (!build_image_prompt({part}, 1, &sample->text, &prompt_error)) return fail(prompt_error);
      return true;
    }
    if (part.has_video) {
      if (part.has_input_type && part.input_type != TextInputType::kRaw) non_raw_part_input_type = true;
      sample->multimodal = true;
      sample->video = part.video;
      sample->audio_in_video = part.has_use_audio_in_video && part.use_audio_in_video;
      sample->text = canonical_shared_media_prompt({part}).text;
      return true;
    }
    sample->multimodal = false;
    sample->text = part.text;
    sample->input_type = top_input_type;
    if (part.has_input_type) {
      if (has_top_input_type && top_input_type != part.input_type) {
        return fail("'input_type' inside the input object conflicts with the top-level 'input_type'");
      }
      sample->input_type = part.input_type;
      sample->has_input_type = true;
    }
    return true;
  };

  if (messages != nullptr) {
    if (!messages_input.any_media) {
      // T33 text-only messages keep the exact prior text-batch path.
      raw_texts.reserve(messages_input.groups.size());
      for (const MessageGroupPlan &group : messages_input.groups) raw_texts.push_back(group.prompt);
      batch_text = messages_input.batch;
    } else {
      use_general = true;
      batch_text = messages_input.batch;
      general_samples.reserve(messages_input.groups.size());
      for (const MessageGroupPlan &group : messages_input.groups) {
        SamplePlan sample;
        sample.text = group.prompt;
        if (group.has_media()) {
          sample.multimodal = true;
          if (interleaved_backend || !group.media.empty()) {
            sample.media = group.media;
            std::size_t audio_items = 0;
            std::string single_audio;
            for (const MultimodalMediaItem &item : group.media) {
              if (item.kind == MultimodalMediaKind::kImage) sample.images.push_back(item.source);
              else if (item.kind == MultimodalMediaKind::kAudio) { ++audio_items; single_audio = item.source; }
            }
            if (audio_items == 1) sample.audio = single_audio;
          } else {
            sample.images = group.images;
          }
        } else {
          sample.input_type = top_input_type;
        }
        general_samples.push_back(std::move(sample));
      }
    }
  } else if (input->type == json::Value::Type::String) {
    raw_texts.push_back(input->string);
  } else if (input->type == json::Value::Type::Object) {
    FlatPart part;
    std::string flat_error;
    if (!parse_flat_part(*input, &part, &flat_error)) return json_error(400, flat_error);
    if (part.has_use_audio_in_video && !part.has_video) {
      return json_error(400, "'use_audio_in_video' requires a 'video' field");
    }
    if (part.has_use_audio_in_video && part.use_audio_in_video && part.has_audio) {
      return json_error(400, "'use_audio_in_video': true reads the audio track from the 'video' source; omit the "
                             "separate 'audio' field");
    }
    if (part.has_input_type && part.input_type != TextInputType::kRaw) non_raw_part_input_type = true;
    if (part.media_order.empty()) {
      raw_texts.push_back(part.text);
      if (part.has_input_type) {
        if (has_top_input_type && top_input_type != part.input_type) {
          return json_error(400, "'input_type' inside the input object conflicts with the top-level 'input_type'");
        }
        effective_input_type = part.input_type;
      }
    } else if (interleaved_backend && !part.has_video) {
      std::string prompt_error;
      if (!build_interleaved_media_prompt({part}, &multimodal_request.text, &multimodal_request.media,
                                          &prompt_error)) {
        return json_error(400, prompt_error);
      }
      apply_ordered_media(multimodal_request.media, &multimodal_request);
      multimodal = true;
    } else {
      if (part.has_image && !part.has_audio && !part.has_video) {
        std::string prompt_error;
        if (!build_image_prompt({part}, 1, &multimodal_request.text, &prompt_error)) {
          return json_error(400, prompt_error);
        }
        multimodal_request.image = part.image;
        multimodal_request.images = {part.image};
        multimodal_request.media.push_back(MultimodalMediaItem{MultimodalMediaKind::kImage, part.image});
      } else {
        const SharedMediaPrompt shared = canonical_shared_media_prompt({part});
        apply_shared_media_prompt(shared, &multimodal_request);
      }
      multimodal = true;
    }
  } else {
    if (input->array.empty()) {
      if (!backend->supports_text_batches()) {
        return json_error(400, "'input' must be a single string; batch input arrays are not supported by this backend");
      }
      return json_error(400, "'input' must not be an empty array");
    }
    bool all_strings = true;
    bool all_objects = true;
    bool all_string_or_object = true;
    for (const json::Value &entry : input->array) {
      all_strings = all_strings && entry.type == json::Value::Type::String;
      all_objects = all_objects && entry.type == json::Value::Type::Object;
      all_string_or_object =
          all_string_or_object && (entry.type == json::Value::Type::String || entry.type == json::Value::Type::Object);
    }
    if (all_strings) {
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
    } else if (all_objects) {
      std::vector<FlatPart> parts;
      int images = 0;
      int audios = 0;
      int videos = 0;
      bool any_use_audio_flag = false;
      bool any_use_audio_true = false;
      for (const json::Value &entry : input->array) {
        FlatPart part;
        std::string flat_error;
        if (!parse_flat_part(entry, &part, &flat_error)) return json_error(400, flat_error);
        if (part.has_image) ++images;
        if (part.has_input_type && part.input_type != TextInputType::kRaw) non_raw_part_input_type = true;
        if (part.has_audio) ++audios;
        if (part.has_video) ++videos;
        if (part.has_use_audio_in_video) {
          any_use_audio_flag = true;
          if (!part.has_video) return json_error(400, "'use_audio_in_video' requires a 'video' field");
          if (part.use_audio_in_video) any_use_audio_true = true;
        }
        parts.push_back(part);
      }
      if (any_use_audio_true && audios > 0) {
        return json_error(400, "'use_audio_in_video': true reads the audio track from the 'video' source; omit the "
                               "separate 'audio' field");
      }
      if (images == 0 && audios == 0 && videos == 0) {
        if (any_use_audio_flag) return json_error(400, "'use_audio_in_video' requires a 'video' field");
        // T35: all-text flat objects form an ordered raw/task text sample batch.
        use_general = true;
        batch_text = true;
        general_samples.reserve(parts.size());
        for (std::size_t i = 0; i < parts.size(); ++i) {
          SamplePlan sample;
          sample.text = parts[i].text;
          sample.input_type = top_input_type;
          if (parts[i].has_input_type) {
            if (has_top_input_type && top_input_type != parts[i].input_type) {
              return json_error(400, "batch element at index " + std::to_string(i) +
                                     ": 'input_type' inside the input object conflicts with the top-level 'input_type'");
            }
            sample.input_type = parts[i].input_type;
            sample.has_input_type = true;
          }
          general_samples.push_back(std::move(sample));
        }
      } else if (videos == 0 && interleaved_backend) {
        // T43b: ordered image/audio/text document (any image/audio count and order).
        std::string prompt_error;
        if (!build_interleaved_media_prompt(parts, &multimodal_request.text, &multimodal_request.media,
                                            &prompt_error)) {
          return json_error(400, prompt_error);
        }
        apply_ordered_media(multimodal_request.media, &multimodal_request);
        multimodal = true;
      } else
      if (audios == 0 && videos == 0 && images > 0) {
        // T35: pure ordered image document (single or interleaved multi-image).
        std::vector<std::string> image_sources;
        image_sources.reserve(static_cast<std::size_t>(images));
        for (const FlatPart &part : parts) {
          if (part.has_image) image_sources.push_back(part.image);
        }
        std::string prompt_error;
        if (!build_image_prompt(parts, image_sources.size(), &multimodal_request.text, &prompt_error)) {
          return json_error(400, prompt_error);
        }
        multimodal_request.images = std::move(image_sources);
        if (multimodal_request.images.size() == 1) {
          multimodal_request.image = multimodal_request.images.front();
          multimodal_request.media.push_back(MultimodalMediaItem{MultimodalMediaKind::kImage, multimodal_request.image});
        }
        multimodal = true;
      } else {
        if (images > 1) {
          return json_error(400, "'input' contains multiple images; only one image per flat mixed-media request is "
                                 "supported in this build");
        }
        if (audios > 1) {
          return json_error(400, "'input' contains multiple audio parts; only one audio per flat request is supported in "
                                 "this build");
        }
        if (videos > 1) {
          return json_error(400, "'input' contains multiple videos; only one video per flat request is supported in this "
                                 "build (interleaved multi-video inputs are not implemented)");
        }
        const SharedMediaPrompt shared = canonical_shared_media_prompt(parts);
        apply_shared_media_prompt(shared, &multimodal_request);
        multimodal = true;
      }
    } else if (all_string_or_object) {
      // T35 flat mixed batch: plain text strings and flat objects are
      // independent samples evaluated in input order.
      use_general = true;
      batch_text = true;
      general_samples.reserve(input->array.size());
      for (std::size_t i = 0; i < input->array.size(); ++i) {
        const json::Value &entry = input->array[i];
        SamplePlan sample;
        if (entry.type == json::Value::Type::String) {
          sample.text = entry.string;
          sample.input_type = top_input_type;
          general_samples.push_back(std::move(sample));
          continue;
        }
        FlatPart part;
        std::string flat_error;
        if (!parse_flat_part(entry, &part, &flat_error)) {
          return json_error(400, "batch element at index " + std::to_string(i) + ": " + flat_error);
        }
        std::string sample_error;
        if (!plan_flat_sample(part, &sample, &sample_error)) {
          return json_error(400, "batch element at index " + std::to_string(i) + ": " + sample_error);
        }
        general_samples.push_back(std::move(sample));
      }
    } else {
      if (input->array.front().type == json::Value::Type::String) {
        for (std::size_t i = 0; i < input->array.size(); ++i) {
          if (input->array[i].type != json::Value::Type::String) {
            return json_error(400, "'input' string batch element at index " + std::to_string(i) +
                                   " must be a string");
          }
        }
      }
      for (std::size_t i = 0; i < input->array.size(); ++i) {
        FlatPart part;
        std::string flat_error;
        if (!parse_flat_part(input->array[i], &part, &flat_error)) {
          return json_error(400, flat_error);
        }
      }
      return json_error(400, "'input' array entries must be strings or flat objects");
    }
  }
  if (use_general) expected_samples = general_samples.size();

  if (use_general) {
    bool any_multimodal = false;
    for (const SamplePlan &sample : general_samples) any_multimodal = any_multimodal || sample.multimodal;
    if (any_multimodal) {
      if (top_input_type != TextInputType::kRaw || non_raw_part_input_type) {
        return json_error(400, "'input_type' task prefixes are only supported for text-only inputs in this build; "
                               "image inputs must be sent with raw/omitted 'input_type'");
      }
      if (!prompt_name.empty()) {
        return json_error(400, "'prompt_name' task prefixes are only supported for text-only inputs in this build; "
                               "image inputs must be sent without a task prefix");
      }
    }
    if (!prompt_name.empty()) {
      for (const SamplePlan &sample : general_samples) {
        if (!sample.multimodal && sample.input_type != TextInputType::kRaw) {
          return json_error(400, "'prompt_name' '" + prompt_name +
                                     "' cannot be combined with non-raw 'input_type' '" +
                                     std::string(text_input_type_name(sample.input_type)) +
                                     "'; omit 'input_type' (default raw) when selecting a configured model prompt_name");
        }
      }
    }
    for (std::size_t i = 0; i < general_samples.size(); ++i) {
      const SamplePlan &sample = general_samples[i];
      std::string source_error;
      bool source_ok = true;
      if (!sample.media.empty()) {
        for (const MultimodalMediaItem &item : sample.media) {
          bool valid = false;
          switch (item.kind) {
            case MultimodalMediaKind::kImage:
              valid = validate_image_source_reference(item.source, &source_error);
              break;
            case MultimodalMediaKind::kAudio:
              valid = validate_audio_source_reference(item.source, &source_error);
              break;
            case MultimodalMediaKind::kVideo:
            case MultimodalMediaKind::kAudioInVideo:
              valid = validate_video_source_reference(item.source, &source_error);
              break;
          }
          if (!valid) { source_ok = false; break; }
        }
      } else if (!sample.video.empty()) {
        source_ok = validate_video_source_reference(sample.video, &source_error);
      } else if (!sample.audio.empty()) {
        source_ok = validate_audio_source_reference(sample.audio, &source_error);
      } else if (sample.multimodal && sample.images.empty()) {
        source_ok = false;
        source_error = "media source reference is empty: provide a local file path or data URI";
      } else {
        for (const std::string &image : sample.images) {
          if (!validate_image_source_reference(image, &source_error)) {
            source_ok = false;
            break;
          }
        }
      }
      if (!source_ok) {
        if (batch_text) return json_error(400, "batch element at index " + std::to_string(i) + ": " + source_error);
        return json_error(400, source_error);
      }
    }
  }


  if (multimodal) {
    if (top_input_type != TextInputType::kRaw || non_raw_part_input_type) {
      return json_error(400, "'input_type' task prefixes are only supported for text-only inputs in this build; "
                               "image inputs must be sent with raw/omitted 'input_type'");
    }
    if (!prompt_name.empty()) {
      return json_error(400, "'prompt_name' task prefixes are only supported for text-only inputs in this build; "
                               "image inputs must be sent without a task prefix");
    }
    if (!multimodal_request.media.empty()) {
      for (const MultimodalMediaItem &item : multimodal_request.media) {
        std::string source_error;
        bool valid = false;
        switch (item.kind) {
          case MultimodalMediaKind::kImage:
            valid = validate_image_source_reference(item.source, &source_error);
            break;
          case MultimodalMediaKind::kAudio:
            valid = validate_audio_source_reference(item.source, &source_error);
            break;
          case MultimodalMediaKind::kVideo:
          case MultimodalMediaKind::kAudioInVideo:
            valid = validate_video_source_reference(item.source, &source_error);
            break;
        }
        if (!valid) return json_error(400, source_error);
      }
    } else {
    std::string source_error;
    if (!multimodal_request.video.empty()) {
      if (!validate_video_source_reference(multimodal_request.video, &source_error)) return json_error(400, source_error);
    } else if (!multimodal_request.audio.empty()) {
      if (!validate_audio_source_reference(multimodal_request.audio, &source_error)) return json_error(400, source_error);
    } else if (multimodal_request.images.empty()) {
      return json_error(400, "media source reference is empty: provide a local file path or data URI");
    } else {
      for (const std::string &image : multimodal_request.images) {
        if (!validate_image_source_reference(image, &source_error)) return json_error(400, source_error);
      }
    }
    }
  }

  if (!use_general && messages == nullptr) batch_text = !multimodal && input->type == json::Value::Type::Array;
  if (!use_general) expected_samples = multimodal ? std::size_t{1} : raw_texts.size();
  if (timer != nullptr) timer->embedding_stage(EmbeddingStage::kEmbedding);
  std::vector<EmbeddingVector> results;
  std::string backend_error;
  EmbedResultKind kind = EmbedResultKind::kInternalError;
  auto classify_error = [&](std::size_t index, const std::string &item_error, EmbedResultKind item_kind) {
    std::string detail = item_error;
    if (detail.empty()) {
      detail = item_kind == EmbedResultKind::kRejected
                   ? "embedding request rejected"
                   : (item_kind == EmbedResultKind::kNotImplemented ? "input is not implemented in this build"
                                                                     : "embedding inference failed");
    }
    if (batch_text) return "batch element at index " + std::to_string(index) + ": " + detail;
    return detail;
  };
  bool any_multimodal_general = false;
  for (const SamplePlan &sample : general_samples) any_multimodal_general = any_multimodal_general || sample.multimodal;
  const bool general_all_text_batch = use_general && !any_multimodal_general;
  if (use_general && !general_all_text_batch) {
    // Mixed multimodal/media batches keep per-sample dispatch because each
    // media sample uses the model driver's modality tower path.
    results.clear();
    results.reserve(general_samples.size());
    kind = EmbedResultKind::kOk;
    for (std::size_t i = 0; i < general_samples.size(); ++i) {
      const SamplePlan &sample = general_samples[i];
      EmbeddingVector item;
      std::string item_error;
      EmbedResultKind item_kind = EmbedResultKind::kInternalError;
      if (sample.multimodal) {
        MultimodalRequest request;
        request.dimensions = requested_dimensions;
        request.text = sample.text;
        if (!sample.media.empty()) {
          apply_ordered_media(sample.media, &request);
        } else {
          request.images = sample.images;
          if (sample.images.size() == 1) request.image = sample.images.front();
          request.audio = sample.audio;
          request.video = sample.video;
          if (sample.audio_in_video && !sample.video.empty()) {
            request.media.push_back(MultimodalMediaItem{MultimodalMediaKind::kVideo, sample.video});
            request.media.push_back(
                MultimodalMediaItem{MultimodalMediaKind::kAudioInVideo, sample.video});
          }
        }
        item_kind = backend->embed_multimodal(request, &item, &item_error);
      } else {
        const TextRequest text_request{sample.text, sample.input_type, prompt_name, requested_dimensions};
        item_kind = backend->embed_text(text_request, &item, &item_error);
      }
      if (item_kind != EmbedResultKind::kOk) {
        results.clear();
        backend_error = classify_error(i, item_error, item_kind);
        kind = item_kind;
        break;
      }
      results.push_back(std::move(item));
    }
  } else if (general_all_text_batch || batch_text) {
    if (!use_general && !prompt_name.empty() && effective_input_type != TextInputType::kRaw) {
      return json_error(400, "'prompt_name' '" + prompt_name +
                               "' cannot be combined with non-raw 'input_type' '" +
                               std::string(text_input_type_name(effective_input_type)) +
                               "'; omit 'input_type' (default raw) when selecting a configured model prompt_name");
    }
    // T25d: every all-text batch (string arrays, nested text message groups,
    // and all-text flat-object arrays) carries its per-item TextRequest
    // (input_type, prompt_name, requested MRL width) through the single task
    // batch seam. Backends with native bf16_prefix pooling evaluate atomically
    // at the requested width; l2 backends return native width for MRL below.
    std::vector<TextRequest> batch_requests;
    if (use_general) {
      batch_requests.reserve(general_samples.size());
      for (const SamplePlan &sample : general_samples) {
        batch_requests.push_back(
            TextRequest{sample.text, sample.input_type, prompt_name, requested_dimensions});
      }
    } else {
      batch_requests.reserve(raw_texts.size());
      for (const std::string &text : raw_texts) {
        batch_requests.push_back(TextRequest{text, effective_input_type, prompt_name, requested_dimensions});
      }
    }
    kind = backend->embed_text_batch(batch_requests, &results, &backend_error);
  } else {
    results.resize(1);
    if (multimodal) {
      kind = backend->embed_multimodal(multimodal_request, &results[0], &backend_error);
    } else {
      if (!prompt_name.empty() && effective_input_type != TextInputType::kRaw) {
        return json_error(400, "'prompt_name' '" + prompt_name +
                                 "' cannot be combined with non-raw 'input_type' '" +
                                 std::string(text_input_type_name(effective_input_type)) +
                                 "'; omit 'input_type' (default raw) when selecting a configured model prompt_name");
      }
      const TextRequest text_request{raw_texts[0], effective_input_type, prompt_name, requested_dimensions};
      kind = backend->embed_text(text_request, &results[0], &backend_error);
    }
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
  const std::size_t expected_results = expected_samples;
  if (results.size() != expected_results) {
    return json_error(500, "embedding backend returned " + std::to_string(results.size()) +
                               " vectors for " + std::to_string(expected_results) + " samples");
  }
  if (timer != nullptr) timer->embedding_stage(EmbeddingStage::kResponding);

  // T25b: bf16_prefix backends (WeMM) pool natively at the requested MRL
  // dimension (truncate to d, then bf16 L2-normalize), so their response width
  // is the requested dimension. l2 backends return their native width and the
  // HTTP layer applies the official EmbeddingGemma 2 truncate-then-renormalize
  // rule below.
  const bool native_bf16_prefix_mrl = metadata.normalization == "bf16_prefix";
  const std::size_t expected_backend_dimensions =
      native_bf16_prefix_mrl ? requested_dimensions : metadata.default_dimensions;
  std::vector<std::vector<float>> output_vectors(results.size());
  int64_t prompt_tokens = 0;
  for (std::size_t item = 0; item < results.size(); ++item) {
    const auto item_error = [&](int status, const std::string &message) {
      if (!batch_text) return json_error(status, message);
      return json_error(status, "batch element at index " + std::to_string(item) + ": " + message);
    };
    const EmbeddingVector &result = results[item];
    if (result.values.size() != expected_backend_dimensions) {
      return item_error(500, "model returned " + std::to_string(result.values.size()) +
                             " dimensions; expected " + std::to_string(expected_backend_dimensions));
    }
    for (const float value : result.values) {
      if (!std::isfinite(value)) return item_error(500, "model returned a non-finite embedding");
    }
    std::vector<float> output_values;
    if (native_bf16_prefix_mrl) {
      // WeMM bf16_prefix: the backend already truncated the native bf16 prefix to
      // the requested dimension and L2-normalized that prefix in bf16 precision.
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
  if (native_bf16_prefix_mrl) {
    // T24 WeMM: expose the real effective context, model maximum and explicit
    // truncation policy on every embedding response (single and batch).
    body += ",\"context_length\":" + std::to_string(metadata.context_length);
    body += ",\"max_context_length\":" + std::to_string(metadata.max_context_length);
    body += ",\"allow_truncate\":";
    body += metadata.allow_truncate ? "true" : "false";
    body += ",\"truncation_policy\":" + json::quote(metadata.allow_truncate ? "explicit-truncate-to-context-limit" : "reject-overlong");
  }
  body += ",\"dimensions\":" + std::to_string(requested_dimensions);
  body += ",\"normalization\":" + json::quote(metadata.normalization);
  body += ",\"requested_quant\":" +
          json::quote(metadata.requested_quant.empty() ? "original" : metadata.requested_quant);
  body += ",\"source_dtype\":" + json::quote(metadata.source_dtype);
  body += ",\"effective_profile\":" +
          json::quote(metadata.effective_profile.empty() ? metadata.profile : metadata.effective_profile);
  body += ",\"profile\":" + json::quote(metadata.profile);
  body += ",\"weight_conversion\":" + json::quote(metadata.weight_conversion);
  body += ",\"weight_precision\":" +
          json::quote(metadata.weight_precision.empty() ? "fp16" : metadata.weight_precision);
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
  body += ",\"index_signature\":" + json::quote(compute_index_signature(metadata, requested_dimensions));
  if (results.size() == 1 && (!results[0].function_name.empty() || results[0].bucket_tokens != 0)) {
    const EmbeddingVector &single = results[0];
    body += ",\"function\":" + json::quote(single.function_name);
    body += ",\"bucket_tokens\":" + std::to_string(single.bucket_tokens);
    body += ",\"truncated\":";
    body += single.truncated ? "true" : "false";
    body += ",\"original_tokens\":" +
            std::to_string(single.original_token_count != 0 ? single.original_token_count : single.token_count);
  }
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
    body += "]";
    const EmbeddingVector &item_result = results[item];
    if (native_bf16_prefix_mrl &&
        (item_result.chunk_count != 0 || item_result.original_token_count != 0 ||
         item_result.truncated || !item_result.function_name.empty())) {
      body += ",\"truncated\":";
      body += item_result.truncated ? "true" : "false";
      body += ",\"original_tokens\":" +
              std::to_string(item_result.original_token_count != 0 ? item_result.original_token_count
                                                                   : item_result.token_count);
      body += ",\"evaluated_tokens\":" + std::to_string(item_result.token_count);
      body += ",\"chunks\":" + std::to_string(item_result.chunk_count);
    }
    body += "}";
  }
  body += "]}";
  return HttpResponse{200, "application/json", body};
}

}  // namespace ghostane
