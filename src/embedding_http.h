#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "http_server.h"
#include "model_metadata.h"
#include "readiness.h"

namespace ghostane {

struct EmbeddingVector {
  std::vector<float> values;
  // Actual evaluated token count after any explicit truncation (usage.prompt_tokens).
  std::size_t token_count = 0;
  // Gemma length-bucket observability (optional; empty/0 for other backends).
  std::size_t original_token_count = 0;  // 0 means equal to token_count
  bool truncated = false;
  std::string function_name;  // actually executed Core ML function (e.g. embed_128)
  std::size_t bucket_tokens = 0;
};

enum class EmbedResultKind { kOk, kRejected, kInternalError, kNotImplemented };

// One media item of a flat multimodal embedding sample. kAudioInVideo names
// the audio track read from the same local video source when
// use_audio_in_video=true; its placeholder is <|audio|>.
enum class MultimodalMediaKind { kImage, kAudio, kVideo, kAudioInVideo };

struct MultimodalMediaItem {
  MultimodalMediaKind kind = MultimodalMediaKind::kImage;
  std::string source;
};

// One flat multimodal embedding sample (T38 shared media context). The HTTP
// layer canonicalizes text into the official prompt form where every media
// item has exactly one placeholder in its requested position (explicit
// placeholder in text keeps that position; otherwise appended after the text
// of the owning flat part in media-field order). media lists the sample's
// media items in part order; at most one direct item per modality is accepted
// in this ticket's flat contract (multi-image interleaving stays with T35).
// image/audio/video sources are local paths or data:image|audio|video/...;base64
// URIs; remote URLs are rejected before reaching a backend. text, image, audio
// and video remain populated for the corresponding direct single-media fields
// for backward compatibility.
struct MultimodalRequest {
  std::string text;
  std::string image;                 // single-image mirror for one-image requests
  std::vector<std::string> images;  // ordered image sources (one per <|image|>)
  std::string video;
  std::string audio;  // local audio path or data:audio/...;base64 URI (T36)
  std::vector<MultimodalMediaItem> media;
  // T25b: requested MRL output dimension (validated by the HTTP layer). Native
  // bf16_prefix backends truncate and normalize at this dimension themselves;
  // l2 backends return their native width and the HTTP layer applies MRL.
  std::size_t dimensions = 0;
};

// Text-only request semantics. raw never adds a task template; query and
// document select the model family's official task templates.
enum class TextInputType { kRaw, kQuery, kDocument };

inline const char *text_input_type_name(TextInputType type) {
  switch (type) {
    case TextInputType::kRaw:
      return "raw";
    case TextInputType::kQuery:
      return "query";
    case TextInputType::kDocument:
      return "document";
  }
  return "raw";
}

// One text-only embedding request after HTTP-level validation. prompt_name is
// an optional configured prompt key from the model's official prompt catalog
// (EmbeddingGemma 2's config_sentence_transformers.json or WeMM's data-driven
// prompts mapping); backends without that routing reject it.
struct TextRequest {
  std::string text;
  TextInputType input_type = TextInputType::kRaw;
  std::string prompt_name;
  // T25b: validated MRL output dimension; 0 lets the backend use its native
  // default. bf16_prefix backends (WeMM) pool at exactly this dimension.
  std::size_t dimensions = 0;
};

// Single-model embedding driver seen by the HTTP layer. The real
// implementation is the Core ML Gemma engine; unit tests substitute a fake.
class EmbeddingBackend {
 public:
  virtual ~EmbeddingBackend() = default;
  // Model identifier reported when a request omits "model".
  virtual const std::string &model_name() const = 0;
  // Capabilities, weight-source fingerprint and execution profile of the
  // loaded model; drives MRL validation and IndexSignatures.
  virtual const ModelMetadata &metadata() const = 0;
  // Thread-safe snapshot for concurrent request/metadata handlers. Backends
  // with mutable lifecycle-observed metadata fields override this with a
  // synchronized copy; default preserves the simple immutable fake/backend.
  virtual ModelMetadata metadata_copy() const { return metadata(); }
  // Encodes one raw text without adding task prefixes. Truncation is backend-owned
  // and explicit (Gemma: only when serving with --allow-truncate); usage reports
  // the actual evaluated token count.
  virtual EmbedResultKind embed_raw_text(const std::string &text, EmbeddingVector *out,
                                         std::string *error) const = 0;
  // True when POST /v1/embeddings may accept a JSON array of raw-text strings.
  virtual bool supports_text_batches() const { return false; }
  // T43b: true for backends that encode one sample with arbitrary ordered
  // interleaving of several images, several audio sources and text, including
  // audio content parts in ordered messages and nested message batches. When
  // false the HTTP layer preserves the earlier single-image/single-audio
  // boundaries and rejects messages audio parts explicitly.
  virtual bool supports_interleaved_media() const { return false; }
  // Evaluates independent raw-text samples in order. The default implementation
  // delegates each sample to embed_text (raw, prompt_name empty) without sharing
  // per-sample state and prefixes any failure with its batch index so the whole
  // request can be rejected. dimensions is the HTTP-validated MRL width: l2
  // backends return native width and HTTP applies MRL, while native bf16_prefix
  // backends pool every item at that width themselves.
  virtual EmbedResultKind embed_raw_text_batch(const std::vector<std::string> &texts,
                                              std::vector<EmbeddingVector> *out,
                                              std::string *error,
                                              std::size_t dimensions = 0) const;
  // Encodes one text after model-specific task routing. Raw requests keep the
  // exact embed_raw_text contract; backends that do not implement task
  // semantics explicitly reject non-raw input types or prompt_name.
  virtual EmbedResultKind embed_text(const TextRequest &request, EmbeddingVector *out,
                                     std::string *error) const {
    if (request.input_type == TextInputType::kRaw && request.prompt_name.empty()) {
      return embed_raw_text(request.text, out, error);
    }
    if (error != nullptr) {
      if (request.input_type == TextInputType::kRaw) {
        *error = "'prompt_name' is not supported by this backend; only 'raw' input is supported";
      } else {
        *error = "'input_type' '" + std::string(text_input_type_name(request.input_type)) +
                 "' is not supported by this backend; only 'raw' is supported (task prefixes are not "
                 "implemented for this model)";
      }
    }
    return EmbedResultKind::kRejected;
  }
  // Encodes one flat single-image (or image+text) sample. Backends without
  // image capability return kNotImplemented with a clear diagnostic.
  virtual EmbedResultKind embed_multimodal(const MultimodalRequest &request, EmbeddingVector *out,
                                           std::string *error) const {
    (void)request;
    (void)out;
    if (error) *error = "multimodal input is not supported by this backend";
    return EmbedResultKind::kNotImplemented;
  }
};

// Serves POST /v1/embeddings. Returns nullopt for other paths. The handler is
// the single place that owns the OpenAI/llama-server compatible request and
// response contract; backend failures keep their HTTP classification.
// T04: instance_alias (from -a/--alias, empty when unset) binds the exposed
// response model and the accepted request model to this one process. A
// request naming any other model is rejected before the backend is called;
// this server never hot-switches or loads a different model.
std::optional<HttpResponse> handle_embedding_request(const HttpRequest &request,
                                                     const EmbeddingBackend *backend,
                                                     ReadinessState readiness,
                                                     const std::string &instance_alias = {});

}  // namespace ghostane
