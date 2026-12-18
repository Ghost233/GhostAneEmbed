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
  std::size_t token_count = 0;
};

enum class EmbedResultKind { kOk, kRejected, kInternalError, kNotImplemented };

// One flat multimodal embedding sample. The HTTP layer has already canonicalized
// text into the official prompt form containing exactly one <|image|>
// placeholder in the requested position (appended after text for flat objects
// without a placeholder). image is a local path or data:image/...;base64 URI;
// remote URLs are rejected before reaching a backend.
struct MultimodalRequest {
  std::string text;
  std::string image;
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
  // Encodes one raw text without adding task prefixes or truncating it.
  virtual EmbedResultKind embed_raw_text(const std::string &text, EmbeddingVector *out,
                                         std::string *error) const = 0;
  // True when POST /v1/embeddings may accept a JSON array of raw-text strings.
  virtual bool supports_text_batches() const { return false; }
  // Evaluates independent raw-text samples in order. The default implementation
  // delegates each sample to embed_raw_text without sharing per-sample state and
  // prefixes any failure with its batch index so the whole request can be rejected.
  virtual EmbedResultKind embed_raw_text_batch(const std::vector<std::string> &texts,
                                              std::vector<EmbeddingVector> *out,
                                              std::string *error) const;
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
std::optional<HttpResponse> handle_embedding_request(const HttpRequest &request,
                                                     const EmbeddingBackend *backend,
                                                     ReadinessState readiness);

}  // namespace ghostane
