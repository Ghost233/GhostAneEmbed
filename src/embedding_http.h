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
  // Encodes one raw text without adding task prefixes. Truncation is backend-owned
  // and explicit (Gemma: only when serving with --allow-truncate); usage reports
  // the actual evaluated token count.
  virtual EmbedResultKind embed_raw_text(const std::string &text, EmbeddingVector *out,
                                         std::string *error) const = 0;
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
