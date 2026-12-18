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

enum class EmbedResultKind { kOk, kRejected, kInternalError };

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
};

// Serves POST /v1/embeddings. Returns nullopt for other paths. The handler is
// the single place that owns the OpenAI/llama-server compatible request and
// response contract; backend failures keep their HTTP classification.
std::optional<HttpResponse> handle_embedding_request(const HttpRequest &request,
                                                     const EmbeddingBackend *backend,
                                                     ReadinessState readiness);

}  // namespace ghostane
