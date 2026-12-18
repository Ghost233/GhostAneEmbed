#pragma once

#include <cstddef>
#include <memory>
#include <string>

#include "embedding_http.h"

namespace ghostane {

class GemmaTokenizer;

struct GemmaEmbeddingOptions {
  std::string model_dir;
  std::string cache_dir;
};

struct GemmaEmbeddingInfo {
  std::string model_name = "embeddinggemma-2";
  std::string function_name = "embed_64";
  std::size_t bucket_tokens = 64;
  std::string package_path;
  std::string compiled_model_path;
  std::string compute_plan_summary;
  std::size_t compute_plan_ops = 0;
  std::size_t compute_plan_neural_engine_ops = 0;
  double compute_plan_neural_engine_weight = 0.0;
  std::size_t compute_plan_unassigned_ops = 0;
  double compute_plan_unassigned_weight = 0.0;
};

// Fast, read-only validation of a compatible EmbeddingGemma 2 Core ML model
// directory before the HTTP server starts its loading phase. Checks required
// package/vocabulary files and sizes; does not compile or load anything.
bool validate_gemma_model_directory(const std::string &model_dir, std::string *error);

// EmbeddingGemma 2 single-text driver: native tokenizer.json tokenization,
// external BF16 embedding table lookup and the Core ML fp16 ML Program
// embed_64 bucket executed with MLComputeUnitsCPUAndNeuralEngine.
class GemmaEmbeddingEngine final : public EmbeddingBackend {
 public:
  static std::shared_ptr<const GemmaEmbeddingEngine> load(const GemmaEmbeddingOptions &options,
                                                          std::string *error);
  ~GemmaEmbeddingEngine() override;

  const std::string &model_name() const override;
  const ModelMetadata &metadata() const override;
  EmbedResultKind embed_raw_text(const std::string &text, EmbeddingVector *out,
                                 std::string *error) const override;

  const GemmaTokenizer *tokenizer() const;
  const GemmaEmbeddingInfo &info() const;
  const std::string &compute_plan_summary() const;

 private:
  GemmaEmbeddingEngine();
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ghostane
