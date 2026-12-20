#pragma once

// EmbeddingGemma 2 text length buckets, context limit resolution and explicit
// truncation policy (T07). Pure C++ so the mapping and boundaries are unit
// testable without Core ML or model assets.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ghostane {

enum class GemmaBucketKind {
  kPackedSquare,  // embed_S: global_bias + local_bias, K packed slots
  kPackedWindow,  // winpS_b512: global_bias + band_bias, K packed slots
  kLongWindow,    // winlS_b512: key_bias + band_bias, one long sequence
};

struct GemmaTextBucket {
  std::string function;
  std::size_t tokens = 0;
  std::size_t slots = 0;
  GemmaBucketKind kind = GemmaBucketKind::kPackedSquare;
};

// The 13 text functions of the compatible EmbeddingGemma 2 multi-function
// package, ascending by token capacity.
const std::vector<GemmaTextBucket> &gemma_known_text_buckets();

// Standalone GGUF starts with embed_64 and can generate larger square and long-window
// Core ML functions on demand for text and shared media input.
std::vector<GemmaTextBucket> gemma_gguf_text_buckets();

// Intersects the known buckets with function names actually present in the
// package (order preserved, unknown names ignored).
std::vector<GemmaTextBucket> gemma_available_text_buckets(const std::vector<std::string> &function_names);

// Resolves -c/--ctx-size: 0 selects the model default (largest available
// bucket); explicit values must not exceed that model maximum.
bool resolve_gemma_context_limit(std::size_t requested_ctx,
                                 const std::vector<GemmaTextBucket> &available,
                                 std::size_t *out_limit, std::string *error);

struct GemmaTextRunPlan {
  bool ok = false;
  bool truncated = false;
  std::size_t original_tokens = 0;
  std::size_t evaluated_tokens = 0;  // token rows the model actually evaluates
  std::size_t context_limit = 0;
  GemmaTextBucket bucket;
  std::string error;
};

// Overlong inputs are rejected by default. With allow_truncate, the evaluated
// token count is capped at context_limit. Either way the smallest available
// bucket covering the evaluated count is selected. A bucket may be larger than
// context_limit (rows beyond evaluated_tokens are masked out).
GemmaTextRunPlan plan_gemma_text_run(const std::vector<GemmaTextBucket> &available,
                                     std::size_t context_limit, bool allow_truncate,
                                     std::size_t original_tokens);

// Explicit truncation policy: keep the first token (<bos>) and the last token
// (<eos>), preserving the leading prefix content tokens between them.
// limit >= 2 -> ids[0..limit-2) + [last]; limit == 1 -> [first]; limit == 0 ->
// empty; original size <= limit -> unchanged copy.
std::vector<int64_t> truncate_gemma_token_ids(const std::vector<int64_t> &token_ids, std::size_t limit);

}  // namespace ghostane
