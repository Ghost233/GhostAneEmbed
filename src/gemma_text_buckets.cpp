#include "gemma_text_buckets.h"

#include <algorithm>

namespace ghostane {
namespace {

GemmaTextBucket packed_square(const char *name, std::size_t tokens, std::size_t slots) {
  return GemmaTextBucket{name, tokens, slots, GemmaBucketKind::kPackedSquare};
}

GemmaTextBucket packed_window(const char *name, std::size_t tokens, std::size_t slots) {
  return GemmaTextBucket{name, tokens, slots, GemmaBucketKind::kPackedWindow};
}

GemmaTextBucket long_window(const char *name, std::size_t tokens) {
  return GemmaTextBucket{name, tokens, 1, GemmaBucketKind::kLongWindow};
}

void set_error(std::string *error, const std::string &message) {
  if (error != nullptr) *error = message;
}

}  // namespace

const std::vector<GemmaTextBucket> &gemma_known_text_buckets() {
  static const std::vector<GemmaTextBucket> kBuckets = {
      packed_square("embed_64", 64, 8),
      packed_square("embed_128", 128, 8),
      packed_square("embed_256", 256, 8),
      packed_square("embed_512", 512, 16),
      packed_square("embed_768", 768, 24),
      packed_square("embed_1024", 1024, 32),
      packed_square("embed_1280", 1280, 40),
      packed_window("winp1536_b512", 1536, 48),
      packed_window("winp2048_b512", 2048, 64),
      long_window("winl3072_b512", 3072),
      long_window("winl4096_b512", 4096),
      long_window("winl6144_b512", 6144),
      long_window("winl8192_b512", 8192),
  };
  return kBuckets;
}

std::vector<GemmaTextBucket> gemma_available_text_buckets(const std::vector<std::string> &function_names) {
  std::vector<GemmaTextBucket> available;
  for (const GemmaTextBucket &bucket : gemma_known_text_buckets()) {
    if (std::find(function_names.begin(), function_names.end(), bucket.function) != function_names.end()) {
      available.push_back(bucket);
    }
  }
  return available;
}

std::vector<GemmaTextBucket> gemma_gguf_text_buckets() {
  return gemma_available_text_buckets({"embed_64", "embed_512", "embed_768",
                                       "winl3072_b512", "winl4096_b512", "winl6144_b512", "winl8192_b512"});
}

bool resolve_gemma_context_limit(std::size_t requested_ctx,
                                 const std::vector<GemmaTextBucket> &available,
                                 std::size_t *out_limit, std::string *error) {
  if (available.empty()) {
    set_error(error, "model provides no supported EmbeddingGemma 2 text length bucket functions");
    return false;
  }
  std::size_t maximum = 0;
  for (const GemmaTextBucket &bucket : available) maximum = std::max(maximum, bucket.tokens);
  if (requested_ctx == 0) {
    if (out_limit != nullptr) *out_limit = maximum;
    return true;
  }
  if (requested_ctx > maximum) {
    set_error(error, "requested context size " + std::to_string(requested_ctx) +
                         " exceeds the model maximum supported context of " + std::to_string(maximum) +
                         " tokens");
    return false;
  }
  if (out_limit != nullptr) *out_limit = requested_ctx;
  return true;
}

GemmaTextRunPlan plan_gemma_text_run(const std::vector<GemmaTextBucket> &available,
                                     std::size_t context_limit, bool allow_truncate,
                                     std::size_t original_tokens) {
  GemmaTextRunPlan plan;
  plan.original_tokens = original_tokens;
  plan.context_limit = context_limit;
  if (available.empty()) {
    plan.error = "model provides no supported EmbeddingGemma 2 text length bucket functions";
    return plan;
  }
  if (context_limit == 0) {
    plan.error = "context limit must be positive (resolve -c 0 to the model default first)";
    return plan;
  }
  if (original_tokens == 0) {
    plan.error = "tokenizer produced no tokens for the input";
    return plan;
  }
  if (original_tokens > context_limit && !allow_truncate) {
    plan.error = "input is too long: " + std::to_string(original_tokens) + " tokens exceeds the configured " +
                 std::to_string(context_limit) +
                 "-token context limit; start the service with --allow-truncate to explicitly truncate the input";
    return plan;
  }
  const std::size_t evaluated = std::min(original_tokens, context_limit);
  if (evaluated == 0) {
    plan.error = "explicit truncation produced no tokens for the input";
    return plan;
  }
  const GemmaTextBucket *selected = nullptr;
  for (const GemmaTextBucket &bucket : available) {
    if (bucket.tokens >= evaluated) {
      selected = &bucket;
      break;
    }
  }
  if (selected == nullptr) {
    plan.error = "input is too long: " + std::to_string(evaluated) +
                 " tokens cannot be covered by any available text length bucket (largest is " +
                 std::to_string(available.back().tokens) + " tokens)";
    return plan;
  }
  plan.ok = true;
  plan.truncated = evaluated < original_tokens;
  plan.evaluated_tokens = evaluated;
  plan.bucket = *selected;
  return plan;
}

std::vector<int64_t> truncate_gemma_token_ids(const std::vector<int64_t> &token_ids, std::size_t limit) {
  if (token_ids.empty() || limit == 0) return {};
  if (token_ids.size() <= limit) return token_ids;
  if (limit == 1) return {token_ids.front()};
  std::vector<int64_t> truncated;
  truncated.reserve(limit);
  truncated.insert(truncated.end(), token_ids.begin(), token_ids.begin() + static_cast<std::ptrdiff_t>(limit - 1));
  truncated.push_back(token_ids.back());
  return truncated;
}

}  // namespace ghostane
