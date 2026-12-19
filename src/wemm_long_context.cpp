#include "wemm_long_context.h"

namespace ghostane {
namespace {

std::size_t chunk_count_for(std::size_t tokens) {
  if (tokens == 0) return 0;
  return 1 + (tokens - 1) / kWemmChunkTokens;
}

}  // namespace

bool resolve_wemm_context_limit(std::size_t requested_ctx, int model_max_tokens,
                                std::size_t *out_limit, std::string *error) {
  if (model_max_tokens <= 0) {
    if (error != nullptr) *error = "WeMM model max_tokens must be positive";
    return false;
  }
  const std::size_t maximum = static_cast<std::size_t>(model_max_tokens);
  if (requested_ctx == 0) {
    if (out_limit != nullptr) *out_limit = maximum;
    return true;
  }
  if (requested_ctx > maximum) {
    if (error != nullptr) {
      *error = "requested context size " + std::to_string(requested_ctx) +
               " exceeds the model maximum supported context of " + std::to_string(maximum) +
               " tokens";
    }
    return false;
  }
  if (requested_ctx < kWemmProtectedTemplateTokens) {
    if (error != nullptr) {
      *error = "requested context size " + std::to_string(requested_ctx) +
               " is below the WeMM native template minimum of " +
               std::to_string(kWemmProtectedTemplateTokens) +
               " tokens (3-token user-turn prefix plus <|im_end|> and trailing <embedding>); "
               "use 0 for the model default (" + std::to_string(maximum) +
               ") or a value in " + std::to_string(kWemmProtectedTemplateTokens) + ".." +
               std::to_string(maximum);
    }
    return false;
  }
  if (out_limit != nullptr) *out_limit = requested_ctx;
  return true;
}

WemmTextRunPlan plan_wemm_text_run(const std::vector<int> &token_ids,
                                   std::size_t context_limit, bool allow_truncate) {
  WemmTextRunPlan plan;
  plan.original_tokens = token_ids.size();
  plan.context_limit = context_limit;
  if (token_ids.empty()) {
    plan.error = "tokenizer produced no tokens for the input";
    return plan;
  }
  if (context_limit < kWemmProtectedTemplateTokens) {
    plan.error = "context limit " + std::to_string(context_limit) +
                 " is below the " + std::to_string(kWemmProtectedTemplateTokens) +
                 " protected native WeMM template tokens (3-token user-turn prefix plus "
                 "<|im_end|> and trailing <embedding>); it cannot evaluate any input";
    return plan;
  }
  if (token_ids.size() <= context_limit) {
    plan.ok = true;
    plan.evaluated_tokens = token_ids.size();
    plan.chunks = chunk_count_for(plan.evaluated_tokens);
    plan.token_ids = token_ids;
    return plan;
  }
  if (!allow_truncate) {
    plan.error = "input is too long: " + std::to_string(token_ids.size()) +
                 " tokens (native WeMM user-turn template plus trailing <embedding> marker, "
                 "including any configured task prompt) exceeds the configured " +
                 std::to_string(context_limit) +
                 "-token context limit; start the service with --allow-truncate to explicitly "
                 "truncate overlong inputs (no silent truncation)";
    return plan;
  }
  // Explicit truncation keeps the leading 3-token user-turn prefix, the
  // leading content tokens and the trailing <|im_end|> + <embedding> suffix.
  // Only ordinary content tokens at the tail are dropped.
  const std::size_t content_keep = context_limit - kWemmTemplatePrefixTokens - kWemmTemplateSuffixTokens;
  const std::size_t leading_keep = kWemmTemplatePrefixTokens + content_keep;
  plan.token_ids.reserve(context_limit);
  plan.token_ids.insert(plan.token_ids.end(), token_ids.begin(),
                        token_ids.begin() + static_cast<std::ptrdiff_t>(leading_keep));
  plan.token_ids.insert(plan.token_ids.end(),
                        token_ids.end() - static_cast<std::ptrdiff_t>(kWemmTemplateSuffixTokens),
                        token_ids.end());
  plan.ok = true;
  plan.truncated = true;
  plan.evaluated_tokens = context_limit;
  plan.chunks = chunk_count_for(context_limit);
  return plan;
}

}  // namespace ghostane
