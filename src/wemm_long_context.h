#pragma once

// WeMM long-context text planning (T24): -c/--ctx-size resolution and explicit
// --allow-truncate policy over the native user-turn token sequence. Pure C++ so
// boundaries, chunk counts and truncation can be unit-tested without ANE.

#include <cstddef>
#include <string>
#include <vector>

namespace ghostane {

// Persistent ANE kernels execute 64-token chunks while carrying GDN conv/
// recurrence state, absolute RoPE positions and full-attention KV caches.
constexpr std::size_t kWemmChunkTokens = 64;
// Native template tokens kept on truncation: 3-token user-turn prefix
// (<|im_start|>, user, newline) and 2-token suffix (<|im_end|>, <embedding>).
// Omni-9B NFC-only tokenizers preserve template newlines and are detected per
// token sequence (4-token prefix + 3-token suffix, or direct-marker 3+3).
constexpr std::size_t kWemmProtectedTemplateTokens = 5;
constexpr std::size_t kWemmTemplatePrefixTokens = 3;
constexpr std::size_t kWemmTemplateSuffixTokens = 2;

// Resolves -c/--ctx-size: 0 selects the model default (config max_tokens).
// Positive values must not exceed the model maximum and must leave room for
// the protected native template tokens.
bool resolve_wemm_context_limit(std::size_t requested_ctx, int model_max_tokens,
                                std::size_t *out_limit, std::string *error);

struct WemmTextRunPlan {
  bool ok = false;
  bool truncated = false;
  std::size_t original_tokens = 0;
  std::size_t context_limit = 0;
  std::size_t evaluated_tokens = 0;
  std::size_t chunks = 0;
  std::vector<int> token_ids;  // actually evaluated sequence
  std::string error;
};

// Overlong inputs reject by default. With allow_truncate the evaluated count
// is capped at context_limit: the leading template prefix, the leading content
// tokens and the trailing template suffix (<|im_end|>, then <embedding>) are
// preserved; content tokens are dropped from the tail before the suffix.
WemmTextRunPlan plan_wemm_text_run(const std::vector<int> &token_ids,
                                   std::size_t context_limit, bool allow_truncate);

// T54a2: shared context budget for one rendered WeMM multimodal prompt. Text
// tokens, native user-turn template tokens, media marker pairs and the media
// placeholder/soft-token positions all count against the same configured
// context_length. exact-fit passes unchanged; over-limit rejects by default
// with real count/limit diagnostics; --allow-truncate drops only unprotected
// ordinary text tokens from the tail while keeping the template and every
// paired media marker block (vision/audio/video/joint) intact.
struct WemmMediaRunPlan {
  bool ok = false;
  bool truncated = false;
  std::size_t original_tokens = 0;
  std::size_t context_limit = 0;
  std::size_t evaluated_tokens = 0;
  std::size_t text_tokens_dropped = 0;
  std::size_t protected_tokens = 0;       // template + all media marker/pad/timestamp tokens
  std::size_t protected_media_tokens = 0; // protected tokens inside paired media blocks
  std::size_t media_blocks = 0;           // balanced vision/audio marker pairs
  std::size_t chunks = 0;                 // 64-token ANE chunks for the evaluated sequence
  std::vector<int> token_ids;             // actually evaluated sequence
  std::string error;
};

WemmMediaRunPlan plan_wemm_media_run(const std::vector<int> &token_ids,
                                     std::size_t context_limit, bool allow_truncate);

}  // namespace ghostane
