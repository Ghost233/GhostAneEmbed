#include "wemm_long_context.h"

#include "wemm_audio.h"
#include "wemm_video.h"
#include "wemm_vision.h"

namespace ghostane {
namespace {

std::size_t chunk_count_for(std::size_t tokens) {
  if (tokens == 0) return 0;
  return 1 + (tokens - 1) / kWemmChunkTokens;
}

constexpr int kWemmTemplateImStartTokenId = 248045;
constexpr int kWemmTemplateUserTokenId = 846;
constexpr int kWemmTemplateNewlineTokenId = 198;
constexpr int kWemmTemplateImEndTokenId = 248046;

struct WemmTemplateBoundaries {
  bool nfc = false;
  std::size_t prefix_len = 0;
  std::size_t suffix_len = 0;
};

// Detects the two native prompt boundary layouts from the tokens themselves:
//  * legacy 0.9B/3B/5B (normalizer strips template newlines): 3-token
//    [im_start, user, newline] prefix, or 2-token [im_start, user] when Qwen
//    lstrip absorbs the newline before a leading vision/audio marker; suffix
//    [im_end, embedding].
//  * Omni-9B (NFC-only tokenizer preserves template newlines): leading newline
//    before [im_start, user], newline (or leading marker) after user, and
//    suffix [im_end, newline, embedding].
bool detect_wemm_template_boundaries(const std::vector<int> &token_ids, bool multimodal,
                                     WemmTemplateBoundaries *out, std::string *error) {
  const std::string label =
      multimodal ? "native WeMM multimodal template" : "native WeMM template";
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    return false;
  };
  const std::size_t n = token_ids.size();
  if (n < kWemmProtectedTemplateTokens) {
    return fail(label + " is shorter than the minimal protected template tokens");
  }
  if (token_ids[n - 1] != kWemmEmbeddingTokenId) {
    return fail(label + " boundary tokens are malformed: expected the user-turn prefix and the trailing <embedding> suffix");
  }
  WemmTemplateBoundaries b;
  if (n >= 3 && token_ids[0] == kWemmTemplateImStartTokenId && token_ids[1] == kWemmTemplateUserTokenId) {
    if (token_ids[2] == kWemmTemplateNewlineTokenId) {
      b.prefix_len = kWemmTemplatePrefixTokens;
    } else if (token_ids[2] == kWemmVisionStartTokenId || token_ids[2] == kWemmAudioStartTokenId) {
      b.prefix_len = 2;
    } else {
      return fail(label + " boundary tokens are malformed: expected newline or a leading <vision_start>/<audio_start> marker after <im_start>user");
    }
  } else if (n >= 4 && token_ids[0] == kWemmTemplateNewlineTokenId &&
             token_ids[1] == kWemmTemplateImStartTokenId && token_ids[2] == kWemmTemplateUserTokenId) {
    b.nfc = true;
    if (token_ids[3] == kWemmTemplateNewlineTokenId) {
      b.prefix_len = 4;
    } else if (token_ids[3] == kWemmVisionStartTokenId || token_ids[3] == kWemmAudioStartTokenId) {
      b.prefix_len = 3;
    } else {
      return fail(label + " boundary tokens are malformed: expected newline or a leading <vision_start>/<audio_start> marker after <im_start>user");
    }
  } else {
    return fail(label + " boundary tokens are malformed: expected the user-turn prefix and the trailing <embedding> suffix");
  }
  if (n >= 3 && token_ids[n - 3] == kWemmTemplateImEndTokenId && token_ids[n - 2] == kWemmTemplateNewlineTokenId) {
    b.suffix_len = 3;
  } else if (token_ids[n - 2] == kWemmTemplateImEndTokenId) {
    b.suffix_len = kWemmTemplateSuffixTokens;
  } else {
    return fail(label + " boundary tokens are malformed: expected the user-turn prefix and the trailing <embedding> suffix");
  }
  // Native tokenizer styles never mix: legacy strips both template newlines,
  // while Omni-9B NFC-only preserves the leading and trailing ones.
  if ((b.suffix_len == 3) != b.nfc) {
    return fail(label + " boundary tokens are malformed: inconsistent prefix/suffix template style");
  }
  if (out != nullptr) *out = b;
  if (error != nullptr) error->clear();
  return true;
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
  WemmTemplateBoundaries boundaries;
  std::string boundary_error;
  const bool valid_boundaries =
      detect_wemm_template_boundaries(token_ids, /*multimodal=*/false, &boundaries, &boundary_error);
  const bool nfc_template = valid_boundaries && boundaries.nfc;
  if (!valid_boundaries && token_ids[0] == kWemmTemplateNewlineTokenId) {
    // A leading template newline declares the Omni-9B NFC-only layout; malformed
    // boundaries must not fall back to legacy 3+2 truncation.
    plan.error = boundary_error;
    return plan;
  }
  // Legacy 5-token behavior is unchanged: 3-token prefix + 2-token suffix.
  // Only the NFC-only layout declared by the preserved leading newline uses its
  // detected 4+3 (or direct-marker 3+3) protected boundaries.
  const std::size_t prefix_len = nfc_template ? boundaries.prefix_len : kWemmTemplatePrefixTokens;
  const std::size_t suffix_len = nfc_template ? boundaries.suffix_len : kWemmTemplateSuffixTokens;
  const std::size_t protected_tokens = prefix_len + suffix_len;
  if (context_limit < protected_tokens) {
    if (!nfc_template) {
      plan.error = "context limit " + std::to_string(context_limit) +
                   " is below the " + std::to_string(kWemmProtectedTemplateTokens) +
                   " protected native WeMM template tokens (3-token user-turn prefix plus "
                   "<\u200b|im_end|> and trailing <embedding>); it cannot evaluate any input";
    } else {
      plan.error = "context limit " + std::to_string(context_limit) +
                   " is below the " + std::to_string(protected_tokens) +
                   " protected native WeMM template tokens (" + std::to_string(prefix_len) +
                   "-token user-turn prefix plus " + std::to_string(suffix_len) +
                   "-token suffix ending in <embedding>); it cannot evaluate any input";
    }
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
  // Explicit truncation keeps the detected native user-turn prefix, the
  // leading content tokens and the trailing template suffix. Only ordinary
  // content tokens at the tail are dropped.
  const std::size_t content_keep = context_limit - prefix_len - suffix_len;
  const std::size_t leading_keep = prefix_len + content_keep;
  plan.token_ids.reserve(context_limit);
  plan.token_ids.insert(plan.token_ids.end(), token_ids.begin(),
                        token_ids.begin() + static_cast<std::ptrdiff_t>(leading_keep));
  plan.token_ids.insert(plan.token_ids.end(),
                        token_ids.end() - static_cast<std::ptrdiff_t>(suffix_len),
                        token_ids.end());
  plan.ok = true;
  plan.truncated = true;
  plan.evaluated_tokens = context_limit;
  plan.chunks = chunk_count_for(context_limit);
  return plan;
}

WemmMediaRunPlan plan_wemm_media_run(const std::vector<int> &token_ids,
                                     std::size_t context_limit, bool allow_truncate) {
  WemmMediaRunPlan plan;
  plan.original_tokens = token_ids.size();
  plan.context_limit = context_limit;
  auto fail = [&](const std::string &message) {
    plan.ok = false;
    plan.token_ids.clear();
    plan.error = message;
    return plan;
  };
  if (context_limit < kWemmProtectedTemplateTokens) {
    return fail("context limit " + std::to_string(context_limit) + " is below the " +
                std::to_string(kWemmProtectedTemplateTokens) +
                " protected native WeMM template tokens (3-token user-turn prefix plus <|im_end|> and "
                "trailing <embedding>); it cannot evaluate any multimodal input");
  }
  if (token_ids.empty()) return fail("tokenizer produced no tokens for the multimodal input");
  WemmTemplateBoundaries boundaries;
  std::string boundary_error;
  if (!detect_wemm_template_boundaries(token_ids, /*multimodal=*/true, &boundaries, &boundary_error)) {
    return fail(boundary_error);
  }
  const std::size_t n = token_ids.size();
  const std::size_t prefix_len = boundaries.prefix_len;
  const std::size_t suffix_len = boundaries.suffix_len;

  // Protected spans: template prefix/suffix and every balanced media marker
  // block inclusive of its markers, pads and timestamp/text tokens inside.
  std::vector<bool> is_protected(n, false);
  for (std::size_t i = 0; i < prefix_len && i < n; ++i) is_protected[i] = true;
  for (std::size_t i = 0; i < suffix_len && i < n; ++i) is_protected[n - 1 - i] = true;
  std::vector<bool> vision_stack;  // per open vision block: has media pad content
  bool audio_open = false;
  bool audio_has_pad = false;
  std::size_t media_blocks = 0;
  std::size_t protected_media_tokens = 0;
  for (std::size_t i = prefix_len; i + suffix_len < n; ++i) {
    const int id = token_ids[i];
    const bool in_vision = !vision_stack.empty();
    const bool in_audio = audio_open;
    if (id == kWemmVisionStartTokenId) {
      if (in_audio) {
        return fail("native WeMM multimodal template has a nested vision block inside an audio block: media marker "
                    "pairing is invalid");
      }
      vision_stack.push_back(false);
      is_protected[i] = true;
    } else if (id == kWemmVisionEndTokenId) {
      if (vision_stack.empty()) {
        return fail("native WeMM multimodal template has an unmatched <|vision_end|> marker: media marker "
                    "pairing is invalid");
      }
      const bool had_pad = vision_stack.back();
      vision_stack.pop_back();
      if (!had_pad) {
        return fail("native WeMM multimodal template contains an empty vision block with no media pad token");
      }
      if (!vision_stack.empty()) vision_stack.back() = true;
      ++media_blocks;
      is_protected[i] = true;
    } else if (id == kWemmAudioStartTokenId) {
      if (in_vision || in_audio) {
        return fail("native WeMM multimodal template nests audio markers inside another media block: media marker "
                    "pairing is invalid");
      }
      audio_open = true;
      audio_has_pad = false;
      is_protected[i] = true;
    } else if (id == kWemmAudioEndTokenId) {
      if (!audio_open) {
        return fail("native WeMM multimodal template has an unmatched <|audio_end|> marker: media marker "
                    "pairing is invalid");
      }
      if (!audio_has_pad) {
        return fail("native WeMM multimodal template contains an empty audio block with no audio pad token");
      }
      audio_open = false;
      ++media_blocks;
      is_protected[i] = true;
    } else if (id == kWemmImageTokenId) {
      if (!in_vision || in_audio) {
        return fail("native WeMM multimodal template places <|image_pad|> outside a paired vision block");
      }
      vision_stack.back() = true;
      is_protected[i] = true;
    } else if (id == kWemmVideoTokenId) {
      if (!in_vision || in_audio) {
        return fail("native WeMM multimodal template places <|video_pad|> outside a paired vision block");
      }
      vision_stack.back() = true;
      is_protected[i] = true;
    } else if (id == kWemmAudioTokenId) {
      if (in_vision) {
        // Joint video+audio prompt: audio pads of each temporal block sit
        // inside that block's paired <|vision_start|>..<|vision_end|> span.
        vision_stack.back() = true;
        is_protected[i] = true;
      } else if (in_audio) {
        audio_has_pad = true;
        is_protected[i] = true;
      } else {
        return fail("native WeMM multimodal template places <|audio_pad|> outside a paired vision/audio block");
      }
    } else if (in_vision || in_audio) {
      // Timestamp tokens and any text inside a media span are atomic media
      // content: truncation never enters a marker block.
      is_protected[i] = true;
    }
  }
  if (!vision_stack.empty()) {
    return fail("native WeMM multimodal template has an unclosed <|vision_start|> marker: media marker pairing is "
                "incomplete (missing <|vision_end|>)");
  }
  if (audio_open) {
    return fail("native WeMM multimodal template has an unclosed <|audio_start|> marker: media marker pairing is "
                "incomplete (missing <|audio_end|>)");
  }
  if (media_blocks == 0) {
    return fail("native WeMM multimodal template contains no paired media marker blocks");
  }
  plan.media_blocks = media_blocks;
  std::size_t protected_count = 0;
  for (std::size_t i = 0; i < n; ++i) {
    if (!is_protected[i]) continue;
    ++protected_count;
    if (i >= prefix_len && i + suffix_len < n) ++protected_media_tokens;
  }
  plan.protected_tokens = protected_count;
  plan.protected_media_tokens = protected_media_tokens;

  if (n <= context_limit) {
    plan.ok = true;
    plan.evaluated_tokens = n;
    plan.chunks = chunk_count_for(n);
    plan.token_ids = token_ids;
    return plan;
  }
  if (!allow_truncate) {
    return fail("multimodal input is too long: " + std::to_string(n) +
                " tokens (native WeMM user-turn template, text, special markers and media tokens) exceeds the "
                "configured " + std::to_string(context_limit) +
                "-token context limit; start the service with --allow-truncate to explicitly truncate text tokens "
                "(the native template, media soft tokens and their paired media markers are never truncated)");
  }
  std::size_t needed = n - context_limit;
  std::vector<bool> remove(n, false);
  for (std::size_t i = n; i-- > prefix_len && needed > 0;) {
    if (is_protected[i]) continue;
    remove[i] = true;
    --needed;
  }
  if (needed > 0) {
    return fail("multimodal input of " + std::to_string(n) +
                " tokens exceeds the configured " + std::to_string(context_limit) +
                "-token context limit even after truncating every text token: the native WeMM template and paired "
                "media marker blocks require at least " + std::to_string(protected_count) +
                " protected tokens and are never truncated");
  }
  plan.ok = true;
  plan.truncated = true;
  plan.text_tokens_dropped = n - context_limit;
  plan.evaluated_tokens = context_limit;
  plan.chunks = chunk_count_for(context_limit);
  plan.token_ids.reserve(context_limit);
  for (std::size_t i = 0; i < n; ++i) {
    if (!remove[i]) plan.token_ids.push_back(token_ids[i]);
  }
  return plan;
}

}  // namespace ghostane
