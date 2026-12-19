#include "gemma_media_context.h"

#include <algorithm>

namespace ghostane {
const char *gemma_media_kind_name(GemmaMediaKind kind) {
  switch (kind) {
    case GemmaMediaKind::kImage:
      return "image";
    case GemmaMediaKind::kAudio:
      return "audio";
    case GemmaMediaKind::kVideo:
      return "video";
  }
  return "media";
}

const char *gemma_media_placeholder_text(GemmaMediaKind kind) {
  switch (kind) {
    case GemmaMediaKind::kImage:
      return "<|image|>";
    case GemmaMediaKind::kAudio:
      return "<|audio|>";
    case GemmaMediaKind::kVideo:
      return "<|video|>";
  }
  return "";
}

int64_t gemma_media_placeholder_token_id(GemmaMediaKind kind) {
  switch (kind) {
    case GemmaMediaKind::kImage:
      return kGemmaImagePlaceholderTokenId;
    case GemmaMediaKind::kAudio:
      return kGemmaAudioPlaceholderTokenId;
    case GemmaMediaKind::kVideo:
      return kGemmaVideoPlaceholderTokenId;
  }
  return -1;
}

std::size_t gemma_media_expanded_rows(const GemmaMediaGeometry &geometry) {
  if (geometry.soft_tokens_per_block <= 0 || geometry.blocks <= 0) return 0;
  return static_cast<std::size_t>(geometry.blocks) *
         (static_cast<std::size_t>(geometry.soft_tokens_per_block) + 2);
}

GemmaSharedContextPlan plan_gemma_shared_context(const std::vector<GemmaTextBucket> &available,
                                                 std::size_t context_limit, bool allow_truncate,
                                                 const std::vector<int64_t> &token_ids,
                                                 const std::vector<GemmaMediaGeometry> &media) {
  GemmaSharedContextPlan plan;
  plan.context_limit = context_limit;
  auto fail = [&](const std::string &message) {
    plan.ok = false;
    plan.error = message;
    return plan;
  };
  if (available.empty()) return fail("model provides no supported EmbeddingGemma 2 text length bucket functions");
  if (context_limit == 0) return fail("context limit must be positive (resolve -c 0 to the model default first)");
  if (token_ids.empty()) return fail("tokenizer produced no tokens for the multimodal prompt");

  const GemmaMediaKind kinds[] = {GemmaMediaKind::kImage, GemmaMediaKind::kAudio, GemmaMediaKind::kVideo};
  // T54a2: one geometry per media item in placeholder order. A sample may
  // carry several items of the same kind (ordered multi-image documents);
  // each kind's placeholder count must equal its geometry count, and the
  // placeholders expand in order with the geometry list for that kind.
  std::vector<const GemmaMediaGeometry *> geometries_by_kind[3];
  std::size_t expanded_media_rows = 0;
  for (const GemmaMediaGeometry &geometry : media) {
    if (geometry.soft_tokens_per_block <= 0) {
      return fail("invalid " + std::string(gemma_media_kind_name(geometry.kind)) +
                  " media geometry: soft tokens must be positive");
    }
    if (geometry.blocks <= 0) {
      return fail("invalid " + std::string(gemma_media_kind_name(geometry.kind)) +
                  " media geometry: frame blocks must be positive");
    }
    const std::size_t index = static_cast<std::size_t>(geometry.kind);
    geometries_by_kind[index].push_back(&geometry);
    expanded_media_rows += gemma_media_expanded_rows(geometry);
  }

  std::size_t placeholder_counts[3] = {0, 0, 0};
  for (std::size_t i = 0; i < token_ids.size(); ++i) {
    for (std::size_t k = 0; k < 3; ++k) {
      if (token_ids[i] == gemma_media_placeholder_token_id(kinds[k])) ++placeholder_counts[k];
    }
  }
  for (std::size_t k = 0; k < 3; ++k) {
    const std::size_t expected_count = geometries_by_kind[k].size();
    if (expected_count == 0 && placeholder_counts[k] != 0) {
      return fail("multimodal prompt contains " + std::string(gemma_media_placeholder_text(kinds[k])) +
                  " placeholder but no " + gemma_media_kind_name(kinds[k]) + " input was provided");
    }
    if (expected_count == 1 && placeholder_counts[k] != 1) {
      return fail("multimodal prompt must contain exactly one " + std::string(gemma_media_placeholder_text(kinds[k])) +
                  " placeholder for the provided " + gemma_media_kind_name(kinds[k]) + " input (found " +
                  std::to_string(placeholder_counts[k]) + ")");
    }
    if (expected_count > 1 && placeholder_counts[k] != expected_count) {
      return fail("multimodal prompt must contain exactly " + std::to_string(expected_count) + " " +
                  std::string(gemma_media_placeholder_text(kinds[k])) + " placeholders for the provided " +
                  std::to_string(expected_count) + " " + gemma_media_kind_name(kinds[k]) + " inputs (found " +
                  std::to_string(placeholder_counts[k]) + ")");
    }
  }

  plan.original_rows = token_ids.size() - media.size() + expanded_media_rows;
  if (plan.original_rows <= context_limit) {
    plan.ok = true;
    plan.evaluated_rows = plan.original_rows;
    plan.evaluated_token_ids = token_ids;
  } else {
    if (!allow_truncate) {
      return fail("multimodal input is too long: " + std::to_string(plan.original_rows) +
                  " evaluated tokens exceeds the configured " + std::to_string(context_limit) +
                  "-token context limit; start the service with --allow-truncate to explicitly truncate text tokens "
                  "(media soft tokens and their paired markers are never truncated)");
    }
    const std::size_t needed = plan.original_rows - context_limit;
    // Protected rows: bos (first token), eos (last token) and each media
    // placeholder expansion (begin marker + every soft token + end marker).
    // Text content tokens are removed first, right to left. Standalone marker
    // separators ("▁", token 236743) are kept while adjacent text content
    // remains so canonical prompts stay clean; only after every content token
    // is gone may those separators be dropped (leading edge first, then
    // trailing edge, then interior separators), while media blocks and bos/eos
    // are never touched.
    std::vector<bool> keep(token_ids.size(), true);
    std::vector<std::size_t> content_indices;
    for (std::size_t i = 1; i + 1 < token_ids.size(); ++i) {
      if (token_ids[i] == kGemmaStandaloneSpaceTokenId) continue;
      if (token_ids[i] == kGemmaImagePlaceholderTokenId || token_ids[i] == kGemmaAudioPlaceholderTokenId ||
          token_ids[i] == kGemmaVideoPlaceholderTokenId) {
        continue;
      }
      content_indices.push_back(i);
    }
    std::size_t remaining = needed;
    while (remaining > 0 && !content_indices.empty()) {
      keep[content_indices.back()] = false;
      content_indices.pop_back();
      --remaining;
    }
    if (remaining > 0) {
      for (std::size_t i = 1; i + 1 < token_ids.size() && remaining > 0; ++i) {
        if (token_ids[i] != kGemmaStandaloneSpaceTokenId) continue;
        bool prefix_removed = true;
        for (std::size_t j = 1; j < i; ++j) {
          if (keep[j]) {
            prefix_removed = false;
            break;
          }
        }
        if (prefix_removed) {
          keep[i] = false;
          --remaining;
        }
      }
    }
    if (remaining > 0) {
      for (std::size_t i = token_ids.size(); i-- > 1 && remaining > 0;) {
        if (token_ids[i] != kGemmaStandaloneSpaceTokenId) continue;
        bool suffix_removed = true;
        for (std::size_t j = i + 1; j + 1 < token_ids.size(); ++j) {
          if (keep[j]) {
            suffix_removed = false;
            break;
          }
        }
        if (suffix_removed) {
          keep[i] = false;
          --remaining;
        }
      }
    }
    if (remaining > 0) {
      for (std::size_t i = token_ids.size(); i-- > 1 && remaining > 0;) {
        if (token_ids[i] == kGemmaStandaloneSpaceTokenId && keep[i]) {
          keep[i] = false;
          --remaining;
        }
      }
    }
    if (remaining > 0) {
      // Only bos/eos and media blocks remain; compute their expanded rows for
      // the explicit never-truncate diagnostic.
      std::size_t kept_placeholders = 0;
      for (std::size_t i = 0; i < token_ids.size(); ++i) {
        if (!keep[i]) continue;
        if (token_ids[i] == kGemmaImagePlaceholderTokenId || token_ids[i] == kGemmaAudioPlaceholderTokenId ||
            token_ids[i] == kGemmaVideoPlaceholderTokenId) {
          ++kept_placeholders;
        }
      }
      const std::size_t kept_tokens = 2 + kept_placeholders;
      const std::size_t protected_evaluated = kept_tokens - kept_placeholders + expanded_media_rows;
      return fail("multimodal input exceeds the configured " + std::to_string(context_limit) +
                  "-token context limit even after truncating every text token: media soft tokens and their paired "
                  "markers require at least " + std::to_string(protected_evaluated) +
                  " evaluated tokens and are never truncated");
    }
    plan.ok = true;
    plan.truncated = true;
    plan.text_rows_dropped = needed;
    plan.evaluated_rows = plan.original_rows - needed;
    plan.evaluated_token_ids.clear();
    for (std::size_t i = 0; i < token_ids.size(); ++i) {
      if (keep[i]) plan.evaluated_token_ids.push_back(token_ids[i]);
    }
  }

  if (plan.evaluated_rows == 0) return fail("explicit truncation produced no tokens for the multimodal input");
  const GemmaTextBucket *selected = nullptr;
  for (const GemmaTextBucket &bucket : available) {
    if (bucket.tokens >= plan.evaluated_rows) {
      selected = &bucket;
      break;
    }
  }
  if (selected == nullptr) {
    return fail("multimodal input is too long: " + std::to_string(plan.evaluated_rows) +
                " evaluated tokens cannot be covered by any available text length bucket (largest is " +
                std::to_string(available.back().tokens) + " tokens)");
  }
  plan.bucket = *selected;
  return plan;
}

}  // namespace ghostane