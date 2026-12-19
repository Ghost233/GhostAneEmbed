#pragma once

// T38 shared media context planning. Text tokens, special markers and media
// soft tokens of one embedding sample are counted against one context budget.
// Bucket selection reuses the EmbeddingGemma 2 text length-bucket table; media
// blocks (begin marker + every soft token + end marker) are atomic and are
// never split or dropped by explicit truncation. Pure C++ and unit testable
// without Core ML or model assets.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "gemma_text_buckets.h"

namespace ghostane {

inline constexpr int64_t kGemmaImagePlaceholderTokenId = 258880;  // <|image|>
inline constexpr int64_t kGemmaImageBeginTokenId = 255999;        // <|image>
inline constexpr int64_t kGemmaImageEndTokenId = 258882;          // <image|>
inline constexpr int64_t kGemmaAudioPlaceholderTokenId = 258881;  // <|audio|>
inline constexpr int64_t kGemmaAudioBeginTokenId = 256000;        // <|audio>
inline constexpr int64_t kGemmaAudioEndTokenId = 258883;          // <audio|>
inline constexpr int64_t kGemmaVideoPlaceholderTokenId = 258884;  // <|video|>
// Standalone SentencePiece whitespace token ("▁") emitted around canonical
// placeholder separators. Explicit truncation removes text content tokens
// before these separators; only after every content token is gone may edge
// separators (directly after bos or before eos) be dropped, preserving clean
// canonical marker spacing.
inline constexpr int64_t kGemmaStandaloneSpaceTokenId = 236743;

enum class GemmaMediaKind { kImage, kAudio, kVideo };

const char *gemma_media_kind_name(GemmaMediaKind kind);
const char *gemma_media_placeholder_text(GemmaMediaKind kind);
int64_t gemma_media_placeholder_token_id(GemmaMediaKind kind);

// Geometry of one media item inside a shared context. Image: one block with
// all image soft tokens. Audio: one block with the valid audio soft tokens.
// Video: one block per sampled frame; each block is begin + soft_per_block +
// end. Marker pairs and soft tokens are atomic.
struct GemmaMediaGeometry {
  GemmaMediaKind kind = GemmaMediaKind::kImage;
  int soft_tokens_per_block = 0;
  int blocks = 1;
};

// Rows one media placeholder contributes after expansion: for each block
// 2 markers + soft_tokens_per_block soft tokens.
std::size_t gemma_media_expanded_rows(const GemmaMediaGeometry &geometry);

struct GemmaSharedContextPlan {
  bool ok = false;
  bool truncated = false;
  std::size_t original_rows = 0;
  std::size_t evaluated_rows = 0;
  std::size_t text_rows_dropped = 0;
  std::size_t context_limit = 0;
  GemmaTextBucket bucket;
  // Evaluated token ids with bos/eos and exactly one protected placeholder per
  // provided media kind. Ordinary text tokens may be dropped only by explicit
  // truncation, from the tail of the ordinary-token sequence.
  std::vector<int64_t> evaluated_token_ids;
  std::string error;
};

// Plans one shared multimodal context:
//   original_rows = token_ids - placeholders + sum(media expanded rows)
// Over-limit inputs are rejected unless allow_truncate is true. With explicit
// truncation only unprotected ordinary tokens are removed (right to left,
// keeping bos/eos and every media placeholder), so the evaluated row count
// becomes exactly context_limit. If protected rows alone exceed context_limit
// the plan is rejected: media soft tokens are never truncated. The evaluated
// rows select the smallest available text bucket covering them.
GemmaSharedContextPlan plan_gemma_shared_context(const std::vector<GemmaTextBucket> &available,
                                                 std::size_t context_limit, bool allow_truncate,
                                                 const std::vector<int64_t> &token_ids,
                                                 const std::vector<GemmaMediaGeometry> &media);

}  // namespace ghostane
