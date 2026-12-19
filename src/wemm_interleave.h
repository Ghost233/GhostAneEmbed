#pragma once

// T43b: WeMM-Embedding-Omni-0.9B image/audio/text interleaving. Pure C++
// planning/rendering for one embedding sample containing any ordered mix of
// several images, several audio segments and text. The unified HTTP layer
// canonicalizes text with one <|image|> / <|audio|> placeholder per media item
// in official order; this module validates that order, renders the native
// WeMM user-turn prompt with official placeholders (including standalone
// multi-audio grouping blocks supplied by the caller) and builds the official
// get_rope_index_qwen3_5 positions: each image contributes a 3-D (T,H,W) MRoPE
// grid while text, markers and 1-D audio tokens advance sequentially.

#include <cstddef>
#include <string>
#include <vector>

namespace ghostane {

enum class WemmInterleaveMediaKind { kImage, kAudio };

struct WemmInterleaveMedia {
  WemmInterleaveMediaKind kind = WemmInterleaveMediaKind::kImage;
  std::string source;
};

enum class WemmInterleaveTokenKind { kText, kImage, kAudio };

struct WemmInterleaveToken {
  WemmInterleaveTokenKind kind = WemmInterleaveTokenKind::kText;
  std::string text;           // raw text segment for kText (unstripped)
  std::size_t media_index = 0;  // index into ordered media for media tokens
};

// Parses canonical_text (<|image|>, <|audio|> placeholders) against an ordered
// media list. Every placeholder must consume the next media item and its kind
// must match; every media item must be referenced exactly once. Tokens keep
// exact sequence order for rendering and position construction.
bool wemm_parse_interleaved_prompt(const std::string &canonical_text,
                                   const std::vector<WemmInterleaveMedia> &media,
                                   std::vector<WemmInterleaveToken> *tokens,
                                   std::string *error);

// Renders the native WeMM user-turn prompt from parsed tokens. image_tokens
// has one merged image-soft-token count per image media; audio_blocks has one
// rendered native <|audio_start|>...<|audio_end|> block per audio media (both
// in media order). Like the official _build_message_content, each text
// segment is Python-stripped around the media placeholders.
bool wemm_render_interleaved_prompt(const std::vector<WemmInterleaveToken> &tokens,
                                     const std::vector<int> &image_tokens,
                                     const std::vector<std::string> &audio_blocks,
                                     std::string *rendered, std::string *error);

// Native audio block for an audio source inside a mixed image+audio sample:
// official self.processor runs with enable_audio_timestamps=False, so the
// block is <|audio_start|> + audio_pad * audio_tokens + <|audio_end|> with no
// timestamp tokens. (Standalone all-audio samples use the existing
// wemm_audio_prompt_block grouping/timestamp path instead.)
std::string wemm_audio_mixed_prompt_block(int audio_tokens);

// Official get_rope_index_qwen3_5 positions for an interleaved image/audio/text
// token sequence. image_grids holds one {grid_t, grid_h, grid_w} per image in
// sequence order. Audio tokens and all non-image tokens advance 1-D along all
// three axes; each image block receives its own grid positions.
bool wemm_build_interleaved_position_ids(const std::vector<int> &input_ids,
                                         const std::vector<std::vector<int>> &image_grids,
                                         std::vector<int> *pos_t,
                                         std::vector<int> *pos_h,
                                         std::vector<int> *pos_w,
                                         std::string *error);

}  // namespace ghostane
