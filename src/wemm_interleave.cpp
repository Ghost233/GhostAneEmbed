#include "wemm_interleave.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "wemm_task_prompt.h"
#include "wemm_video.h"
#include "wemm_vision.h"

namespace ghostane {
namespace {

constexpr const char *kImagePlaceholder = "<|image|>";
constexpr const char *kAudioPlaceholder = "<|audio|>";
constexpr const char *kImagePadToken = "<|image_pad|>";
constexpr const char *kAudioPadToken = "<|audio_pad|>";

bool fail(std::string *error, const std::string &message) {
  if (error != nullptr) *error = message;
  return false;
}

}  // namespace

bool wemm_parse_interleaved_prompt(const std::string &canonical_text,
                                   const std::vector<WemmInterleaveMedia> &media,
                                   std::vector<WemmInterleaveToken> *tokens,
                                   std::string *error) {
  if (tokens == nullptr) return fail(error, "interleaved prompt token output is null");
  tokens->clear();
  const std::string image_marker(kImagePlaceholder);
  const std::string audio_marker(kAudioPlaceholder);
  std::size_t cursor = 0;
  std::size_t media_cursor = 0;
  bool pending_text = false;
  std::string pending;
  auto flush_text = [&]() {
    if (pending_text && !pending.empty()) {
      WemmInterleaveToken token;
      token.kind = WemmInterleaveTokenKind::kText;
      token.text = pending;
      tokens->push_back(std::move(token));
    }
    pending.clear();
    pending_text = false;
  };
  while (cursor < canonical_text.size()) {
    const std::size_t next_image = canonical_text.find(image_marker, cursor);
    const std::size_t next_audio = canonical_text.find(audio_marker, cursor);
    std::size_t at = std::string::npos;
    WemmInterleaveMediaKind kind = WemmInterleaveMediaKind::kImage;
    std::size_t marker_length = 0;
    if (next_image != std::string::npos &&
        (next_audio == std::string::npos || next_image < next_audio)) {
      at = next_image;
      kind = WemmInterleaveMediaKind::kImage;
      marker_length = image_marker.size();
    } else if (next_audio != std::string::npos) {
      at = next_audio;
      kind = WemmInterleaveMediaKind::kAudio;
      marker_length = audio_marker.size();
    } else {
      pending += canonical_text.substr(cursor);
      pending_text = true;
      cursor = canonical_text.size();
      break;
    }
    if (at > cursor) {
      pending += canonical_text.substr(cursor, at - cursor);
      pending_text = true;
    }
    flush_text();
    if (media_cursor >= media.size()) {
      return fail(error, "canonical prompt contains more <|image|>/<|audio|> placeholders than the ordered media list (" +
                              std::to_string(media.size()) + " media items)");
    }
    if (media[media_cursor].kind != kind) {
      return fail(error, "canonical prompt placeholder order does not match ordered media at position " +
                              std::to_string(media_cursor) + ": expected " +
                              (media[media_cursor].kind == WemmInterleaveMediaKind::kImage ? "<|image|>" : "<|audio|>") +
                              " but the prompt has " + (kind == WemmInterleaveMediaKind::kImage ? "<|image|>" : "<|audio|>"));
    }
    WemmInterleaveToken token;
    token.kind = kind == WemmInterleaveMediaKind::kImage ? WemmInterleaveTokenKind::kImage
                                                         : WemmInterleaveTokenKind::kAudio;
    token.media_index = media_cursor;
    tokens->push_back(std::move(token));
    ++media_cursor;
    cursor = at + marker_length;
  }
  flush_text();
  if (media_cursor != media.size()) {
    std::size_t remaining_images = 0, remaining_audio = 0;
    for (std::size_t i = media_cursor; i < media.size(); ++i) {
      if (media[i].kind == WemmInterleaveMediaKind::kImage) ++remaining_images;
      else ++remaining_audio;
    }
    return fail(error, std::string("canonical prompt has fewer <|image|>/<|audio|> placeholders than the ordered media list (") +
                            "consumed " + std::to_string(media_cursor) + " of " + std::to_string(media.size()) +
                            " items; missing placeholders for " + std::to_string(remaining_images) + " image(s) and " +
                            std::to_string(remaining_audio) + " audio source(s))");
  }
  return true;
}

bool wemm_render_interleaved_prompt(const std::vector<WemmInterleaveToken> &tokens,
                                     const std::vector<int> &image_tokens,
                                     const std::vector<std::string> &audio_blocks,
                                     std::string *rendered, std::string *error) {
  if (rendered == nullptr) return fail(error, "interleaved rendered prompt output is null");
  std::string out;
  out.reserve(128);
  out += "\n<|im_start|>user\n";
  std::size_t image_index = 0, audio_index = 0;
  for (const WemmInterleaveToken &token : tokens) {
    switch (token.kind) {
      case WemmInterleaveTokenKind::kText:
        try {
          out += trim_python_whitespace(token.text);
        } catch (const std::exception &e) {
          return fail(error, std::string("text segment is not valid UTF-8: ") + e.what());
        }
        break;
      case WemmInterleaveTokenKind::kImage: {
        if (image_index >= image_tokens.size()) {
          return fail(error, "interleaved prompt has more <|image|> blocks than prepared images");
        }
        const int count = image_tokens[image_index++];
        if (count <= 0) return fail(error, "image merged token count must be positive");
        out += "<|vision_start|>";
        for (int i = 0; i < count; ++i) out += kImagePadToken;
        out += "<|vision_end|>";
        break;
      }
      case WemmInterleaveTokenKind::kAudio: {
        if (audio_index >= audio_blocks.size()) {
          return fail(error, "interleaved prompt has more <|audio|> blocks than prepared audio sources");
        }
        const std::string &block = audio_blocks[audio_index++];
        if (block.empty()) return fail(error, "audio prompt block is empty");
        out += block;
        break;
      }
    }
  }
  if (image_index != image_tokens.size()) {
    return fail(error, "prepared image count " + std::to_string(image_tokens.size()) +
                            " does not match interleaved prompt image placeholders " + std::to_string(image_index));
  }
  if (audio_index != audio_blocks.size()) {
    return fail(error, "prepared audio count " + std::to_string(audio_blocks.size()) +
                            " does not match interleaved prompt audio placeholders " + std::to_string(audio_index));
  }
  out += "<|im_end|>\n";
  *rendered = std::move(out);
  return true;
}

std::string wemm_audio_mixed_prompt_block(int audio_tokens) {
  std::string out;
  if (audio_tokens < 0) audio_tokens = 0;
  out.reserve(32 + static_cast<std::size_t>(audio_tokens) * 13);
  out += "<|audio_start|>";
  for (int i = 0; i < audio_tokens; ++i) out += kAudioPadToken;
  out += "<|audio_end|>";
  return out;
}

bool wemm_build_interleaved_position_ids(const std::vector<int> &input_ids,
                                         const std::vector<std::vector<int>> &image_grids,
                                         std::vector<int> *pos_t,
                                         std::vector<int> *pos_h,
                                         std::vector<int> *pos_w,
                                         std::string *error) {
  const int L = static_cast<int>(input_ids.size());
  if (L <= 0) return fail(error, "interleaved native template is empty");
  if (input_ids.back() != kWemmEmbeddingTokenId) {
    return fail(error, "interleaved native template must end with <embedding> token id " +
                            std::to_string(kWemmEmbeddingTokenId));
  }
  int image_pad_total = 0, image_pad_expected = 0;
  int vision_starts = 0, vision_ends = 0, video_tokens = 0;
  for (const int id : input_ids) {
    if (id == kWemmImageTokenId) ++image_pad_total;
    if (id == kWemmVisionStartTokenId) ++vision_starts;
    if (id == kWemmVisionEndTokenId) ++vision_ends;
    if (id == kWemmVideoTokenId) ++video_tokens;
  }
  if (video_tokens > 0) {
    return fail(error, "interleaved image/audio positions received <|video_pad|> tokens; video interleaving is unsupported");
  }
  if (vision_starts != static_cast<int>(image_grids.size()) ||
      vision_ends != static_cast<int>(image_grids.size())) {
    return fail(error, "interleaved template <|vision_start|>/<|vision_end|> marker count (" + std::to_string(vision_starts) + "/" +
                            std::to_string(vision_ends) + ") does not match image count " +
                            std::to_string(image_grids.size()));
  }
  struct Grid { int merged_h = 0; int merged_w = 0; };
  std::vector<Grid> grids;
  grids.reserve(image_grids.size());
  for (std::size_t g = 0; g < image_grids.size(); ++g) {
    const std::vector<int> &grid = image_grids[g];
    if (grid.size() != 3 || grid[0] != 1) {
      return fail(error, "image grid at index " + std::to_string(g) +
                              " must be {grid_t=1, grid_h, grid_w}");
    }
    if (grid[1] <= 0 || grid[2] <= 0 || grid[1] % kWemmImageSpatialMergeSize != 0 ||
        grid[2] % kWemmImageSpatialMergeSize != 0) {
      return fail(error, "image grid at index " + std::to_string(g) +
                              " must have positive even height and width");
    }
    Grid parsed;
    parsed.merged_h = grid[1] / kWemmImageSpatialMergeSize;
    parsed.merged_w = grid[2] / kWemmImageSpatialMergeSize;
    image_pad_expected += parsed.merged_h * parsed.merged_w;
    grids.push_back(parsed);
  }
  if (image_pad_total != image_pad_expected) {
    return fail(error, "native interleaved template image_pad count " + std::to_string(image_pad_total) +
                            " does not match image grids (" + std::to_string(image_pad_expected) + " expected)");
  }
  std::vector<int> t(static_cast<std::size_t>(L)), h(static_cast<std::size_t>(L)),
      w(static_cast<std::size_t>(L));
  int st = 0;
  int base = 0;  // official st_idx = max(previous llm_pos_ids_list) + 1
  for (const Grid &grid : grids) {
    int ed = -1;
    for (int i = st; i < L; ++i) {
      if (input_ids[static_cast<std::size_t>(i)] == kWemmImageTokenId) { ed = i; break; }
    }
    if (ed < 0) return fail(error, "native interleaved template is missing <|image_pad|> tokens");
    if (ed == 0 || input_ids[static_cast<std::size_t>(ed - 1)] != kWemmVisionStartTokenId) {
      return fail(error, "native interleaved image_pad block must follow <|vision_start|>");
    }
    const int image_tokens = grid.merged_h * grid.merged_w;
    if (ed + image_tokens >= L) {
      return fail(error, "native interleaved image block exceeds token sequence");
    }
    for (int k = 0; k < image_tokens; ++k) {
      if (input_ids[static_cast<std::size_t>(ed + k)] != kWemmImageTokenId) {
        return fail(error, "native interleaved image_pad count does not match image grid (" +
                                std::to_string(image_tokens) + " merged tokens expected)");
      }
    }
    if (input_ids[static_cast<std::size_t>(ed + image_tokens)] != kWemmVisionEndTokenId) {
      return fail(error, "native interleaved image block does not end with <|vision_end|>");
    }
    const int text_len = ed - st;
    for (int k = 0; k < text_len; ++k) {
      const std::size_t index = static_cast<std::size_t>(st + k);
      t[index] = h[index] = w[index] = base + k;
    }
    const int grid_base = base + text_len;
    int cursor = ed;
    for (int hi = 0; hi < grid.merged_h; ++hi) {
      for (int wi = 0; wi < grid.merged_w; ++wi) {
        const std::size_t index = static_cast<std::size_t>(cursor++);
        t[index] = grid_base;  // official image_grid_thw temporal dim is always 1
        h[index] = grid_base + hi;
        w[index] = grid_base + wi;
      }
    }
    st = ed + image_tokens;
    base = grid_base + std::max(grid.merged_h, grid.merged_w);
  }
  if (st > L) return fail(error, "native interleaved image block exceeds token sequence");
  for (int k = 0; st + k < L; ++k) {
    const std::size_t index = static_cast<std::size_t>(st + k);
    t[index] = h[index] = w[index] = base + k;
  }
  if (pos_t != nullptr) *pos_t = std::move(t);
  if (pos_h != nullptr) *pos_h = std::move(h);
  if (pos_w != nullptr) *pos_w = std::move(w);
  return true;
}

}  // namespace ghostane
