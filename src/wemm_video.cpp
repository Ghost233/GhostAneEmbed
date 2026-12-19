#include "wemm_video.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "wemm_task_prompt.h"
#include "wemm_vision.h"

namespace ghostane {
namespace {

// Python round() for positive finite values: nearest integer, ties to even.
double python_round(double value) { return std::nearbyint(value); }

bool fail(std::string *error, const std::string &message) {
  if (error != nullptr) *error = message;
  return false;
}

}  // namespace

bool wemm_video_sample_indices(int total_frames, double source_fps, int max_frames,
                               std::vector<int> *indices, std::string *error) {
  if (indices == nullptr) return fail(error, "video sample indices output is null");
  indices->clear();
  if (total_frames <= 0) return fail(error, "video total frame count must be positive");
  if (!std::isfinite(source_fps) || source_fps <= 0.0) {
    return fail(error, "video source fps must be positive and finite");
  }
  if (max_frames <= 0) return fail(error, "video max_frames must be positive");
  const double step_d = python_round(source_fps / kWemmVideoSamplingFps);
  long long step = 1;
  if (step_d >= static_cast<double>(total_frames)) step = total_frames;
  else if (step_d > 1.0) step = static_cast<long long>(step_d);
  for (long long frame = 0; frame < total_frames; frame += step) {
    indices->push_back(static_cast<int>(frame));
  }
  if (static_cast<int>(indices->size()) > max_frames) {
    std::vector<int> uniform;
    uniform.reserve(static_cast<std::size_t>(max_frames));
    const double denom = static_cast<double>(std::max(1, max_frames - 1));
    for (int i = 0; i < max_frames; ++i) {
      const double raw = python_round(static_cast<double>(i) / denom *
                                      static_cast<double>(total_frames - 1));
      int index = static_cast<int>(raw);
      if (index < 0) index = 0;
      if (index >= total_frames) index = total_frames - 1;
      uniform.push_back(index);
    }
    indices->swap(uniform);
  }
  return true;
}

bool wemm_video_token_timestamps(const std::vector<double> &frame_timestamps, int grid_t,
                                 std::vector<double> *token_timestamps, std::string *error) {
  if (token_timestamps == nullptr) return fail(error, "video token timestamps output is null");
  token_timestamps->clear();
  if (grid_t <= 0) return fail(error, "video grid_t must be positive");
  const std::size_t expected_even = static_cast<std::size_t>(grid_t) * 2;
  if (frame_timestamps.size() != expected_even && frame_timestamps.size() + 1 != expected_even) {
    return fail(error, "decoded frame timestamps do not match the visual grid (expected grid_t*2 or grid_t*2-1 values)");
  }
  for (std::size_t i = 0; i < frame_timestamps.size(); ++i) {
    if (!std::isfinite(frame_timestamps[i]) || frame_timestamps[i] < 0.0) {
      return fail(error, "frame timestamps must be finite, non-negative and ordered");
    }
    if (i > 0 && frame_timestamps[i] < frame_timestamps[i - 1]) {
      return fail(error, "frame timestamps must be ordered");
    }
  }
  std::vector<double> times = frame_timestamps;
  if (times.size() % 2 != 0) times.push_back(times.back());
  std::vector<double> averaged;
  averaged.reserve(times.size() / 2);
  for (std::size_t i = 0; i + 1 < times.size(); i += 2) {
    averaged.push_back((times[i] + times[i + 1]) / 2.0);
  }
  if (averaged.empty()) {
    averaged.assign(static_cast<std::size_t>(grid_t), 0.0);
  } else if (averaged.size() < static_cast<std::size_t>(grid_t)) {
    averaged.resize(static_cast<std::size_t>(grid_t), averaged.back());
  }
  if (averaged.size() > static_cast<std::size_t>(grid_t)) averaged.resize(static_cast<std::size_t>(grid_t));
  *token_timestamps = std::move(averaged);
  return true;
}

bool wemm_split_canonical_video_prompt(const std::string &canonical_text, std::string *before,
                                       std::string *after, std::string *error) {
  static const std::string kMarker = "<|video|>";
  const std::size_t first = canonical_text.find(kMarker);
  if (first == std::string::npos) {
    return fail(error, "video prompt must contain exactly one <|video|> placeholder (found 0)");
  }
  if (canonical_text.find(kMarker, first + kMarker.size()) != std::string::npos) {
    return fail(error, "video prompt must contain exactly one <|video|> placeholder (found multiple); only one video per flat request is supported in this build");
  }
  if (before) *before = canonical_text.substr(0, first);
  if (after) *after = canonical_text.substr(first + kMarker.size());
  return true;
}

std::string wemm_render_video_prompt(const std::string &before, const std::string &after,
                                     int grid_t, int grid_h, int grid_w,
                                     const std::vector<double> &token_timestamps) {
  const int merged_h = std::max(1, grid_h / kWemmImageSpatialMergeSize);
  const int merged_w = std::max(1, grid_w / kWemmImageSpatialMergeSize);
  const int block_repeat = merged_h * merged_w;
  const int blocks = std::max(0, grid_t);
  std::string origin = "<|vision_start|>";
  for (int i = 0; i < block_repeat; ++i) origin += "<|video_pad|>";
  origin += "<|vision_end|>";
  auto timestamp_token = [](double seconds) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "<%.1f seconds>", seconds);
    return std::string(buffer);
  };
  // Qwen3VLProcessor first renders the template using metadata frames_indices
  // (0..padded-1 at sample_fps=1.0), i.e. temporal-pair averages 0.5,2.5,4.5,...
  // WeMM's _finalize_video_entry then walks template_timestamps in order and
  // replaces the first occurrence of `<template_timestamp><block>` with the
  // source-frame timestamp. Reproduce that exact sequential search/replace,
  // including the collision behavior when a resolved timestamp equals a later
  // template timestamp (official PyTorch output for the 64-frame overflow case
  // is intentionally matched token for token).
  std::string body;
  for (int t = 0; t < blocks; ++t) {
    body += timestamp_token(2.0 * static_cast<double>(t) + 0.5);
    body += origin;
  }
  for (int t = 0; t < blocks; ++t) {
    double seconds = 0.0;
    if (!token_timestamps.empty()) {
      seconds = t < static_cast<int>(token_timestamps.size())
                    ? token_timestamps[static_cast<std::size_t>(t)]
                    : token_timestamps.back();
    }
    const std::string base = timestamp_token(2.0 * static_cast<double>(t) + 0.5);
    const std::string replacement = timestamp_token(seconds) + origin;
    const std::string with_leading = base + origin;
    std::size_t pos = body.find(with_leading);
    if (pos != std::string::npos) {
      body.replace(pos, with_leading.size(), replacement);
    } else {
      pos = body.find(origin);
      if (pos != std::string::npos) body.replace(pos, origin.size(), replacement);
    }
  }
  std::string rendered;
  rendered.reserve(96 + before.size() + after.size() + body.size());
  rendered += "\n<|im_start|>user\n";
  rendered += trim_python_whitespace(before);
  rendered += "<|vision_start|>";
  rendered += body;
  rendered += "<|vision_end|>";
  rendered += trim_python_whitespace(after);
  rendered += "<|im_end|>\n";
  return rendered;
}

bool wemm_build_video_position_ids(const std::vector<int> &input_ids, int grid_t, int grid_h,
                                   int grid_w, std::vector<int> *pos_t, std::vector<int> *pos_h,
                                   std::vector<int> *pos_w, std::string *error) {
  const int L = static_cast<int>(input_ids.size());
  if (L <= 0) return fail(error, "native video template is empty");
  if (grid_t <= 0) return fail(error, "video grid_t must be positive");
  if (grid_h <= 0 || grid_w <= 0 || grid_h % kWemmImageSpatialMergeSize != 0 ||
      grid_w % kWemmImageSpatialMergeSize != 0) {
    return fail(error, "video grid must have positive even height and width");
  }
  const int merged_h = grid_h / kWemmImageSpatialMergeSize;
  const int merged_w = grid_w / kWemmImageSpatialMergeSize;
  const int block_tokens = merged_h * merged_w;
  const int expected_video_tokens = grid_t * block_tokens;
  int image_tokens = 0, video_tokens = 0, video_blocks = 0;
  for (int i = 0; i < L; ++i) {
    const int id = input_ids[static_cast<std::size_t>(i)];
    if (id == kWemmImageTokenId) ++image_tokens;
    if (id == kWemmVideoTokenId) ++video_tokens;
    if (id == kWemmVisionStartTokenId && i + 1 < L) {
      const int next = input_ids[static_cast<std::size_t>(i + 1)];
      if (next == kWemmImageTokenId) return fail(error, "video template contains image tokens; mixed image/video requests are not supported in this build");
      if (next == kWemmVideoTokenId) ++video_blocks;
    }
  }
  if (image_tokens > 0) {
    return fail(error, "video template contains image tokens; mixed image/video requests are not supported in this build");
  }
  if (video_tokens != expected_video_tokens) {
    return fail(error, "native video template video_pad count " + std::to_string(video_tokens) +
                       " does not match video grid (" + std::to_string(expected_video_tokens) + " expected)");
  }
  if (video_blocks != grid_t) {
    return fail(error, "native video template has " + std::to_string(video_blocks) +
                       " timestamped video blocks but grid_t is " + std::to_string(grid_t));
  }
  std::vector<int> t(static_cast<std::size_t>(L)), h(static_cast<std::size_t>(L)),
      w(static_cast<std::size_t>(L));
  int st = 0;
  int base = 0;  // official st_idx = max(previous llm_pos_ids_list) + 1
  for (int block = 0; block < grid_t; ++block) {
    int ed = -1;
    for (int i = st; i < L; ++i) {
      if (input_ids[static_cast<std::size_t>(i)] == kWemmVideoTokenId) { ed = i; break; }
    }
    if (ed < 0) return fail(error, "native video template is missing <|video_pad|> tokens");
    if (ed == 0 || input_ids[static_cast<std::size_t>(ed - 1)] != kWemmVisionStartTokenId) {
      return fail(error, "native video template video_pad block must follow <|vision_start|>");
    }
    const int text_len = ed - st;
    for (int k = 0; k < text_len; ++k) {
      const std::size_t index = static_cast<std::size_t>(st + k);
      t[index] = h[index] = w[index] = base + k;
    }
    const int grid_base = base + text_len;
    for (int r = 0; r < merged_h; ++r) {
      for (int c = 0; c < merged_w; ++c) {
        const std::size_t index = static_cast<std::size_t>(ed + r * merged_w + c);
        t[index] = grid_base;  // llm_grid_t = 1 per timestamped block
        h[index] = grid_base + r;
        w[index] = grid_base + c;
      }
    }
    st = ed + block_tokens;
    base += text_len + std::max(merged_h, merged_w);
  }
  if (st > L) return fail(error, "native video template video block exceeds token sequence");
  for (int k = 0; st + k < L; ++k) {
    const std::size_t index = static_cast<std::size_t>(st + k);
    t[index] = h[index] = w[index] = base + k;
  }
  if (pos_t) *pos_t = std::move(t);
  if (pos_h) *pos_h = std::move(h);
  if (pos_w) *pos_w = std::move(w);
  return true;
}

}  // namespace ghostane
