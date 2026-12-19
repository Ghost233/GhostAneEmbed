#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "image_decode.h"

namespace ghostane {

// WeMM-Embedding-Omni-0.9B video front end (official embedding_inference:
// max_frames=64, default sample_fps=1.0, pure-video timestamps from source
// frame index / source fps, temporal_patch_size=2, spatial merge 2x2).
inline constexpr int kWemmVideoTokenId = 248057;
inline constexpr double kWemmVideoSamplingFps = 1.0;
inline constexpr int kWemmVideoDefaultMaxFrames = 64;

struct WemmVideoMetadata {
  int total_frames = 0;
  double source_fps = 0.0;
  double duration_seconds = 0.0;
  int width = 0;
  int height = 0;
};

// RGB8 frames selected by the official WeMM load_video_frames/decode_video
// rule (fps=1, max_frames from embedding_inference, PyAV pyav_video).
struct WemmDecodedVideo {
  WemmVideoMetadata metadata;
  std::vector<int> frame_indices;
  std::vector<double> frame_timestamps;  // frame_indices[i] / source_fps
  std::vector<DecodedImage> frames;
};

// Official PyAV pure-video sampling: indices = range(0,total,max(1,round(fps/target)))
// uniformly overflows to max_frames when longer.
bool wemm_video_sample_indices(int total_frames, double source_fps, int max_frames,
                               std::vector<int> *indices, std::string *error);

// Official _calculate_qwen3_video_timestamps(frame_times, 1.0, temporal_patch_size=2):
// odd frame lists repeat the final timestamp; consecutive pairs are averaged.
bool wemm_video_token_timestamps(const std::vector<double> &frame_timestamps, int grid_t,
                                 std::vector<double> *token_timestamps, std::string *error);

struct WemmVideoPreprocessInfo {
  int original_width = 0;
  int original_height = 0;
  int resized_width = 0;
  int resized_height = 0;
  int sampled_frames = 0;
  int padded_frames = 0;
  int grid_t = 0;
  int grid_h = 0;
  int grid_w = 0;
  int patches = 0;
  int merged_tokens = 0;
  // [patches, 1536] merged-block ordered patches: temporal pair, merged row,
  // merged col, intra 2x2 patch, channel, temporal slot, 16x16 spatial.
  std::vector<float> pixel_values;
};

// Path-video preprocessing (official qwen_vl_utils fetch_image resize):
// smart_resize factor=64 within [4096, 262144] px, Pillow 13 bicubic uint8
// antialias resize per frame, temporal pair padding by repeating the last
// frame, (v-127.5)/127.5 normalization and official patch flatten layout.
bool prepare_wemm_video_inputs(const std::vector<DecodedImage> &frames,
                               WemmVideoPreprocessInfo *out, std::string *error);

// Native WeMM video prompt template. The HTTP layer canonicalizes a flat
// sample to a prompt containing exactly one <|video|> placeholder.
bool wemm_split_canonical_video_prompt(const std::string &canonical_text, std::string *before,
                                       std::string *after, std::string *error);
std::string wemm_render_video_prompt(const std::string &before, const std::string &after,
                                     int grid_t, int grid_h, int grid_w,
                                     const std::vector<double> &token_timestamps);

// Official get_rope_index_qwen3_5 3-D MRoPE positions for one video sample
// split into grid_t temporal blocks, each with a 1 x grid_h x grid_w grid.
bool wemm_build_video_position_ids(const std::vector<int> &input_ids, int grid_t, int grid_h,
                                   int grid_w, std::vector<int> *pos_t, std::vector<int> *pos_h,
                                   std::vector<int> *pos_w, std::string *error);

// Offline AVFoundation decode of a validated local video path or
// data:video/...;base64 URI. Rejects remote URLs, missing/corrupt files,
// audio-only or unsupported containers without any network access. Selects
// frames using wemm_video_sample_indices and returns RGB8 source frames.
bool decode_wemm_video_source(const std::string &source, WemmDecodedVideo *out, std::string *error,
                               int max_frames = kWemmVideoDefaultMaxFrames);

}  // namespace ghostane
