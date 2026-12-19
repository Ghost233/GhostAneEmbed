#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "image_decode.h"
#include "wemm_audio.h"

namespace ghostane {

// WeMM-Embedding-Omni-0.9B video front end (official embedding_inference:
// max_frames=64, default sample_fps=1.0, pure-video timestamps from source
// frame index / source fps, temporal_patch_size=2, spatial merge 2x2).
inline constexpr int kWemmVideoTokenId = 248057;
inline constexpr double kWemmVideoSamplingFps = 1.0;
inline constexpr int kWemmVideoDefaultMaxFrames = 64;

// Video front-end rules selected from the checkpoint family. Omni 0.9B uses
// its config.json embedding_inference (PyAV sequence scan at 1 fps, max 64,
// factor-64 Pillow-13 path resize and the sequential-finalize template).
// Non-audio WeMM-Embedding VL checkpoints (2B/4B/9B) use the official model
// card pipeline: qwen-vl-utils 0.0.14 fetch_video defaults (fps=2, min_frames=4,
// max_frames=768, factor-32 torchvision antialias bicubic with the total pixel
// budget) followed by the checkpoint's Qwen3VLVideoProcessor stage and the
// stock Qwen3VL timestamp prompt template.
enum class WemmVideoSampler {
  kPyAvSequence,
  kQwenVlSmartNframes,
};

enum class WemmVideoResizeKernel {
  kPillow13FixedPoint,
  kTorchvisionAntialias,
};

struct WemmVideoRules {
  WemmVideoSampler sampler = WemmVideoSampler::kPyAvSequence;
  WemmVideoResizeKernel resize_kernel = WemmVideoResizeKernel::kPillow13FixedPoint;
  bool qwen3vl_prompt = false;
  // Decode 8-bit H.264 4:4:4 limited-range BT.601 video through AVFoundation
  // 444v YUV planes and convert with the independent FFmpeg/swscale-exact
  // fixed-point matrix, so VL vision inputs track the official PyAV RGB
  // reference instead of VideoToolbox's slightly biased BGRA conversion.
  bool exact_h264_444_yuv = false;
  double sample_fps = 1.0;
  int min_frames = 0;
  int max_frames = kWemmVideoDefaultMaxFrames;
  int resize_factor = 64;
  int min_pixels = 4096;
  double max_pixels = 256.0 * 32.0 * 32.0;
  // qwen_vl_utils fetch_video total pixel budget: when positive, the per-frame
  // max_pixels becomes max(min(max_pixels, total_pixels / nframes * 2),
  // max_pixels_floor). The final int() conversion mirrors Python int().
  double total_pixels = 0.0;
  int max_pixels_floor = 0;
  // Optional Qwen3VLVideoProcessor second resize stage on the already resized
  // frames (checkpoint processor_config.json video_processor.size).
  int processor_resize_factor = 0;
  int processor_min_pixels = 0;
  long long processor_max_pixels = 0;

  static WemmVideoRules omni09b() { return WemmVideoRules{}; }
  static WemmVideoRules wemm_vl_qwen3vl();
};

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

// Official qwen_vl_utils 0.0.14 smart_nframes + torch.linspace sampling used
// by the non-audio WeMM-Embedding VL model card (fps=2, min_frames=4,
// max_frames=768, floor to even frames, at least 2 sampled frames).
bool wemm_video_sample_indices_qwen_vl(int total_frames, double source_fps,
                                       const WemmVideoRules &rules,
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
bool prepare_wemm_video_inputs(const std::vector<DecodedImage> &frames,
                               const WemmVideoRules &rules,
                               WemmVideoPreprocessInfo *out, std::string *error);

// Native WeMM video prompt template. The HTTP layer canonicalizes a flat
// sample to a prompt containing exactly one <|video|> placeholder.
bool wemm_split_canonical_video_prompt(const std::string &canonical_text, std::string *before,
                                       std::string *after, std::string *error);
std::string wemm_render_video_prompt(const std::string &before, const std::string &after,
                                     int grid_t, int grid_h, int grid_w,
                                     const std::vector<double> &token_timestamps);

// Stock Qwen3VLProcessor video template used by the non-audio VL model card:
// <im_start|>user\n + before + outer <vision_start|> + one timestamped
// <vision_start|><video_pad|>*merged<vision_end|> block per temporal pair +
// outer <vision_end|> + after + <im_end|>\n. Timestamps are the source frame
// index / source fps temporal-pair averages formatted with one decimal.
std::string wemm_render_video_prompt_qwen3vl(const std::string &before, const std::string &after,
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
bool decode_wemm_video_source(const std::string &source, const WemmVideoRules &rules,
                              WemmDecodedVideo *out, std::string *error);

// T43a: official joint video_audio policy for one muxed video+audio source
// (media_loader.VideoAudioPolicy + decode_worker.decode_media_pyav). The common
// window starts at max(video_start,audio_start), ends at the audio end capped
// to max_seconds, and samples the video on start+i/fps with fps=min(1,max_frames/
// duration) and at most max_frames samples. The second step fills the official
// 8192-token audio/video budget from the actual decoded 16 kHz mono samples.
inline constexpr double kWemmJointVideoAudioMaxSeconds = 360.0;
inline constexpr int kWemmJointVideoAudioTokenBudget = 8192;
inline constexpr int kWemmJointVideoAudioMaxFramePixels = 512 * 32 * 32;
inline constexpr int kWemmJointVideoAudioMinFramePixels = 4 * 32 * 32;

struct WemmJointVideoAudioPlan {
  double start_seconds = 0.0;
  double end_seconds = 0.0;
  double video_end_seconds = 0.0;
  double duration_seconds = 0.0;
  double fps = 0.0;
  int max_frames = 0;
  double max_seconds = 0.0;
  double original_audio_seconds = 0.0;
  double audio_prefix_trimmed_seconds = 0.0;
  double original_common_seconds = 0.0;
  bool truncated = false;
  int frames = 0;  // sampled frame count before temporal-pair padding
  // Audio geometry from the loaded checkpoint's audio tower. Defaults keep
  // the 0.9B/3B contract (0.2 s per token, 150 tokens per 30 s chunk); 5B
  // overrides them with second_per_window=0.1 and 300 tokens per chunk.
  double second_per_window = kWemmAudioSecondsPerToken;
  int tokens_per_chunk = kWemmAudioTokensPerChunk;
  // Filled by wemm_finalize_joint_audio_video_budget after audio decode.
  int groups = 0;
  int audio_chunks = 0;
  int audio_tokens = 0;
  int visual_tokens = 0;
  int max_pixels = 0;
  long long total_pixels = 0;
};

bool wemm_plan_joint_video_audio(double video_start, double video_end, double audio_start,
                                 double audio_end, int max_frames, double max_seconds,
                                 WemmJointVideoAudioPlan *out, std::string *error);
bool wemm_plan_joint_video_audio(double video_start, double video_end, double audio_start,
                                 double audio_end, int max_frames, double max_seconds,
                                 double second_per_window, int tokens_per_chunk,
                                 WemmJointVideoAudioPlan *out, std::string *error);
bool wemm_finalize_joint_audio_video_budget(WemmJointVideoAudioPlan *plan, int audio_samples,
                                            std::string *error);

// Official split_into_groups_3vl([chunks*150],[grid_t],[2/fps/0.2]) allocation
// of audio_pad tokens across the timestamped video blocks for the path/data-URI
// video_audio decoder (ReadVideoAudio leaves group_audio_by_pts false).
bool wemm_joint_audio_group_tokens(int audio_tokens, int grid_t, double fps,
                                   std::vector<int> *group_tokens, std::string *error);
bool wemm_joint_audio_group_tokens(int audio_tokens, int grid_t, double fps,
                                   double second_per_window,
                                   std::vector<int> *group_tokens, std::string *error);

// T43a native joint template. HTTP/T38 canonical text contains one adjacent
// <|video|> <|audio|> pair (auto-appended or explicit in the same order); WeMM
// maps that pair to the official video_audio marker. The rendered prompt is
// the official raw video template finalized per temporal block: timestamp +
// <|vision_start|> + video_pad*block_repeat + audio_pad*group[t] +
// <|vision_end|>, reproducing _finalize_video_entry's sequential replacement.
bool wemm_split_canonical_video_audio_prompt(const std::string &canonical_text,
                                             std::string *before, std::string *after,
                                             std::string *error);
std::string wemm_render_video_audio_prompt(const std::string &before, const std::string &after,
                                           int grid_t, int grid_h, int grid_w,
                                           const std::vector<double> &token_timestamps,
                                           const std::vector<int> &audio_group_tokens);

// Official get_rope_index_qwen3_5 for the joint prompt: video_pad blocks keep
// their 1 x (grid_h/2) x (grid_w/2) MRoPE grid while audio_pad tokens are
// ordinary sequential text tokens. Validates each block's audio_pad run.
bool wemm_build_video_audio_position_ids(const std::vector<int> &input_ids, int grid_t,
                                         int grid_h, int grid_w,
                                         const std::vector<int> &audio_group_tokens,
                                         std::vector<int> *pos_t, std::vector<int> *pos_h,
                                         std::vector<int> *pos_w, std::string *error);

// Official joint _DecodedVideo preprocessing for a muxed video_audio clip:
// decoder factor-32 smart_resize (max_pixels from the AV budget), video factor-64
// resize, odd-frame temporal padding by repeating the last frame, then the
// official cap-derived factor-32 size and Qwen3VL patch/merge layout.
bool prepare_wemm_joint_video_inputs(const std::vector<DecodedImage> &frames, int max_pixels,
                                     long long total_pixels, WemmVideoPreprocessInfo *out,
                                     std::string *error);

// Native offline AVFoundation+AudioToolbox decode of one muxed local path or
// data:video/...;base64 URI for use_audio_in_video=true. Exactly one video and
// one audio track are required. Returns RGB8 frames chosen on the official
// joint sampling grid (with actual source PTS) and 16 kHz mono float32 samples
// over the common audio window. No network, Python or helper process is used.
struct WemmDecodedVideoAudio {
  WemmJointVideoAudioPlan plan;
  int original_width = 0;
  int original_height = 0;
  int source_total_frames = 0;
  double source_fps = 0.0;
  double source_duration_seconds = 0.0;
  std::vector<int> frame_indices;       // chosen source frame ordinals
  std::vector<double> frame_pts;        // absolute chosen source PTS seconds
  std::vector<double> frame_timestamps; // kept sampled PTS minus common start
  std::vector<DecodedImage> frames;     // RGB8 source frames, kept sampled order
  std::vector<float> audio_samples;     // 16 kHz mono float32 common window
};
bool decode_wemm_video_audio_source(const std::string &source, int max_frames, double max_seconds,
                                    WemmDecodedVideoAudio *out, std::string *error);
bool decode_wemm_video_audio_source(const std::string &source, int max_frames, double max_seconds,
                                    double second_per_window, int tokens_per_chunk,
                                    WemmDecodedVideoAudio *out, std::string *error);

}  // namespace ghostane
