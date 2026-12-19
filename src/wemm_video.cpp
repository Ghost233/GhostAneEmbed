#include "wemm_video.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "wemm_audio.h"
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

int floor_even(double value) {
  if (!(value > 0.0)) return 0;
  return static_cast<int>(std::floor(value / 2.0)) * 2;
}

int ceil_even(int value) {
  if (value <= 0) return 0;
  return ((value + 1) / 2) * 2;
}

}  // namespace

WemmVideoRules WemmVideoRules::wemm_vl_qwen3vl() {
  // Official model card pipeline for WeMM-Embedding-2B (qwen-vl-utils 0.0.14
  // + Qwen3VLProcessor). Constants mirror qwen_vl_utils.vision_process:
  // FPS=2.0, FPS_MIN_FRAMES=4, FPS_MAX_FRAMES=768, FRAME_FACTOR=2,
  // VIDEO_MIN_TOKEN_NUM=128, VIDEO_MAX_TOKEN_NUM=768, MODEL_SEQ_LEN=128000,
  // image_patch_size=16 -> image_factor=32.
  WemmVideoRules rules;
  rules.sampler = WemmVideoSampler::kQwenVlSmartNframes;
  rules.resize_kernel = WemmVideoResizeKernel::kTorchvisionAntialias;
  rules.qwen3vl_prompt = true;
  rules.exact_h264_444_yuv = true;
  rules.sample_fps = 2.0;
  rules.min_frames = 4;
  rules.max_frames = 768;
  rules.resize_factor = 32;
  rules.min_pixels = 128 * 32 * 32;
  rules.max_pixels = 768.0 * 32.0 * 32.0;
  rules.total_pixels = 128000.0 * 32.0 * 32.0 * 0.9;
  rules.max_pixels_floor = static_cast<int>(rules.min_pixels * 1.05);
  // The checkpoint processor_config.json video_processor stage runs after
  // qwen_vl_utils fetch_video. For WeMM-Embedding-2B: shortest_edge=4096,
  // longest_edge=234881024, patch_size=16, merge_size=2 -> factor 32.
  rules.processor_resize_factor = 32;
  rules.processor_min_pixels = 4096;
  rules.processor_max_pixels = 234881024LL;
  return rules;
}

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

bool wemm_video_sample_indices_qwen_vl(int total_frames, double source_fps,
                                       const WemmVideoRules &rules,
                                       std::vector<int> *indices, std::string *error) {
  if (indices == nullptr) return fail(error, "video sample indices output is null");
  indices->clear();
  if (total_frames <= 0) return fail(error, "video total frame count must be positive");
  if (!std::isfinite(source_fps) || source_fps <= 0.0) {
    return fail(error, "video source fps must be positive and finite");
  }
  if (!std::isfinite(rules.sample_fps) || rules.sample_fps <= 0.0) {
    return fail(error, "video target sample fps must be positive and finite");
  }
  if (rules.max_frames <= 0) return fail(error, "video max_frames must be positive");
  if (rules.min_frames < 0) return fail(error, "video min_frames must not be negative");
  // qwen_vl_utils smart_nframes(total_frames, video_fps, fps=2, min_frames=4, max_frames=768):
  //   max_frames = floor_by_factor(ele.max_frames or min(FPS_MAX_FRAMES,total), 2)
  //   min_frames = ceil_by_factor(ele.min_frames or 4, 2)
  //   nframes = total_frames / video_fps * fps
  //   nframes = min(min(max(nframes, min_frames), max_frames), total_frames)
  //   nframes = floor_by_factor(nframes, 2)
  int capped_max = rules.max_frames < total_frames ? rules.max_frames : total_frames;
  const int max_frames = capped_max >= 2 ? (capped_max / 2) * 2 : 0;
  const int min_frames = ceil_even(rules.min_frames);
  const double requested = static_cast<double>(total_frames) / source_fps * rules.sample_fps;
  double bounded = requested;
  if (bounded < static_cast<double>(min_frames)) bounded = static_cast<double>(min_frames);
  if (bounded > static_cast<double>(max_frames)) bounded = static_cast<double>(max_frames);
  if (bounded > static_cast<double>(total_frames)) bounded = static_cast<double>(total_frames);
  const int nframes = floor_even(bounded);
  if (!(nframes >= 2 && nframes <= total_frames)) {
    return fail(error, "smart_nframes: sampled frame count must be in interval [2, " +
                           std::to_string(total_frames) + "], but got " + std::to_string(nframes));
  }
  indices->reserve(static_cast<std::size_t>(nframes));
  const double denom = static_cast<double>(nframes - 1);
  for (int i = 0; i < nframes; ++i) {
    const double raw = python_round(static_cast<double>(i) / denom * static_cast<double>(total_frames - 1));
    int index = static_cast<int>(raw);
    if (index < 0) index = 0;
    if (index >= total_frames) index = total_frames - 1;
    indices->push_back(index);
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

std::string wemm_render_video_prompt_qwen3vl(const std::string &before, const std::string &after,
                                             int grid_t, int grid_h, int grid_w,
                                             const std::vector<double> &token_timestamps) {
  const int merged_h = std::max(1, grid_h / kWemmImageSpatialMergeSize);
  const int merged_w = std::max(1, grid_w / kWemmImageSpatialMergeSize);
  const int block_repeat = merged_h * merged_w;
  static const std::string kStart = "<\x7cvision_start\x7c>";
  static const std::string kEnd = "<\x7cvision_end\x7c>";
  static const std::string kPad = "<\x7cvideo_pad\x7c>";
  std::string rendered;
  rendered.reserve(96 + before.size() + after.size() +
                   static_cast<std::size_t>(std::max(0, grid_t)) *
                       (32 + static_cast<std::size_t>(std::max(0, block_repeat)) * kPad.size()));
  rendered += "<\x7cim_start\x7c>user\n";
  rendered += trim_python_whitespace(before);
  rendered += kStart;
  for (int t = 0; t < grid_t; ++t) {
    double seconds = 0.0;
    if (!token_timestamps.empty()) {
      seconds = t < static_cast<int>(token_timestamps.size())
                    ? token_timestamps[static_cast<std::size_t>(t)]
                    : token_timestamps.back();
    }
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "<%.1f seconds>", seconds);
    rendered += buffer;
    rendered += kStart;
    for (int i = 0; i < block_repeat; ++i) rendered += kPad;
    rendered += kEnd;
  }
  rendered += kEnd;
  rendered += trim_python_whitespace(after);
  rendered += "<\x7cim_end\x7c>\n";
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

bool wemm_plan_joint_video_audio(double video_start, double video_end, double audio_start,
                                 double audio_end, int max_frames, double max_seconds,
                                 WemmJointVideoAudioPlan *out, std::string *error) {
  return wemm_plan_joint_video_audio(video_start, video_end, audio_start, audio_end, max_frames,
                                     max_seconds, kWemmAudioSecondsPerToken,
                                     kWemmAudioTokensPerChunk, out, error);
}

bool wemm_plan_joint_video_audio(double video_start, double video_end, double audio_start,
                                 double audio_end, int max_frames, double max_seconds,
                                 double second_per_window, int tokens_per_chunk,
                                 WemmJointVideoAudioPlan *out, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    return false;
  };
  if (out == nullptr) return fail("null joint video-audio plan output");
  *out = WemmJointVideoAudioPlan{};
  if (!std::isfinite(video_start) || !std::isfinite(video_end) || !std::isfinite(audio_start) ||
      !std::isfinite(audio_end) || !std::isfinite(max_seconds)) {
    return fail("joint video-audio track bounds and max_seconds must be finite");
  }
  if (max_frames < 2 || max_frames % 2 != 0) {
    return fail("joint video-audio max_frames must be an even integer >= 2");
  }
  if (max_seconds <= 0.0) return fail("joint video-audio max_seconds must be positive");
  if (!std::isfinite(second_per_window) || second_per_window <= 0.0) {
    return fail("joint video-audio second_per_window must be positive and finite");
  }
  if (tokens_per_chunk <= 0) return fail("joint video-audio tokens_per_chunk must be positive");
  if (audio_end <= audio_start) return fail("Invalid audiovisual time bounds");
  const double start = std::max(video_start, audio_start);
  const double original_common = std::min(video_end, audio_end) - start;
  if (original_common <= 0.0) return fail("No positive common audiovisual window");
  const double end = std::min(audio_end, start + max_seconds);
  const double video_end_common = std::min(video_end, end);
  const double duration = video_end_common - start;
  if (!(duration > 0.0) || !std::isfinite(duration)) {
    return fail("No positive video window inside the common audiovisual window");
  }
  const double fps = std::min(1.0, static_cast<double>(max_frames) / duration);
  const double wanted = std::ceil(duration * fps - 1e-7);
  int frames = static_cast<int>(wanted);
  frames = std::min(max_frames, std::max(1, frames));
  WemmJointVideoAudioPlan plan;
  plan.start_seconds = start;
  plan.end_seconds = end;
  plan.video_end_seconds = video_end_common;
  plan.duration_seconds = duration;
  plan.fps = fps;
  plan.max_frames = max_frames;
  plan.max_seconds = max_seconds;
  plan.second_per_window = second_per_window;
  plan.tokens_per_chunk = tokens_per_chunk;
  plan.original_audio_seconds = audio_end - audio_start;
  plan.audio_prefix_trimmed_seconds = start - audio_start;
  plan.original_common_seconds = original_common;
  plan.truncated = end < audio_end;
  plan.frames = frames;
  *out = plan;
  return true;
}

bool wemm_finalize_joint_audio_video_budget(WemmJointVideoAudioPlan *plan, int audio_samples,
                                            std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    return false;
  };
  if (plan == nullptr) return fail("null joint video-audio plan");
  if (plan->frames < 1 || plan->max_frames <= 0 || !std::isfinite(plan->max_seconds)) {
    return fail("joint video-audio plan must be computed before filling its budget");
  }
  if (!std::isfinite(plan->second_per_window) || plan->second_per_window <= 0.0) {
    return fail("joint video-audio plan second_per_window must be positive and finite");
  }
  if (plan->tokens_per_chunk <= 0) return fail("joint video-audio plan tokens_per_chunk must be positive");
  if (audio_samples <= 0) return fail("AV media budget cannot hold this audio and video window (no audio samples)");
  if (static_cast<double>(audio_samples) >
      plan->max_seconds * static_cast<double>(kWemmAudioSampleRate) + 1.0) {
    return fail("audio duration exceeds the official max_audio_seconds limit");
  }
  const int chunk_samples = kWemmAudioChunkSamples;
  const int chunks = (audio_samples + chunk_samples - 1) / chunk_samples;
  const int audio_tokens = chunks * plan->tokens_per_chunk;
  const int visual_tokens = kWemmJointVideoAudioTokenBudget - audio_tokens;
  const int groups = (plan->frames + 1) / 2;
  if (visual_tokens <= 0 || groups <= 0) {
    return fail("AV media budget cannot hold this audio and video window");
  }
  const long long visual_budget = static_cast<long long>(visual_tokens) * 1024LL;
  const long long pixel_budget = std::min<long long>(kWemmJointVideoAudioMaxFramePixels,
                                                     visual_budget / groups);
  if (pixel_budget < kWemmJointVideoAudioMinFramePixels) {
    return fail("AV media budget cannot hold this audio and video window");
  }
  plan->groups = groups;
  plan->audio_chunks = chunks;
  plan->audio_tokens = audio_tokens;
  plan->visual_tokens = visual_tokens;
  plan->max_pixels = static_cast<int>(pixel_budget);
  plan->total_pixels = visual_budget;
  return true;
}

bool wemm_joint_audio_group_tokens(int audio_tokens, int grid_t, double fps,
                                   std::vector<int> *group_tokens, std::string *error) {
  return wemm_joint_audio_group_tokens(audio_tokens, grid_t, fps, kWemmAudioSecondsPerToken,
                                       group_tokens, error);
}

bool wemm_joint_audio_group_tokens(int audio_tokens, int grid_t, double fps,
                                   double second_per_window,
                                   std::vector<int> *group_tokens, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    return false;
  };
  if (group_tokens == nullptr) return fail("null audio group token output");
  group_tokens->clear();
  if (audio_tokens <= 0) return fail("joint audio token count must be positive");
  if (grid_t <= 0) return fail("joint video grid_t must be positive");
  if (!(fps > 0.0) || !std::isfinite(fps)) return fail("joint video fps must be positive and finite");
  if (!(second_per_window > 0.0) || !std::isfinite(second_per_window)) {
    return fail("joint video second_per_window must be positive and finite");
  }
  // Official second_per_grid_t = temporal_patch_size (2) / fps, divided by
  // second_per_window (0.2 for 0.9B/3B, 0.1 for 5B).
  // torch.arange(... dtype=float32) * float(second) is evaluated in float32
  // before floor.
  const float second = static_cast<float>((2.0 / fps) / second_per_window);
  std::vector<long long> boundaries;
  boundaries.reserve(static_cast<std::size_t>(grid_t + 1));
  boundaries.push_back(0);
  for (int k = 1; k < grid_t; ++k) {
    const float position = static_cast<float>(static_cast<float>(k) * second);
    long long boundary = static_cast<long long>(std::floor(position));
    if (boundary < 0) boundary = 0;
    if (boundary > audio_tokens) boundary = audio_tokens;
    boundaries.push_back(boundary);
  }
  boundaries.push_back(audio_tokens);
  group_tokens->reserve(static_cast<std::size_t>(grid_t));
  for (int k = 0; k < grid_t; ++k) {
    const long long count = boundaries[static_cast<std::size_t>(k + 1)] -
                            boundaries[static_cast<std::size_t>(k)];
    if (count < 0) return fail("joint audio group split produced a negative group");
    group_tokens->push_back(static_cast<int>(count));
  }
  return true;
}

bool wemm_split_canonical_video_audio_prompt(const std::string &canonical_text,
                                             std::string *before, std::string *after,
                                             std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    return false;
  };
  static const std::string kVideo = "<|video|>";
  static const std::string kAudio = "<|audio|>";
  const std::size_t video = canonical_text.find(kVideo);
  if (video == std::string::npos) {
    return fail("joint video-audio prompt must contain exactly one <|video|> placeholder (found 0)");
  }
  if (canonical_text.find(kVideo, video + kVideo.size()) != std::string::npos) {
    return fail("joint video-audio prompt contains multiple <|video|> placeholders");
  }
  const std::size_t audio = canonical_text.find(kAudio);
  if (audio == std::string::npos) {
    return fail("joint video-audio prompt must contain exactly one <|audio|> audio-track placeholder (found 0)");
  }
  if (canonical_text.find(kAudio, audio + kAudio.size()) != std::string::npos) {
    return fail("joint video-audio prompt contains multiple <|audio|> placeholders");
  }
  if (audio < video + kVideo.size()) {
    return fail("joint video-audio prompt requires one adjacent <|video|> <|audio|> pair in that order (found reversed or separated markers)");
  }
  for (std::size_t i = video + kVideo.size(); i < audio; ++i) {
    const char c = canonical_text[i];
    if (c != ' ' && c != '\t' && c != '\n' && c != '\r') {
      return fail("joint video-audio prompt requires one adjacent <|video|> <|audio|> pair in that order (markers are separated by text)");
    }
  }
  if (before != nullptr) *before = canonical_text.substr(0, video);
  if (after != nullptr) *after = canonical_text.substr(audio + kAudio.size());
  return true;
}

std::string wemm_render_video_audio_prompt(const std::string &before, const std::string &after,
                                           int grid_t, int grid_h, int grid_w,
                                           const std::vector<double> &token_timestamps,
                                           const std::vector<int> &audio_group_tokens) {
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
    const int audio_tokens = t < static_cast<int>(audio_group_tokens.size())
                                 ? std::max(0, audio_group_tokens[static_cast<std::size_t>(t)])
                                 : 0;
    const std::string base = timestamp_token(2.0 * static_cast<double>(t) + 0.5);
    std::string replacement = timestamp_token(seconds) + "<|vision_start|>";
    for (int i = 0; i < block_repeat; ++i) replacement += "<|video_pad|>";
    for (int i = 0; i < audio_tokens; ++i) replacement += "<|audio_pad|>";
    replacement += "<|vision_end|>";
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

bool wemm_build_video_audio_position_ids(const std::vector<int> &input_ids, int grid_t,
                                         int grid_h, int grid_w,
                                         const std::vector<int> &audio_group_tokens,
                                         std::vector<int> *pos_t, std::vector<int> *pos_h,
                                         std::vector<int> *pos_w, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    return false;
  };
  if (static_cast<int>(audio_group_tokens.size()) != grid_t) {
    return fail("joint audio_pad group count must equal grid_t");
  }
  if (grid_t <= 0 || grid_h <= 0 || grid_w <= 0 || grid_h % kWemmImageSpatialMergeSize != 0 ||
      grid_w % kWemmImageSpatialMergeSize != 0) {
    return fail("joint video grid must have positive even height and width");
  }
  const int block_tokens = (grid_h / kWemmImageSpatialMergeSize) * (grid_w / kWemmImageSpatialMergeSize);
  const int L = static_cast<int>(input_ids.size());
  if (L <= 0) return fail("native joint video-audio template is empty");
  long long expected_audio = 0;
  for (const int count : audio_group_tokens) {
    if (count < 0) return fail("joint audio_pad group count must be non-negative");
    expected_audio += count;
  }
  int actual_audio = 0;
  for (const int id : input_ids) {
    if (id == kWemmAudioTokenId) ++actual_audio;
  }
  if (actual_audio != expected_audio) {
    return fail("native joint template audio_pad count " + std::to_string(actual_audio) +
                " does not match expected audio token count " + std::to_string(expected_audio));
  }
  std::size_t cursor = 0;
  for (int t = 0; t < grid_t; ++t) {
    std::size_t ed = input_ids.size();
    for (std::size_t i = cursor; i < input_ids.size(); ++i) {
      if (input_ids[i] == kWemmVideoTokenId) { ed = i; break; }
    }
    if (ed == input_ids.size()) return fail("native joint video template is missing <|video_pad|> tokens");
    if (ed == 0 || input_ids[ed - 1] != kWemmVisionStartTokenId) {
      return fail("native joint video template video_pad block must follow <|vision_start|>");
    }
    std::size_t at = ed + static_cast<std::size_t>(block_tokens);
    const int group = audio_group_tokens[static_cast<std::size_t>(t)];
    for (int k = 0; k < group; ++k, ++at) {
      if (at >= input_ids.size() || input_ids[at] != kWemmAudioTokenId) {
        return fail("native joint template audio_pad tokens must immediately follow each block's video_pad tokens");
      }
    }
    if (at >= input_ids.size() || input_ids[at] != kWemmVisionEndTokenId) {
      return fail("native joint video block must end with <|vision_end|> after its video_pad/audio_pad run");
    }
    cursor = at + 1;
  }
  return wemm_build_video_position_ids(input_ids, grid_t, grid_h, grid_w, pos_t, pos_h, pos_w, error);
}

}  // namespace ghostane
