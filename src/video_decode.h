#pragma once

#include <string>
#include <vector>

#include "image_decode.h"

namespace ghostane {

enum class VideoSourceKind {
  kLocalPath,
  kDataUri,
  kRemoteUrl,
  kUnsupportedUri,
};

// EmbeddingGemma 2 video_processor defaults (official processor_config.json).
inline constexpr double kGemmaVideoSamplingFps = 1.0;
inline constexpr int kGemmaVideoMaxFrames = 32;
inline constexpr int kGemmaVideoMaxSoftTokens = 140;
inline constexpr const char *kGemmaVideoVisionFunctionName = "vision_140";

struct VideoMetadata {
  int total_frames = 0;
  double fps = 0.0;
  double duration_seconds = 0.0;
  int width = 0;
  int height = 0;
};

// Decoded RGB8 video frames selected by the official EmbeddingGemma 2 video
// sampling rule. Frames are ordered by increasing source frame index.
struct DecodedVideo {
  VideoMetadata metadata;
  std::vector<int> frame_indices;
  std::vector<DecodedImage> frames;
};

// Classifies a video reference without touching the network or filesystem.
// Remote http(s) URLs are recognized (and rejected elsewhere); data URIs,
// other URI schemes and local paths are distinguished.
VideoSourceKind classify_video_source(const std::string &source);

// Validates syntax only: rejects empty values, remote http(s) URLs and
// unsupported URI schemes, and checks the data:video/...;base64, header and
// base64 payload. Local paths are checked by decode_video_source.
bool validate_video_source_reference(const std::string &source, std::string *error);

// Official EmbeddingGemma2VideoProcessor.sample_frames defaults:
// fps=1, max_frames=32, overflow_strategy=uniform. The first pass samples
// indices[i] = min(total-1, int(i * source_fps / 1)) for
// max(1, int(duration * 1)) samples; if that exceeds 32, frames are uniformly
// re-sampled with integer linspace(0, len-1, 32).
bool gemma_video_sample_indices(int total_frames, double source_fps, double duration_seconds,
                                std::vector<int> *indices, std::string *error);

// Offline AVFoundation decode of a validated local video path or
// data:video/...;base64,... URI. Never opens a network URL and never spawns a
// helper process. Selects frames using gemma_video_sample_indices and returns
// RGB8 frames. Failures are explicit diagnostics; no partial video is returned.
bool decode_video_source(const std::string &source, DecodedVideo *out, std::string *error);

}  // namespace ghostane
