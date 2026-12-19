#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "image_decode.h"

namespace ghostane {

// WeMM-Embedding-Omni-0.9B (Qwen3.5 vision tower) image front end constants.
// Values are validated against the read-only checkpoint config.json by
// WemmVisionTower::load; nothing here is tuned to a local path.
inline constexpr int kWemmImagePatchSize = 16;
inline constexpr int kWemmImageTemporalPatchSize = 2;
inline constexpr int kWemmImageSpatialMergeSize = 2;
inline constexpr int kWemmImageChannels = 3;
inline constexpr int kWemmImageSideFactor = 32;       // patch_size * merge_size
inline constexpr int kWemmImageMinPixels = 64 * 32 * 32;
inline constexpr int kWemmImageMaxPixels = 8192 * 32 * 32;
inline constexpr int kWemmImageMaxAspectRatio = 200;
inline constexpr int kWemmVisionHidden = 768;
inline constexpr int kWemmVisionDepth = 12;
inline constexpr int kWemmVisionHeads = 12;
inline constexpr int kWemmVisionHeadDim = 64;
inline constexpr int kWemmVisionIntermediate = 3072;
inline constexpr int kWemmVisionOutHidden = 1024;
inline constexpr int kWemmVisionPosGridSide = 48;     // sqrt(2304)
inline constexpr int kWemmVisionPosRows = 2304;
inline constexpr int kWemmVisionPatchChannels = kWemmImageChannels * kWemmImageTemporalPatchSize *
                                                 kWemmImagePatchSize * kWemmImagePatchSize;  // 1536
// Native WeMM special token ids (validated against config.json/tokenizer.json).
inline constexpr int kWemmImageTokenId = 248056;
inline constexpr int kWemmVisionStartTokenId = 248053;
inline constexpr int kWemmVisionEndTokenId = 248054;
inline constexpr int kWemmEmbeddingTokenId = 248077;

// Config-driven Qwen3.5 vision tower geometry (defaults match Omni-0.9B).
// Parsed from model config.json by parse_wemm_vision_config_json so 0.9B, 2B,
// 3B, 4B, 5B, and 9B checkpoints share the same tower implementation.
struct WemmVisionGeometry {
  int depth = kWemmVisionDepth;
  int hidden_size = kWemmVisionHidden;
  int num_heads = kWemmVisionHeads;
  int intermediate_size = kWemmVisionIntermediate;
  int out_hidden_size = kWemmVisionOutHidden;
  int in_channels = kWemmImageChannels;
  int patch_size = kWemmImagePatchSize;
  int temporal_patch_size = kWemmImageTemporalPatchSize;
  int spatial_merge_size = kWemmImageSpatialMergeSize;
  int num_position_embeddings = kWemmVisionPosRows;

  int head_dim() const { return num_heads > 0 ? hidden_size / num_heads : 0; }
  int pos_grid_side() const;
  int merge_unit() const { return spatial_merge_size * spatial_merge_size; }
  int merged_dim() const { return merge_unit() * hidden_size; }
  int patch_channels() const { return in_channels * temporal_patch_size * patch_size * patch_size; }
  std::size_t weight_tensor_count() const {
    return static_cast<std::size_t>(3 + depth * 12 + 6);
  }
  std::size_t weight_bytes_fp32() const;
};

// Parses and validates vision_config + special token ids from model_dir/config.json.
bool parse_wemm_vision_config_json(const std::string &model_dir, WemmVisionGeometry *out,
                                   std::string *error);

// Output of official Qwen2VLFast-style image preprocessing.
struct WemmImagePreprocessInfo {
  int original_width = 0;
  int original_height = 0;
  int resized_width = 0;
  int resized_height = 0;
  int grid_t = 1;
  int grid_h = 0;
  int grid_w = 0;
  int patches = 0;
  int merged_tokens = 0;
  // Normalized patches in the official flattened layout: [patches, 1536],
  // each row [channel][temporal copy][16 rows][16 cols], value in [-1, 1].
  std::vector<float> pixel_values;
};

// Official smart_resize for WeMM image preprocessing: aspect-preserving resize
// to multiples of 32 px within [65536, 8388608] pixels. Returns false with a
// user-facing diagnostic for invalid dimensions / aspect ratio > 200.
bool wemm_vision_smart_resize(int width, int height, int *target_width, int *target_height,
                              std::string *error);

// Decodes nothing: converts an already-decoded RGB8 image (ImageIO output) with
// torchvision/Pillow-compatible bicubic antialias resampling (two uint8 passes),
// /255 -> (v-127.5)/127.5 normalization, 16x16 patchify, temporal duplication
// and 2x2 merged-block token ordering identical to Qwen2VLImageProcessorFast.
bool prepare_wemm_vision_inputs(const DecodedImage &image, WemmImagePreprocessInfo *out,
                                std::string *error);

struct WemmVideoPreprocessInfo;

struct WemmVisionStats {
  int blocks = 0;
  int patches = 0;
  int merged_tokens = 0;
  int temporal_slices = 0;
  double preprocess_ms = 0.0;
  double patch_embed_ms = 0.0;
  double position_embed_ms = 0.0;
  double blocks_ms = 0.0;
  double merger_ms = 0.0;
  double forward_ms = 0.0;
  double total_ms = 0.0;
};

struct WemmVisionLoadInfo {
  bool available = false;
  std::string state = "unavailable";
  std::string detail;
  std::string profile = "cpu-fp32";
  std::string compute_units = "cpu";
  std::string weight_source = "read-only-bf16-safetensors-widened-to-cpu-fp32";
  // T44a: explicit vision source metadata (safetensors checkpoint vs separate
  // read-only llama.cpp clip mmproj GGUF). Honest per-source values let /props
  // and logs distinguish the resource that actually supplied the tower.
  std::string source_format = "safetensors";
  std::string source_path;
  std::string source_file = "model.safetensors";
  std::string source_sha256;
  std::string source_dtype = "bf16-safetensors";
  std::string architecture;
  std::string projector_type;
  int blocks = 0;
  int hidden = kWemmVisionHidden;
  int out_hidden = kWemmVisionOutHidden;
  std::size_t weight_tensors = 0;
  std::size_t source_tensors = 0;
  std::size_t weight_bytes_fp32 = 0;
  std::size_t peak_rss_bytes = 0;
  double load_ms = 0.0;
  std::vector<std::pair<std::string, std::size_t>> tensor_type_counts;
};

// Native WeMM image prompt template. The unified HTTP layer canonicalizes a
// flat sample into a prompt containing one <|image|> placeholder. WeMM maps it
// to the official conversation content: text parts around <image> are Python
// stripped and the marker expands to
// <|vision_start|><|image_pad|>*N<|vision_end|>. The rendered native template
// is "\n<|im_start|>user\n" + content + "<|im_end|>\n" plus the trailing
// <embedding> (id 248077).
bool wemm_split_canonical_image_prompt(const std::string &canonical_text, std::string *before,
                                       std::string *after, std::string *error);
std::string wemm_render_image_prompt(const std::string &before, const std::string &after,
                                     int merged_image_tokens);

// Official get_rope_index positions for one contiguous image block inside the
// native template. Grid is [1, grid_h, grid_w]; image tokens occupy
// (grid_h/merge)*(grid_w/merge) positions. Outputs per-token 3-D positions
// (T,H,W) of length input_ids.size(), matching the processor's [3,1,L].
bool wemm_build_image_position_ids(const std::vector<int> &input_ids, int grid_t, int grid_h,
                                   int grid_w, std::vector<int> *pos_t, std::vector<int> *pos_h,
                                   std::vector<int> *pos_w, std::string *error);

// Reads only the safetensors header and reports whether all required vision
// tensors are present. Does not load weights; missing/corrupt files -> false.
bool wemm_vision_weights_present(const std::string &model_dir, std::string *detail = nullptr);

// Honest CPU FP32 vision tower + spatial merger/projector. All 12 ViT blocks,
// 3-D patch embedding, 2-D interpolated position embedding, rotary attention,
// LayerNorm/GELU and the 3072->3072->1024 projector execute on CPU in FP32
// using Accelerate cblas_sgemm plus scalar FP32 math. No private ANE or GPU
// execution is claimed for this tower.
class WemmVisionTower {
 public:
  static std::shared_ptr<const WemmVisionTower> load(const std::string &model_dir,
                                                     std::string *error);
  // T54d: validate config + tensor availability without decoding any BF16
  // weights. Returns load metadata with available=true, state="unloaded" and
  // the known CPU FP32 inventory so lazy tower status can be reported before
  // the first image/video request.
  static bool probe(const std::string &model_dir, WemmVisionLoadInfo *info, std::string *error);
  // T44a: loads the same Qwen3.5 vision tower + spatial merger from a separate
  // read-only WeMM-0.9B GGUF vision mmproj file (llama.cpp clip/qwen3vl_merger,
  // 154 raw tensors -> 153 canonical tensors). Per-tensor high-precision decode
  // or Q8_0/K-quant dequantization into CPU FP32; read-only O_RDONLY mmap.
  static std::shared_ptr<const WemmVisionTower> load_from_gguf(const std::string &mmproj_path,
                                                               std::string *error);
  ~WemmVisionTower();

  const WemmVisionLoadInfo &load_info() const;
  const WemmVisionGeometry &geometry() const;

  // Runs patch embed -> 12 blocks -> merger/projector on prepared inputs.
  // image_embeds is [merged_tokens, 1024] FP32.
  bool project(const WemmImagePreprocessInfo &prepared, std::vector<float> *image_embeds,
               WemmVisionStats *stats, std::string *error) const;

  // T42: same tower/merger for a video patch grid [grid_t, grid_h, grid_w].
  // Each temporal slice attends only inside its own grid_h x grid_w patches
  // (official cu_seqlens per temporal pair); position/rotary tables repeat
  // spatially for every slice. video_embeds is [grid_t*grid_h*grid_w/4, 1024].
  bool project(const WemmVideoPreprocessInfo &prepared, std::vector<float> *video_embeds,
               WemmVisionStats *stats, std::string *error) const;

  // Decode-free convenience: preprocess an already-decoded RGB8 image and
  // project it. Preprocess errors are reported through preprocess_error.
  bool encode_image(const DecodedImage &image, std::vector<float> *image_embeds,
                    WemmImagePreprocessInfo *preprocess_info, WemmVisionStats *stats,
                    std::string *preprocess_error, std::string *error) const;

 private:
  WemmVisionTower();
  struct Impl;
  bool project_grid(int grid_t, int grid_h, int grid_w, int patches, int merged_tokens,
                    const std::vector<float> &pixel_values, std::vector<float> *out,
                    WemmVisionStats *stats, std::string *error) const;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ghostane
