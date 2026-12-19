#include "wemm_vision.h"

#include <Accelerate/Accelerate.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "json_dom.h"
#include "wemm_model.h"
#include "wemm_tensor.h"
#include "wemm_video.h"
#include "wemm_vision_gguf.h"
#include "wemm_weights.h"

namespace ghostane {
namespace {

double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

std::string read_text_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// Python round() for positive finite doubles: nearest integer, ties to even.
double python_round(double value) { return std::nearbyint(value); }

// ---- Pillow/torchvision uint8 bicubic (a=-0.5) separable resample ----------
// Exact 8-bit two-pass arithmetic from Pillow/libImaging Resample.c (the
// reference official image processor output matches Pillow's uint8 bicubic
// antialias output): double-precision coefficient precomputation, int32
// fixed-point normalization with PRECISION_BITS=22, int32 accumulators with
// half-LSB bias, and uint8 intermediate rounding between the two passes.
constexpr int kResamplePrecisionBits = 22;
constexpr std::int32_t kResampleBias = 1 << (kResamplePrecisionBits - 1);
constexpr std::int32_t kResampleOne = 1 << kResamplePrecisionBits;

double bicubic_filter(double x) {
  const double ax = std::fabs(x);
  if (ax <= 1.0) return ((1.5 * ax - 2.5) * ax) * ax + 1.0;
  if (ax < 2.0) return ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0;
  return 0.0;
}

struct Tap {
  int index;
  std::int32_t coeff;
};

std::vector<std::vector<Tap>> build_taps(int in_size, int out_size) {
  const double scale = static_cast<double>(in_size) / static_cast<double>(out_size);
  const double filterscale = scale < 1.0 ? 1.0 : scale;
  const double support = 2.0 * filterscale;
  const double inv_filterscale = 1.0 / filterscale;
  const int ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
  std::vector<double> pre(static_cast<std::size_t>(out_size) * ksize, 0.0);
  std::vector<std::vector<Tap>> taps(static_cast<std::size_t>(out_size));
  for (int xx = 0; xx < out_size; ++xx) {
    const double center = (static_cast<double>(xx) + 0.5) * scale;
    int xmin = static_cast<int>(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    int xmax = static_cast<int>(center + support + 0.5);
    if (xmax > in_size) xmax = in_size;
    xmax -= xmin;
    double *k = pre.data() + static_cast<std::size_t>(xx) * ksize;
    double ww = 0.0;
    for (int x = 0; x < xmax; ++x) {
      const double w = bicubic_filter((static_cast<double>(x + xmin) - center + 0.5) * inv_filterscale);
      k[x] = w;
      ww += w;
    }
    if (ww != 0.0) {
      for (int x = 0; x < xmax; ++x) k[x] /= ww;
    }
    for (int x = 0; x < xmax; ++x) {
      const double value = k[x] * static_cast<double>(kResampleOne);
      const std::int32_t coeff = k[x] < 0.0 ? static_cast<std::int32_t>(-0.5 + value)
                                            : static_cast<std::int32_t>(0.5 + value);
      if (coeff != 0) taps[static_cast<std::size_t>(xx)].push_back({xmin + x, coeff});
    }
  }
  return taps;
}

std::uint8_t resample_clip8(std::int32_t accumulator) {
  const std::int32_t value = accumulator >> kResamplePrecisionBits;
  if (value <= 0) return 0;
  if (value >= 255) return 255;
  return static_cast<std::uint8_t>(value);
}

std::vector<std::uint8_t> resize_bicubic_antialias(const DecodedImage &image, int target_width,
                                                    int target_height) {
  if (target_width == image.width && target_height == image.height) return image.rgb;
  const int in_w = image.width;
  const int in_h = image.height;
  const auto x_taps = build_taps(in_w, target_width);
  const auto y_taps = build_taps(in_h, target_height);
  std::vector<std::uint8_t> horizontal(static_cast<std::size_t>(in_h) * target_width * 3, 0);
  for (int y = 0; y < in_h; ++y) {
    const std::uint8_t *src_row = image.rgb.data() + static_cast<std::size_t>(y) * in_w * 3;
    for (int x = 0; x < target_width; ++x) {
      std::int32_t acc[3] = {kResampleBias, kResampleBias, kResampleBias};
      for (const Tap &tap : x_taps[static_cast<std::size_t>(x)]) {
        const std::uint8_t *pixel = src_row + static_cast<std::size_t>(tap.index) * 3;
        acc[0] += static_cast<std::int32_t>(pixel[0]) * tap.coeff;
        acc[1] += static_cast<std::int32_t>(pixel[1]) * tap.coeff;
        acc[2] += static_cast<std::int32_t>(pixel[2]) * tap.coeff;
      }
      std::uint8_t *dst = horizontal.data() + (static_cast<std::size_t>(y) * target_width + x) * 3;
      dst[0] = resample_clip8(acc[0]);
      dst[1] = resample_clip8(acc[1]);
      dst[2] = resample_clip8(acc[2]);
    }
  }
  std::vector<std::uint8_t> out(static_cast<std::size_t>(target_height) * target_width * 3, 0);
  for (int y = 0; y < target_height; ++y) {
    std::uint8_t *dst_row = out.data() + static_cast<std::size_t>(y) * target_width * 3;
    for (int x = 0; x < target_width; ++x) {
      std::int32_t acc[3] = {kResampleBias, kResampleBias, kResampleBias};
      for (const Tap &tap : y_taps[static_cast<std::size_t>(y)]) {
        const std::uint8_t *pixel =
            horizontal.data() + (static_cast<std::size_t>(tap.index) * target_width + x) * 3;
        acc[0] += static_cast<std::int32_t>(pixel[0]) * tap.coeff;
        acc[1] += static_cast<std::int32_t>(pixel[1]) * tap.coeff;
        acc[2] += static_cast<std::int32_t>(pixel[2]) * tap.coeff;
      }
      std::uint8_t *dst = dst_row + static_cast<std::size_t>(x) * 3;
      dst[0] = resample_clip8(acc[0]);
      dst[1] = resample_clip8(acc[1]);
      dst[2] = resample_clip8(acc[2]);
    }
  }
  return out;
}

// Python str.strip() over the Unicode whitespace set used by the tokenizer.
bool is_python_space(char32_t cp) {
  switch (cp) {
    case 0x09: case 0x0a: case 0x0b: case 0x0c: case 0x0d:
    case 0x1c: case 0x1d: case 0x1e: case 0x1f: case 0x20:
    case 0x85: case 0xa0: case 0x1680:
    case 0x2000: case 0x2001: case 0x2002: case 0x2003: case 0x2004:
    case 0x2005: case 0x2006: case 0x2007: case 0x2008: case 0x2009:
    case 0x200a: case 0x2028: case 0x2029: case 0x202f: case 0x205f:
    case 0x3000:
      return true;
    default:
      return false;
  }
}

std::vector<char32_t> decode_utf8_lossy(const std::string &text) {
  std::vector<char32_t> out;
  std::size_t i = 0;
  while (i < text.size()) {
    const unsigned char c = static_cast<unsigned char>(text[i]);
    if (c < 0x80) { out.push_back(c); ++i; }
    else if ((c >> 5) == 0x6 && i + 1 < text.size()) {
      out.push_back(((c & 0x1f) << 6) | (static_cast<unsigned char>(text[i + 1]) & 0x3f)); i += 2;
    } else if ((c >> 4) == 0xe && i + 2 < text.size()) {
      out.push_back(((c & 0x0f) << 12) | ((static_cast<unsigned char>(text[i + 1]) & 0x3f) << 6) |
                    (static_cast<unsigned char>(text[i + 2]) & 0x3f)); i += 3;
    } else if ((c >> 3) == 0x1e && i + 3 < text.size()) {
      out.push_back(((c & 0x07) << 18) | ((static_cast<unsigned char>(text[i + 1]) & 0x3f) << 12) |
                    ((static_cast<unsigned char>(text[i + 2]) & 0x3f) << 6) |
                    (static_cast<unsigned char>(text[i + 3]) & 0x3f)); i += 4;
    } else { out.push_back(0xfffd); ++i; }
  }
  return out;
}

void append_utf8(std::string &out, char32_t cp) {
  if (cp <= 0x7f) out.push_back(static_cast<char>(cp));
  else if (cp <= 0x7ff) { out.push_back(static_cast<char>(0xc0 | (cp >> 6))); out.push_back(static_cast<char>(0x80 | (cp & 0x3f))); }
  else if (cp <= 0xffff) { out.push_back(static_cast<char>(0xe0 | (cp >> 12))); out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f))); out.push_back(static_cast<char>(0x80 | (cp & 0x3f))); }
  else { out.push_back(static_cast<char>(0xf0 | (cp >> 18))); out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f))); out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f))); out.push_back(static_cast<char>(0x80 | (cp & 0x3f))); }
}

std::string python_strip(const std::string &text) {
  const std::vector<char32_t> points = decode_utf8_lossy(text);
  std::size_t begin = 0, end = points.size();
  while (begin < end && is_python_space(points[begin])) ++begin;
  while (end > begin && is_python_space(points[end - 1])) --end;
  std::string out;
  for (std::size_t i = begin; i < end; ++i) append_utf8(out, points[i]);
  return out;
}

// ---- FP32 CPU vision math ---------------------------------------------------
std::vector<float> layer_norm(const float *x, int rows, int cols, const float *weight,
                              const float *bias, float eps) {
  std::vector<float> out(static_cast<std::size_t>(rows) * cols);
  for (int r = 0; r < rows; ++r) {
    const float *src = x + static_cast<std::size_t>(r) * cols;
    double mean = 0.0;
    for (int c = 0; c < cols; ++c) mean += static_cast<double>(src[c]);
    mean /= cols;
    double variance = 0.0;
    for (int c = 0; c < cols; ++c) {
      const double d = static_cast<double>(src[c]) - mean;
      variance += d * d;
    }
    variance /= cols;
    const float inv = static_cast<float>(1.0 / std::sqrt(variance + static_cast<double>(eps)));
    float *dst = out.data() + static_cast<std::size_t>(r) * cols;
    const float mean_f = static_cast<float>(mean);
    for (int c = 0; c < cols; ++c) {
      dst[c] = (src[c] - mean_f) * inv * weight[c] + bias[c];
    }
  }
  return out;
}

float gelu_tanh(float x) {
  // ACT2FN["gelu_pytorch_tanh"] = nn.GELU(approximate="tanh").
  const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
  return 0.5f * x * (1.0f + std::tanh(inner));
}

float gelu_erf(float x) {
  // nn.GELU() default approximate="none" used by Qwen3_5VisionPatchMerger.
  return 0.5f * x * (1.0f + std::erff(x * 0.70710678118654752440f));
}

std::vector<float> linspace_float(float start, float stop, int steps) {
  std::vector<float> out(static_cast<std::size_t>(steps), start);
  if (steps <= 1) return out;
  const double step = (static_cast<double>(stop) - static_cast<double>(start)) /
                      static_cast<double>(steps - 1);
  for (int i = 0; i < steps; ++i) {
    out[static_cast<std::size_t>(i)] = static_cast<float>(static_cast<double>(start) + step * i);
  }
  return out;
}

std::size_t process_rss_bytes() {
  struct rusage usage {};
  if (::getrusage(RUSAGE_SELF, &usage) != 0) return 0;
  return static_cast<std::size_t>(usage.ru_maxrss);
}

}  // namespace

bool wemm_vision_smart_resize(int width, int height, int *target_width, int *target_height,
                              std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  if (width <= 0 || height <= 0) return fail("image width and height must be positive");
  const double ratio = static_cast<double>(std::max(width, height)) /
                       static_cast<double>(std::min(width, height));
  if (ratio > static_cast<double>(kWemmImageMaxAspectRatio)) {
    char buffer[128];
    std::snprintf(buffer, sizeof(buffer), "absolute aspect ratio must be smaller than 200, got %.6f", ratio);
    return fail(buffer);
  }
  const double factor = static_cast<double>(kWemmImageSideFactor);
  const double h = static_cast<double>(height), w = static_cast<double>(width);
  double h_bar = python_round(h / factor) * factor;
  double w_bar = python_round(w / factor) * factor;
  if (h_bar * w_bar > static_cast<double>(kWemmImageMaxPixels)) {
    const double beta = std::sqrt((h * w) / static_cast<double>(kWemmImageMaxPixels));
    h_bar = std::max(factor, std::floor(h / beta / factor) * factor);
    w_bar = std::max(factor, std::floor(w / beta / factor) * factor);
  } else if (h_bar * w_bar < static_cast<double>(kWemmImageMinPixels)) {
    const double beta = std::sqrt(static_cast<double>(kWemmImageMinPixels) / (h * w));
    h_bar = std::ceil(h * beta / factor) * factor;
    w_bar = std::ceil(w * beta / factor) * factor;
  }
  if (target_width) *target_width = static_cast<int>(w_bar);
  if (target_height) *target_height = static_cast<int>(h_bar);
  return true;
}

bool prepare_wemm_vision_inputs(const DecodedImage &image, WemmImagePreprocessInfo *out,
                                std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  if (out == nullptr) return fail("null preprocessing output");
  if (image.width <= 0 || image.height <= 0) return fail("decoded image has no pixels");
  if (image.rgb.size() != static_cast<std::size_t>(image.width) * image.height * 3) {
    return fail("decoded image buffer is not RGB8 rows x cols x 3");
  }
  int target_w = 0, target_h = 0;
  std::string resize_error;
  if (!wemm_vision_smart_resize(image.width, image.height, &target_w, &target_h, &resize_error)) {
    return fail(resize_error);
  }
  const std::vector<std::uint8_t> resized = resize_bicubic_antialias(image, target_w, target_h);
  const int grid_h = target_h / kWemmImagePatchSize;
  const int grid_w = target_w / kWemmImagePatchSize;
  if (grid_h <= 0 || grid_w <= 0 || grid_h % kWemmImageSpatialMergeSize != 0 ||
      grid_w % kWemmImageSpatialMergeSize != 0) {
    return fail("resized dimensions do not form an even patch grid");
  }
  const int patches = grid_h * grid_w;
  const int merged = patches / (kWemmImageSpatialMergeSize * kWemmImageSpatialMergeSize);
  WemmImagePreprocessInfo info;
  info.original_width = image.width;
  info.original_height = image.height;
  info.resized_width = target_w;
  info.resized_height = target_h;
  info.grid_t = 1;
  info.grid_h = grid_h;
  info.grid_w = grid_w;
  info.patches = patches;
  info.merged_tokens = merged;
  info.pixel_values.assign(static_cast<std::size_t>(patches) * kWemmVisionPatchChannels, 0.0f);
  const int mh = grid_h / kWemmImageSpatialMergeSize;
  const int mw = grid_w / kWemmImageSpatialMergeSize;
  const float normalize = 127.5f;
  std::size_t token = 0;
  for (int br = 0; br < mh; ++br) {
    for (int bc = 0; bc < mw; ++bc) {
      for (int ir = 0; ir < kWemmImageSpatialMergeSize; ++ir) {
        for (int ic = 0; ic < kWemmImageSpatialMergeSize; ++ic) {
          const int patch_y = br * kWemmImageSpatialMergeSize + ir;
          const int patch_x = bc * kWemmImageSpatialMergeSize + ic;
          float *dst_base = info.pixel_values.data() + token * kWemmVisionPatchChannels;
          for (int c = 0; c < kWemmImageChannels; ++c) {
            float *dst = dst_base + c * (kWemmImageTemporalPatchSize * kWemmImagePatchSize * kWemmImagePatchSize);
            for (int ph = 0; ph < kWemmImagePatchSize; ++ph) {
              const int sy = patch_y * kWemmImagePatchSize + ph;
              const std::uint8_t *src_row =
                  resized.data() + (static_cast<std::size_t>(sy) * target_w + patch_x * kWemmImagePatchSize) * 3;
              float *dst_row = dst + ph * kWemmImagePatchSize;
              for (int pw = 0; pw < kWemmImagePatchSize; ++pw) {
                dst_row[pw] = (static_cast<float>(src_row[pw * 3 + c]) - normalize) / normalize;
              }
            }
            // temporal_patch_size=2: a single image frame is duplicated.
            std::memcpy(dst + kWemmImagePatchSize * kWemmImagePatchSize, dst,
                        static_cast<std::size_t>(kWemmImagePatchSize * kWemmImagePatchSize) * sizeof(float));
          }
          ++token;
        }
      }
    }
  }
  *out = std::move(info);
  return true;
}

namespace {

DecodedImage transpose_rgb(const DecodedImage &image) {
  DecodedImage out;
  out.width = image.height;
  out.height = image.width;
  out.rgb.resize(image.rgb.size());
  for (int y = 0; y < image.height; ++y) {
    for (int x = 0; x < image.width; ++x) {
      const std::size_t src = (static_cast<std::size_t>(y) * image.width + x) * 3;
      const std::size_t dst = (static_cast<std::size_t>(x) * image.height + y) * 3;
      out.rgb[dst] = image.rgb[src];
      out.rgb[dst + 1] = image.rgb[src + 1];
      out.rgb[dst + 2] = image.rgb[src + 2];
    }
  }
  return out;
}

// Pillow 13 libImaging/Resample.c picks a vertical-first two-pass order when
// downscaling height much more than width; mirror the condition documented by
// the official _DecodedVideo._resize_rgb so rounded uint8 intermediates match.
std::vector<std::uint8_t> resize_bicubic_antialias_pillow13(const DecodedImage &image, int target_width,
                                                             int target_height) {
  if (image.width == target_width && image.height == target_height) return image.rgb;
  const bool vertical_first = image.height > target_height &&
                              image.height - target_height > 2 * (image.width - target_width);
  if (!vertical_first) return resize_bicubic_antialias(image, target_width, target_height);
  const DecodedImage transposed = transpose_rgb(image);
  DecodedImage transposed_out;
  transposed_out.width = target_height;
  transposed_out.height = target_width;
  transposed_out.rgb = resize_bicubic_antialias(transposed, target_height, target_width);
  return transpose_rgb(transposed_out).rgb;
}

bool wemm_video_smart_resize_bounds(int width, int height, int factor, int min_pixels,
                                          double max_pixels, int *target_width, int *target_height,
                                          std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  if (width <= 0 || height <= 0) return fail("video frame width and height must be positive");
  if (factor <= 0 || min_pixels <= 0 || !std::isfinite(max_pixels) ||
      max_pixels < static_cast<double>(min_pixels)) {
    return fail("video frame smart_resize received invalid pixel bounds");
  }
  const double ratio = static_cast<double>(std::max(width, height)) /
                       static_cast<double>(std::min(width, height));
  if (ratio > 200.0) {
    char buffer[128];
    std::snprintf(buffer, sizeof(buffer), "absolute aspect ratio must be smaller than 200, got %.6f", ratio);
    return fail(buffer);
  }
  const double scale = static_cast<double>(factor);
  const double minimum = static_cast<double>(min_pixels);
  const double h = static_cast<double>(height), w = static_cast<double>(width);
  double h_bar = std::max(scale, python_round(h / scale) * scale);
  double w_bar = std::max(scale, python_round(w / scale) * scale);
  if (h_bar * w_bar > max_pixels) {
    const double beta = std::sqrt((h * w) / max_pixels);
    h_bar = std::floor(h / beta / scale) * scale;
    w_bar = std::floor(w / beta / scale) * scale;
  } else if (h_bar * w_bar < minimum) {
    const double beta = std::sqrt(minimum / (h * w));
    h_bar = std::ceil(h * beta / scale) * scale;
    w_bar = std::ceil(w * beta / scale) * scale;
  }
  if (h_bar <= 0.0 || w_bar <= 0.0) return fail("video frame smart_resize produced invalid dimensions");
  if (target_width) *target_width = static_cast<int>(w_bar);
  if (target_height) *target_height = static_cast<int>(h_bar);
  return true;
}

// qwen_vl_utils 0.0.14 fetch_video resizes each sampled frame with
// torchvision.transforms.functional.resize(..., BICUBIC, antialias=True)
// on the uint8 TCHW tensor, then converts to float32. PyTorch's antialias
// bicubic kernel uses Keys a=-0.5, filter scale max(1, in/out), normalized
// taps and float32 accumulation; the uint8 output is rounded to nearest even.
struct FloatTap {
  int index;
  float weight;
};

std::vector<std::vector<FloatTap>> build_torchvision_taps(int in_size, int out_size) {
  const double scale = static_cast<double>(in_size) / static_cast<double>(out_size);
  const double filterscale = scale < 1.0 ? 1.0 : scale;
  const double support = 2.0 * filterscale;
  const double inv_filterscale = 1.0 / filterscale;
  std::vector<std::vector<FloatTap>> taps(static_cast<std::size_t>(out_size));
  for (int xx = 0; xx < out_size; ++xx) {
    const double center = (static_cast<double>(xx) + 0.5) * scale - 0.5;
    int xmin = static_cast<int>(std::floor(center - support));
    int xmax = static_cast<int>(std::ceil(center + support));
    if (xmin < 0) xmin = 0;
    if (xmax >= in_size) xmax = in_size - 1;
    if (xmin > xmax) continue;
    std::vector<double> weights(static_cast<std::size_t>(xmax - xmin + 1), 0.0);
    double total = 0.0;
    for (int j = xmin; j <= xmax; ++j) {
      const double w = bicubic_filter((static_cast<double>(j) - center) * inv_filterscale);
      weights[static_cast<std::size_t>(j - xmin)] = w;
      total += w;
    }
    for (int j = xmin; j <= xmax; ++j) {
      const double normalized = total != 0.0 ? weights[static_cast<std::size_t>(j - xmin)] / total : 0.0;
      if (normalized != 0.0) {
        taps[static_cast<std::size_t>(xx)].push_back({j, static_cast<float>(normalized)});
      }
    }
  }
  return taps;
}

std::vector<std::uint8_t> resize_bicubic_torchvision(const DecodedImage &image, int target_width,
                                                     int target_height) {
  if (target_width == image.width && target_height == image.height) return image.rgb;
  const int in_w = image.width;
  const int in_h = image.height;
  const auto x_taps = build_torchvision_taps(in_w, target_width);
  const auto y_taps = build_torchvision_taps(in_h, target_height);
  std::vector<float> horizontal(static_cast<std::size_t>(in_h) * target_width * 3, 0.0f);
  for (int y = 0; y < in_h; ++y) {
    const std::uint8_t *src_row = image.rgb.data() + static_cast<std::size_t>(y) * in_w * 3;
    for (int x = 0; x < target_width; ++x) {
      float *dst = horizontal.data() + (static_cast<std::size_t>(y) * target_width + x) * 3;
      for (const FloatTap &tap : x_taps[static_cast<std::size_t>(x)]) {
        const std::uint8_t *pixel = src_row + static_cast<std::size_t>(tap.index) * 3;
        dst[0] += tap.weight * static_cast<float>(pixel[0]);
        dst[1] += tap.weight * static_cast<float>(pixel[1]);
        dst[2] += tap.weight * static_cast<float>(pixel[2]);
      }
    }
  }
  std::vector<std::uint8_t> out(static_cast<std::size_t>(target_width) * target_height * 3, 0);
  for (int y = 0; y < target_height; ++y) {
    for (int x = 0; x < target_width; ++x) {
      float accum[3] = {0.0f, 0.0f, 0.0f};
      for (const FloatTap &tap : y_taps[static_cast<std::size_t>(y)]) {
        const float *src = horizontal.data() +
                           (static_cast<std::size_t>(tap.index) * target_width + x) * 3;
        accum[0] += tap.weight * src[0];
        accum[1] += tap.weight * src[1];
        accum[2] += tap.weight * src[2];
      }
      std::uint8_t *dst = out.data() + (static_cast<std::size_t>(y) * target_width + x) * 3;
      for (int c = 0; c < 3; ++c) {
        const float clamped = std::min(255.0f, std::max(0.0f, accum[c]));
        dst[c] = static_cast<std::uint8_t>(std::nearbyintf(clamped));
      }
    }
  }
  return out;
}

std::vector<float> resize_bicubic_torchvision_float(const DecodedImage &image, int target_width,
                                                    int target_height) {
  const int in_w = image.width;
  const int in_h = image.height;
  const auto x_taps = build_torchvision_taps(in_w, target_width);
  const auto y_taps = build_torchvision_taps(in_h, target_height);
  std::vector<float> horizontal(static_cast<std::size_t>(in_h) * target_width * 3, 0.0f);
  for (int y = 0; y < in_h; ++y) {
    const std::uint8_t *src_row = image.rgb.data() + static_cast<std::size_t>(y) * in_w * 3;
    for (int x = 0; x < target_width; ++x) {
      float *dst = horizontal.data() + (static_cast<std::size_t>(y) * target_width + x) * 3;
      for (const FloatTap &tap : x_taps[static_cast<std::size_t>(x)]) {
        const std::uint8_t *pixel = src_row + static_cast<std::size_t>(tap.index) * 3;
        dst[0] += tap.weight * static_cast<float>(pixel[0]);
        dst[1] += tap.weight * static_cast<float>(pixel[1]);
        dst[2] += tap.weight * static_cast<float>(pixel[2]);
      }
    }
  }
  std::vector<float> out(static_cast<std::size_t>(target_width) * target_height * 3, 0.0f);
  for (int y = 0; y < target_height; ++y) {
    for (int x = 0; x < target_width; ++x) {
      float accum[3] = {0.0f, 0.0f, 0.0f};
      for (const FloatTap &tap : y_taps[static_cast<std::size_t>(y)]) {
        const float *src = horizontal.data() +
                           (static_cast<std::size_t>(tap.index) * target_width + x) * 3;
        accum[0] += tap.weight * src[0];
        accum[1] += tap.weight * src[1];
        accum[2] += tap.weight * src[2];
      }
      float *dst = out.data() + (static_cast<std::size_t>(y) * target_width + x) * 3;
      dst[0] = accum[0];
      dst[1] = accum[1];
      dst[2] = accum[2];
    }
  }
  return out;
}

// Qwen3VLVideoProcessor._preprocess smart_resize (checkpoint processor_config
// video_processor.size) applied after qwen_vl_utils fetch_video. It counts the
// temporal-pair padded frame budget and may only differ from identity when the
// fetch_video total pixel budget is nearly saturated.
bool qwen3vl_processor_resize(int num_frames, int height, int width, const WemmVideoRules &rules,
                              int *target_width, int *target_height, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  const int factor = rules.processor_resize_factor;
  if (factor <= 0 || rules.processor_min_pixels <= 0 || rules.processor_max_pixels <= 0) {
    return fail("invalid Qwen3VL video processor resize rules");
  }
  if (height < factor || width < factor) {
    return fail("Qwen3VL video processor resize requires height and width at least the factor");
  }
  if (static_cast<double>(std::max(height, width)) / std::min(height, width) > 200.0) {
    return fail("Qwen3VL video processor resize absolute aspect ratio must be smaller than 200");
  }
  const long long t_bar = ((static_cast<long long>(num_frames) + 1) / 2) * 2;
  const double f = static_cast<double>(factor);
  long long h_bar = static_cast<long long>(python_round(height / f)) * factor;
  long long w_bar = static_cast<long long>(python_round(width / f)) * factor;
  const double max_pixels = static_cast<double>(rules.processor_max_pixels);
  const double min_pixels = static_cast<double>(rules.processor_min_pixels);
  const double pixel_count = static_cast<double>(t_bar) * static_cast<double>(h_bar) * static_cast<double>(w_bar);
  if (pixel_count > max_pixels) {
    const double beta = std::sqrt((static_cast<double>(num_frames) * height * width) / max_pixels);
    h_bar = std::max<long long>(factor, static_cast<long long>(std::floor(height / beta / f)) * factor);
    w_bar = std::max<long long>(factor, static_cast<long long>(std::floor(width / beta / f)) * factor);
  } else if (pixel_count < min_pixels) {
    const double beta = std::sqrt(min_pixels / (static_cast<double>(num_frames) * height * width));
    h_bar = static_cast<long long>(std::ceil(height * beta / f)) * factor;
    w_bar = static_cast<long long>(std::ceil(width * beta / f)) * factor;
  }
  if (h_bar <= 0 || w_bar <= 0) return fail("Qwen3VL video processor resize produced invalid dimensions");
  if (target_width) *target_width = static_cast<int>(w_bar);
  if (target_height) *target_height = static_cast<int>(h_bar);
  return true;
}

}  // namespace

bool prepare_wemm_video_inputs(const std::vector<DecodedImage> &frames,
                               WemmVideoPreprocessInfo *out, std::string *error) {
  return prepare_wemm_video_inputs(frames, WemmVideoRules::omni09b(), out, error);
}

bool prepare_wemm_video_inputs(const std::vector<DecodedImage> &frames, const WemmVideoRules &rules,
                               WemmVideoPreprocessInfo *out, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  if (out == nullptr) return fail("null video preprocessing output");
  *out = WemmVideoPreprocessInfo{};
  if (frames.empty()) return fail("video input produced no decoded frames");
  const int source_width = frames.front().width;
  const int source_height = frames.front().height;
  if (source_width <= 0 || source_height <= 0) return fail("decoded video frame has no pixels");
  const std::size_t expected_bytes = static_cast<std::size_t>(source_width) * source_height * 3;
  for (const DecodedImage &frame : frames) {
    if (frame.width != source_width || frame.height != source_height) {
      return fail("decoded video frames do not share one size");
    }
    if (frame.rgb.size() != expected_bytes) return fail("decoded video frame buffer is not RGB8 rows x cols x 3");
  }
  const int sampled_frames = static_cast<int>(frames.size());
  int target_w = 0, target_h = 0;
  std::string resize_error;
  double first_stage_max_pixels = rules.max_pixels;
  if (rules.total_pixels > 0.0) {
    const double budget = rules.total_pixels / static_cast<double>(sampled_frames) * 2.0;
    first_stage_max_pixels = std::max(std::min(rules.max_pixels, budget),
                                      static_cast<double>(rules.max_pixels_floor));
  }
  if (!wemm_video_smart_resize_bounds(source_width, source_height, rules.resize_factor,
                                      rules.min_pixels, first_stage_max_pixels, &target_w,
                                      &target_h, &resize_error)) {
    return fail(resize_error);
  }
  std::vector<std::vector<std::uint8_t>> first_stage;
  first_stage.reserve(static_cast<std::size_t>(sampled_frames));
  for (const DecodedImage &frame : frames) {
    first_stage.push_back(rules.resize_kernel == WemmVideoResizeKernel::kTorchvisionAntialias
                              ? resize_bicubic_torchvision(frame, target_w, target_h)
                              : resize_bicubic_antialias_pillow13(frame, target_w, target_h));
    if (first_stage.back().size() != static_cast<std::size_t>(target_w) * target_h * 3) {
      return fail("resized video frame buffer has wrong size");
    }
  }
  // Optional Qwen3VLVideoProcessor stage on the already resized frames.
  std::vector<std::vector<float>> resized;
  if (rules.processor_resize_factor > 0) {
    int proc_w = target_w, proc_h = target_h;
    std::string proc_error;
    if (!qwen3vl_processor_resize(sampled_frames, target_h, target_w, rules, &proc_w, &proc_h,
                                  &proc_error)) {
      return fail(proc_error);
    }
    if (proc_w != target_w || proc_h != target_h) {
      resized.reserve(static_cast<std::size_t>(sampled_frames));
      for (int i = 0; i < sampled_frames; ++i) {
        DecodedImage stage;
        stage.width = target_w;
        stage.height = target_h;
        stage.rgb = first_stage[static_cast<std::size_t>(i)];
        resized.push_back(resize_bicubic_torchvision_float(stage, proc_w, proc_h));
      }
      target_w = proc_w;
      target_h = proc_h;
    }
  }
  if (resized.empty()) {
    resized.reserve(static_cast<std::size_t>(sampled_frames));
    for (const auto &frame : first_stage) {
      std::vector<float> values(frame.size());
      for (std::size_t i = 0; i < frame.size(); ++i) values[i] = static_cast<float>(frame[i]);
      resized.push_back(std::move(values));
    }
  }
  if (target_w % kWemmImagePatchSize != 0 || target_h % kWemmImagePatchSize != 0) {
    return fail("resized video frame dimensions do not form a patch grid");
  }
  const int grid_h = target_h / kWemmImagePatchSize;
  const int grid_w = target_w / kWemmImagePatchSize;
  if (grid_h <= 0 || grid_w <= 0 || grid_h % kWemmImageSpatialMergeSize != 0 ||
      grid_w % kWemmImageSpatialMergeSize != 0) {
    return fail("resized video frame dimensions do not form an even merged patch grid");
  }
  const int padded_frames = sampled_frames + (sampled_frames % kWemmImageTemporalPatchSize);
  const int grid_t = padded_frames / kWemmImageTemporalPatchSize;
  const int patches = grid_t * grid_h * grid_w;
  const int merged_tokens = patches / (kWemmImageSpatialMergeSize * kWemmImageSpatialMergeSize);
  WemmVideoPreprocessInfo info;
  info.original_width = source_width;
  info.original_height = source_height;
  info.resized_width = target_w;
  info.resized_height = target_h;
  info.sampled_frames = sampled_frames;
  info.padded_frames = padded_frames;
  info.grid_t = grid_t;
  info.grid_h = grid_h;
  info.grid_w = grid_w;
  info.patches = patches;
  info.merged_tokens = merged_tokens;
  info.pixel_values.assign(static_cast<std::size_t>(patches) * kWemmVisionPatchChannels, 0.0f);
  const int merged_h = grid_h / kWemmImageSpatialMergeSize;
  const int merged_w = grid_w / kWemmImageSpatialMergeSize;
  const float normalize = 127.5f;
  const int patch_pixels = kWemmImagePatchSize * kWemmImagePatchSize;
  std::size_t token = 0;
  for (int t = 0; t < grid_t; ++t) {
    for (int br = 0; br < merged_h; ++br) {
      for (int bc = 0; bc < merged_w; ++bc) {
        for (int ir = 0; ir < kWemmImageSpatialMergeSize; ++ir) {
          for (int ic = 0; ic < kWemmImageSpatialMergeSize; ++ic) {
            const int patch_y = br * kWemmImageSpatialMergeSize + ir;
            const int patch_x = bc * kWemmImageSpatialMergeSize + ic;
            float *dst_base = info.pixel_values.data() + token * kWemmVisionPatchChannels;
            for (int c = 0; c < kWemmImageChannels; ++c) {
              for (int tt = 0; tt < kWemmImageTemporalPatchSize; ++tt) {
                const int frame_index = std::min(2 * t + tt, sampled_frames - 1);
                const float *src = resized[static_cast<std::size_t>(frame_index)].data();
                float *dst = dst_base + (c * kWemmImageTemporalPatchSize + tt) * patch_pixels;
                for (int ph = 0; ph < kWemmImagePatchSize; ++ph) {
                  const int sy = patch_y * kWemmImagePatchSize + ph;
                  const float *row =
                      src + (static_cast<std::size_t>(sy) * target_w + patch_x * kWemmImagePatchSize) * 3;
                  float *dst_row = dst + ph * kWemmImagePatchSize;
                  for (int pw = 0; pw < kWemmImagePatchSize; ++pw) {
                    dst_row[pw] = (row[pw * 3 + c] - normalize) / normalize;
                  }
                }
              }
            }
            ++token;
          }
        }
      }
    }
  }
  *out = std::move(info);
  return true;
}

bool prepare_wemm_joint_video_inputs(const std::vector<DecodedImage> &frames, int max_pixels,
                                     long long total_pixels, WemmVideoPreprocessInfo *out,
                                     std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    return false;
  };
  if (out == nullptr) return fail("null joint video preprocessing output");
  *out = WemmVideoPreprocessInfo{};
  if (frames.empty()) return fail("joint video input produced no decoded frames");
  if (max_pixels < kWemmJointVideoAudioMinFramePixels) {
    return fail("joint video max_pixels is below the official min_frame_pixels=4096");
  }
  if (total_pixels <= 0) return fail("joint video total_pixels budget must be positive");
  const int source_width = frames.front().width;
  const int source_height = frames.front().height;
  if (source_width <= 0 || source_height <= 0) return fail("decoded joint video frame has no pixels");
  const std::size_t expected_bytes = static_cast<std::size_t>(source_width) * source_height * 3;
  for (const DecodedImage &frame : frames) {
    if (frame.width != source_width || frame.height != source_height) {
      return fail("decoded joint video frames do not share one size");
    }
    if (frame.rgb.size() != expected_bytes) {
      return fail("decoded joint video frame buffer is not RGB8 rows x cols x 3");
    }
  }
  // Official decode_worker first smart_resizes each PyAV frame at factor 32
  // with min_frame_pixels=4096 and max_pixels from VideoAudioPolicy.budget.
  int decoder_w = 0, decoder_h = 0;
  std::string resize_error;
  if (!wemm_video_smart_resize_bounds(source_width, source_height, 32,
                                      kWemmJointVideoAudioMinFramePixels, static_cast<double>(max_pixels),
                                      &decoder_w, &decoder_h, &resize_error)) {
    return fail("joint video decoder resize rejected: " + resize_error);
  }
  std::vector<DecodedImage> decoder_frames;
  decoder_frames.reserve(frames.size());
  for (const DecodedImage &frame : frames) {
    DecodedImage resized;
    resized.width = decoder_w;
    resized.height = decoder_h;
    resized.rgb = resize_bicubic_antialias_pillow13(frame, decoder_w, decoder_h);
    decoder_frames.push_back(std::move(resized));
  }
  // _DecodedVideo.__init__ for type video_audio applies the decoder's own
  // factor-32 resize (a no-op on frames already at that target), then the
  // ordinary video factor-64 resize using the same budget max_pixels.
  int video_w = 0, video_h = 0;
  if (!wemm_video_smart_resize_bounds(decoder_w, decoder_h, 64,
                                      kWemmJointVideoAudioMinFramePixels, static_cast<double>(max_pixels),
                                      &video_w, &video_h, &resize_error)) {
    return fail("joint video factor-64 resize rejected: " + resize_error);
  }
  std::vector<DecodedImage> video_frames;
  video_frames.reserve(decoder_frames.size());
  for (const DecodedImage &frame : decoder_frames) {
    DecodedImage resized;
    resized.width = video_w;
    resized.height = video_h;
    resized.rgb = resize_bicubic_antialias_pillow13(frame, video_w, video_h);
    video_frames.push_back(std::move(resized));
  }
  const int sampled_frames = static_cast<int>(video_frames.size());
  const int padded_frames = sampled_frames + (sampled_frames % kWemmImageTemporalPatchSize);
  // qwen_vl_utils FRAME_FACTOR=2, VIDEO_MAX_TOKEN_NUM=768, min_pixels=4096.
  constexpr double kFrameFactor = 2.0;
  constexpr double kVideoMaxTokenPixels = 768.0 * 32.0 * 32.0;
  const double cap_inner = std::min(kVideoMaxTokenPixels,
                                    static_cast<double>(total_pixels) * kFrameFactor /
                                        static_cast<double>(padded_frames));
  const double cap = std::max(cap_inner, std::floor(static_cast<double>(kWemmJointVideoAudioMinFramePixels) * 1.05));
  const double final_max_pixels = std::min(cap, static_cast<double>(max_pixels));
  int target_w = 0, target_h = 0;
  if (!wemm_video_smart_resize_bounds(video_w, video_h, 32, kWemmJointVideoAudioMinFramePixels,
                                      final_max_pixels, &target_w, &target_h, &resize_error)) {
    return fail("joint video final resize rejected: " + resize_error);
  }
  if (target_w % kWemmImagePatchSize != 0 || target_h % kWemmImagePatchSize != 0) {
    return fail("resized joint video frame dimensions do not form a patch grid");
  }
  const int grid_h = target_h / kWemmImagePatchSize;
  const int grid_w = target_w / kWemmImagePatchSize;
  if (grid_h <= 0 || grid_w <= 0 || grid_h % kWemmImageSpatialMergeSize != 0 ||
      grid_w % kWemmImageSpatialMergeSize != 0) {
    return fail("resized joint video frame dimensions do not form an even merged patch grid");
  }
  std::vector<std::vector<std::uint8_t>> resized;
  resized.reserve(video_frames.size());
  for (const DecodedImage &frame : video_frames) {
    resized.push_back(resize_bicubic_antialias_pillow13(frame, target_w, target_h));
    if (resized.back().size() != static_cast<std::size_t>(target_w) * target_h * 3) {
      return fail("resized joint video frame buffer has wrong size");
    }
  }
  const int grid_t = padded_frames / kWemmImageTemporalPatchSize;
  const int patches = grid_t * grid_h * grid_w;
  const int merged_tokens = patches / (kWemmImageSpatialMergeSize * kWemmImageSpatialMergeSize);
  WemmVideoPreprocessInfo info;
  info.original_width = source_width;
  info.original_height = source_height;
  info.resized_width = target_w;
  info.resized_height = target_h;
  info.sampled_frames = sampled_frames;
  info.padded_frames = padded_frames;
  info.grid_t = grid_t;
  info.grid_h = grid_h;
  info.grid_w = grid_w;
  info.patches = patches;
  info.merged_tokens = merged_tokens;
  info.pixel_values.assign(static_cast<std::size_t>(patches) * kWemmVisionPatchChannels, 0.0f);
  const int merged_h = grid_h / kWemmImageSpatialMergeSize;
  const int merged_w = grid_w / kWemmImageSpatialMergeSize;
  const float normalize = 127.5f;
  const int patch_pixels = kWemmImagePatchSize * kWemmImagePatchSize;
  std::size_t token = 0;
  for (int t = 0; t < grid_t; ++t) {
    for (int br = 0; br < merged_h; ++br) {
      for (int bc = 0; bc < merged_w; ++bc) {
        for (int ir = 0; ir < kWemmImageSpatialMergeSize; ++ir) {
          for (int ic = 0; ic < kWemmImageSpatialMergeSize; ++ic) {
            const int patch_y = br * kWemmImageSpatialMergeSize + ir;
            const int patch_x = bc * kWemmImageSpatialMergeSize + ic;
            float *dst_base = info.pixel_values.data() + token * kWemmVisionPatchChannels;
            for (int c = 0; c < kWemmImageChannels; ++c) {
              for (int tt = 0; tt < kWemmImageTemporalPatchSize; ++tt) {
                const int frame_index = std::min(2 * t + tt, sampled_frames - 1);
                const std::uint8_t *src = resized[static_cast<std::size_t>(frame_index)].data();
                float *dst = dst_base + (c * kWemmImageTemporalPatchSize + tt) * patch_pixels;
                for (int ph = 0; ph < kWemmImagePatchSize; ++ph) {
                  const int sy = patch_y * kWemmImagePatchSize + ph;
                  const std::uint8_t *row =
                      src + (static_cast<std::size_t>(sy) * target_w + patch_x * kWemmImagePatchSize) * 3;
                  float *dst_row = dst + ph * kWemmImagePatchSize;
                  for (int pw = 0; pw < kWemmImagePatchSize; ++pw) {
                    dst_row[pw] = (static_cast<float>(row[pw * 3 + c]) - normalize) / normalize;
                  }
                }
              }
            }
            ++token;
          }
        }
      }
    }
  }
  *out = std::move(info);
  return true;
}

bool wemm_split_canonical_image_prompt(const std::string &canonical_text, std::string *before,
                                       std::string *after, std::string *error) {
  static const std::string kMarker = "<|image|>";
  const std::size_t first = canonical_text.find(kMarker);
  if (first == std::string::npos) {
    if (error) *error = "multimodal prompt must contain exactly one <|image|> placeholder (found 0)";
    return false;
  }
  if (canonical_text.find(kMarker, first + kMarker.size()) != std::string::npos) {
    if (error) *error = "multimodal prompt must contain exactly one <|image|> placeholder (found multiple); only one image per flat request is supported in this build";
    return false;
  }
  if (before) *before = canonical_text.substr(0, first);
  if (after) *after = canonical_text.substr(first + kMarker.size());
  return true;
}

std::string wemm_render_image_prompt(const std::string &before, const std::string &after,
                                     int merged_image_tokens) {
  std::string rendered;
  rendered.reserve(64 + before.size() + after.size() +
                   static_cast<std::size_t>(std::max(0, merged_image_tokens)) *
                       std::string("<|image_pad|>").size());
  rendered += "\n<|im_start|>user\n";
  rendered += python_strip(before);
  rendered += "<|vision_start|>";
  for (int i = 0; i < merged_image_tokens; ++i) rendered += "<|image_pad|>";
  rendered += "<|vision_end|>";
  rendered += python_strip(after);
  rendered += "<|im_end|>\n";
  return rendered;
}

bool wemm_build_image_position_ids(const std::vector<int> &input_ids, int grid_t, int grid_h,
                                   int grid_w, std::vector<int> *pos_t, std::vector<int> *pos_h,
                                   std::vector<int> *pos_w, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  if (grid_t != 1) return fail("single-image WeMM template requires image_grid_thw[0] == 1");
  if (grid_h <= 0 || grid_w <= 0 || grid_h % kWemmImageSpatialMergeSize != 0 ||
      grid_w % kWemmImageSpatialMergeSize != 0) {
    return fail("image grid must have positive even height and width");
  }
  const int merged_h = grid_h / kWemmImageSpatialMergeSize;
  const int merged_w = grid_w / kWemmImageSpatialMergeSize;
  const int image_tokens = merged_h * merged_w;
  int start = -1;
  for (std::size_t i = 0; i < input_ids.size(); ++i) {
    if (input_ids[i] == kWemmVisionStartTokenId) {
      if (start >= 0) return fail("native image template contains multiple vision_start tokens");
      start = static_cast<int>(i);
    }
  }
  if (start < 0) return fail("native image template is missing <|vision_start|>");
  if (static_cast<std::size_t>(start + 1 + image_tokens + 1) >= input_ids.size() + 1) {
    return fail("native image template is truncated inside the image block");
  }
  for (int i = 0; i < image_tokens; ++i) {
    if (input_ids[static_cast<std::size_t>(start + 1 + i)] != kWemmImageTokenId) {
      return fail("native image template image_pad count does not match image grid (" +
                  std::to_string(image_tokens) + " merged tokens expected)");
    }
  }
  if (input_ids[static_cast<std::size_t>(start + 1 + image_tokens)] != kWemmVisionEndTokenId) {
    return fail("native image template image block does not end with <|vision_end|>");
  }
  for (std::size_t i = 0; i < input_ids.size(); ++i) {
    if (i > static_cast<std::size_t>(start) && i <= static_cast<std::size_t>(start + image_tokens + 1) &&
        input_ids[i] == kWemmVisionStartTokenId) {
      return fail("nested vision_start inside image block");
    }
  }
  const int L = static_cast<int>(input_ids.size());
  const int first_image = start + 1;      // ed: index of first <|image_pad|>
  const int prefix_len = first_image;     // tokens 0..first_image-1 are prefix text + vision_start
  const int llm_t = grid_t;
  const int llm_h = merged_h;
  const int llm_w = merged_w;
  const int max_pos = std::max({llm_t, llm_h, llm_w});
  std::vector<int> t(static_cast<std::size_t>(L)), h(static_cast<std::size_t>(L)),
      w(static_cast<std::size_t>(L));
  // Leading text (including the <|vision_start|> token) occupies 0..prefix_len-1.
  for (int i = 0; i < prefix_len; ++i) t[i] = h[i] = w[i] = i;
  int cursor = first_image;
  for (int ti = 0; ti < llm_t; ++ti) {
    for (int hi = 0; hi < llm_h; ++hi) {
      for (int wi = 0; wi < llm_w; ++wi) {
        t[cursor] = prefix_len + ti;
        h[cursor] = prefix_len + hi;
        w[cursor] = prefix_len + wi;
        ++cursor;
      }
    }
  }
  const int after_start = prefix_len + max_pos;
  int trailing = 0;
  for (int i = cursor; i < L; ++i) {
    t[i] = h[i] = w[i] = after_start + trailing;
    ++trailing;
  }
  if (pos_t) *pos_t = std::move(t);
  if (pos_h) *pos_h = std::move(h);
  if (pos_w) *pos_w = std::move(w);
  return true;
}

int WemmVisionGeometry::pos_grid_side() const {
  if (num_position_embeddings <= 0) return 0;
  const int side = static_cast<int>(std::llround(std::sqrt(static_cast<double>(num_position_embeddings))));
  return side * side == num_position_embeddings ? side : 0;
}

std::size_t WemmVisionGeometry::weight_bytes_fp32() const {
  const std::size_t H = static_cast<std::size_t>(std::max(0, hidden_size));
  const std::size_t I = static_cast<std::size_t>(std::max(0, intermediate_size));
  const std::size_t O = static_cast<std::size_t>(std::max(0, out_hidden_size));
  const std::size_t P = static_cast<std::size_t>(std::max(0, num_position_embeddings));
  const std::size_t PC = static_cast<std::size_t>(std::max(0, patch_channels()));
  const std::size_t MD = static_cast<std::size_t>(std::max(0, merged_dim()));
  const std::size_t D = static_cast<std::size_t>(std::max(0, depth));
  const std::size_t patch = H * PC + H + P * H;
  const std::size_t block = (H + H) + (3 * H * H + 3 * H) + (H * H + H) +
                            (H + H) + (I * H + I) + (H * I + H);
  const std::size_t merger = (H + H) + (MD * MD + MD) + (O * MD + O);
  return (patch + D * block + merger) * sizeof(float);
}

namespace {
int vision_depth_hint(const std::string &model_dir) {
  try {
    const Json root = Json::parse(read_text_file(model_dir + "/config.json"));
    if (root.contains("vision_config") && root.at("vision_config").is_object()) {
      const Json &v = root.at("vision_config");
      if (v.contains("depth") && v.at("depth").is_number() && v.at("depth").as_int() > 0) {
        return v.at("depth").as_int();
      }
    }
  } catch (const std::exception &) {
  }
  return kWemmVisionDepth;
}

void resolve_vision_source_descriptor(const std::string &model_dir,
                                      std::string *source_file,
                                      std::string *source_path) {
  std::string file = "model.safetensors";
  SafetensorsLayout layout;
  std::string layout_error;
  if (resolve_safetensors_layout(model_dir, &layout, &layout_error)) {
    if (!layout.is_sharded) {
      if (!layout.shard_files.empty()) file = layout.shard_files.front();
    } else {
      file = layout.index_file;
      try {
        const Json idx = Json::parse(read_text_file(model_dir + "/" + layout.index_file));
        if (idx.contains("weight_map") && idx.at("weight_map").is_object()) {
          std::string common;
          bool uniform = true;
          for (const auto &entry : idx.at("weight_map").as_object()) {
            if (entry.first.rfind("model.visual.", 0) != 0 || !entry.second.is_string()) continue;
            const std::string shard = entry.second.as_string();
            if (common.empty()) common = shard;
            else if (common != shard) { uniform = false; break; }
          }
          if (uniform && !common.empty()) file = common;
        }
      } catch (const std::exception &) {
      }
    }
  }
  if (source_file) *source_file = file;
  if (source_path) *source_path = model_dir + "/" + file;
}

std::string vision_detail_text(const WemmVisionGeometry &g, const std::string &suffix) {
  const int merged = g.merged_dim();
  return "Qwen3.5 vision tower (" + std::to_string(g.depth) + " blocks, hidden=" +
         std::to_string(g.hidden_size) + ") + spatial merger " + std::to_string(merged) + "->" +
         std::to_string(merged) + "->" + std::to_string(g.out_hidden_size) + " " + suffix;
}
}  // namespace

bool parse_wemm_vision_config_json(const std::string &model_dir, WemmVisionGeometry *out,
                                   std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  try {
    const Json root = Json::parse(read_text_file(model_dir + "/config.json"));
    if (!root.contains("vision_config") || !root.at("vision_config").is_object()) {
      return fail("model config.json has no vision_config");
    }
    const Json &v = root.at("vision_config");
    if (v.contains("model_type") && v.at("model_type").is_string() &&
        v.at("model_type").as_string() != "qwen3_5") {
      return fail("unsupported vision_config.model_type");
    }
    auto req_pos_int = [&](const char *key, int *dst) -> bool {
      if (!v.contains(key) || !v.at(key).is_number()) return false;
      const int val = v.at(key).as_int();
      if (val <= 0) return false;
      *dst = val;
      return true;
    };
    WemmVisionGeometry g;
    if (!req_pos_int("depth", &g.depth) ||
        !req_pos_int("hidden_size", &g.hidden_size) ||
        !req_pos_int("in_channels", &g.in_channels) ||
        !req_pos_int("intermediate_size", &g.intermediate_size) ||
        !req_pos_int("num_heads", &g.num_heads) ||
        !req_pos_int("out_hidden_size", &g.out_hidden_size) ||
        !req_pos_int("patch_size", &g.patch_size) ||
        !req_pos_int("spatial_merge_size", &g.spatial_merge_size) ||
        !req_pos_int("temporal_patch_size", &g.temporal_patch_size) ||
        !req_pos_int("num_position_embeddings", &g.num_position_embeddings)) {
      return fail("invalid or missing integer field in WeMM vision_config");
    }
    if (g.in_channels != kWemmImageChannels ||
        g.patch_size != kWemmImagePatchSize ||
        g.temporal_patch_size != kWemmImageTemporalPatchSize ||
        g.spatial_merge_size != kWemmImageSpatialMergeSize) {
      return fail("unsupported WeMM vision_config patch geometry (expected 3ch, patch=16, temporal=2, merge=2)");
    }
    if (g.hidden_size % g.num_heads != 0) {
      return fail("vision_config.hidden_size must be divisible by num_heads");
    }
    const int head_dim = g.hidden_size / g.num_heads;
    if (head_dim <= 0 || head_dim % 4 != 0) {
      return fail("vision_config head_dim (hidden_size/num_heads) must be a positive multiple of 4");
    }
    if (g.pos_grid_side() <= 0) {
      return fail("vision_config.num_position_embeddings must be a positive perfect square");
    }
    if (!v.contains("hidden_act") || !v.at("hidden_act").is_string() ||
        v.at("hidden_act").as_string() != "gelu_pytorch_tanh") {
      return fail("unsupported vision_config.hidden_act (expected gelu_pytorch_tanh)");
    }
    if (v.contains("deepstack_visual_indexes") && !v.at("deepstack_visual_indexes").as_array().empty()) {
      return fail("vision deepstack indexes are not supported in this build");
    }
    if (root.contains("text_config") && root.at("text_config").is_object()) {
      const Json &tc = root.at("text_config");
      if (tc.contains("hidden_size") && tc.at("hidden_size").is_number() &&
          tc.at("hidden_size").as_int() != g.out_hidden_size) {
        return fail("vision_config.out_hidden_size (" + std::to_string(g.out_hidden_size) +
                    ") does not match text_config.hidden_size (" +
                    std::to_string(tc.at("hidden_size").as_int()) + ")");
      }
    }
    if (root.contains("embedding_dimension") && root.at("embedding_dimension").is_number() &&
        root.at("embedding_dimension").as_int() != g.out_hidden_size) {
      return fail("vision_config.out_hidden_size (" + std::to_string(g.out_hidden_size) +
                  ") does not match embedding_dimension (" +
                  std::to_string(root.at("embedding_dimension").as_int()) + ")");
    }
    auto root_int = [&](const char *key, int expected) {
      return root.contains(key) && root.at(key).is_number() && root.at(key).as_int() == expected;
    };
    bool embedding_id_ok = false;
    if (root.contains("embedding_token_id")) {
      embedding_id_ok = root_int("embedding_token_id", kWemmEmbeddingTokenId);
    } else if (is_wemm_vl_config_json(model_dir + "/config.json")) {
      int tok_emb_id = -1;
      std::string tok_error;
      embedding_id_ok =
          read_wemm_embedding_token_id_from_tokenizer(model_dir, &tok_emb_id, &tok_error) &&
          tok_emb_id == kWemmEmbeddingTokenId;
    }
    if (!root_int("image_token_id", kWemmImageTokenId) ||
        !root_int("vision_start_token_id", kWemmVisionStartTokenId) ||
        !root_int("vision_end_token_id", kWemmVisionEndTokenId) ||
        !embedding_id_ok) {
      return fail("WeMM special token ids differ from the supported native template");
    }
    if (out) *out = g;
    if (error) error->clear();
    return true;
  } catch (const std::exception &e) {
    return fail(std::string("cannot parse WeMM vision config.json: ") + e.what());
  }
}

bool wemm_vision_weights_present(const std::string &model_dir, std::string *detail) {
  auto fail = [&](const std::string &message) {
    if (detail) *detail = message;
    return false;
  };
  try {
    const SafetensorsFile weights = SafetensorsFile::open_model_dir_readonly(model_dir);
    const int depth = vision_depth_hint(model_dir);
    const std::string last_block =
        "model.visual.blocks." + std::to_string(depth - 1) + ".mlp.linear_fc2.weight";
    const std::string required[] = {
        "model.visual.patch_embed.proj.weight",
        "model.visual.pos_embed.weight",
        "model.visual.blocks.0.attn.qkv.weight",
        last_block,
        "model.visual.merger.linear_fc2.weight",
    };
    for (const std::string &name : required) {
      if (!weights.contains(name)) return fail("missing vision tensor '" + name + "'");
    }
    if (detail) *detail = "visual weights present in read-only safetensors";
    return true;
  } catch (const std::exception &e) {
    return fail(e.what());
  }
}

struct WemmVisionTower::Impl {
  struct Block {
    std::vector<float> norm1_w, norm1_b;
    std::vector<float> qkv_w, qkv_b;
    std::vector<float> proj_w, proj_b;
    std::vector<float> norm2_w, norm2_b;
    std::vector<float> fc1_w, fc1_b;
    std::vector<float> fc2_w, fc2_b;
  };
  WemmVisionGeometry geom;
  WemmVisionLoadInfo info;
  std::vector<Block> blocks;
  std::vector<float> patch_w, patch_b;
  std::vector<float> pos_embed;
  std::vector<float> merger_norm_w, merger_norm_b;
  std::vector<float> merger_fc1_w, merger_fc1_b;
  std::vector<float> merger_fc2_w, merger_fc2_b;
};

namespace {
std::vector<float> read_tensor(SafetensorsFile *weights, const std::string &name,
                               std::initializer_list<long long> expected,
                               std::size_t *tensor_count, std::size_t *fp32_bytes) {
  const SafetensorInfo &info = weights->info(name);
  if (info.shape.size() != expected.size()) {
    throw std::runtime_error("vision tensor '" + name + "' has unexpected rank");
  }
  std::size_t product = 1;
  std::size_t i = 0;
  for (const long long dim : expected) {
    if (dim <= 0 || info.shape[i] != dim) {
      throw std::runtime_error("vision tensor '" + name + "' has unexpected shape");
    }
    product *= static_cast<std::size_t>(dim);
    ++i;
  }
  if (info.dtype != "BF16" && info.dtype != "F32") {
    throw std::runtime_error("vision tensor '" + name + "' has unsupported dtype " + info.dtype);
  }
  std::vector<float> values = weights->to_float32(name);
  if (values.size() != product) throw std::runtime_error("vision tensor '" + name + "' size mismatch");
  ++(*tensor_count);
  *fp32_bytes += values.size() * sizeof(float);
  return values;
}
}  // namespace

WemmVisionTower::WemmVisionTower() : impl_(std::make_unique<Impl>()) {}
WemmVisionTower::~WemmVisionTower() = default;
const WemmVisionLoadInfo &WemmVisionTower::load_info() const { return impl_->info; }
const WemmVisionGeometry &WemmVisionTower::geometry() const { return impl_->geom; }

bool WemmVisionTower::probe(const std::string &model_dir, WemmVisionLoadInfo *info, std::string *error) {
  try {
    std::string detail;
    if (!wemm_vision_weights_present(model_dir, &detail)) {
      if (error) *error = detail;
      return false;
    }
    WemmVisionGeometry g;
    if (!parse_wemm_vision_config_json(model_dir, &g, error)) return false;
    std::string source_file, source_path;
    resolve_vision_source_descriptor(model_dir, &source_file, &source_path);
    WemmVisionLoadInfo load_info;
    load_info.available = true;
    load_info.state = "unloaded";
    load_info.detail = vision_detail_text(g, "present in read-only safetensors; CPU FP32 weights load lazily");
    load_info.profile = "cpu-fp32";
    load_info.compute_units = "cpu";
    load_info.source_format = "safetensors";
    load_info.source_file = source_file;
    load_info.source_path = source_path;
    load_info.source_dtype = "bf16-safetensors";
    load_info.architecture = "qwen3_5";
    load_info.projector_type = "qwen3vl_merger";
    load_info.blocks = g.depth;
    load_info.hidden = g.hidden_size;
    load_info.out_hidden = g.out_hidden_size;
    load_info.weight_tensors = g.weight_tensor_count();
    load_info.source_tensors = load_info.weight_tensors;
    load_info.weight_bytes_fp32 = g.weight_bytes_fp32();
    if (info) *info = load_info;
    if (error) error->clear();
    return true;
  } catch (const std::exception &e) {
    if (error) *error = std::string("cannot probe WeMM vision weights: ") + e.what();
    return false;
  }
}

std::shared_ptr<const WemmVisionTower> WemmVisionTower::load(const std::string &model_dir,
                                                             std::string *error) {
  auto fail = [&](const std::string &message) -> std::shared_ptr<const WemmVisionTower> {
    if (error) *error = message;
    return nullptr;
  };
  const double start = now_ms();
  try {
    WemmVisionGeometry g;
    std::string config_error;
    if (!parse_wemm_vision_config_json(model_dir, &g, &config_error)) return fail(config_error);
    SafetensorsFile weights = SafetensorsFile::open_model_dir_readonly(model_dir);
    std::shared_ptr<WemmVisionTower> tower(new WemmVisionTower());
    Impl &s = *tower->impl_;
    s.geom = g;
    const long long H = g.hidden_size;
    const long long I = g.intermediate_size;
    const long long O = g.out_hidden_size;
    const long long P = g.num_position_embeddings;
    const long long M = g.merged_dim();
    std::size_t count = 0, bytes = 0;
    const std::string p = "model.visual.";
    s.patch_w = read_tensor(&weights, p + "patch_embed.proj.weight",
                            {H, g.in_channels, g.temporal_patch_size, g.patch_size, g.patch_size},
                            &count, &bytes);
    s.patch_b = read_tensor(&weights, p + "patch_embed.proj.bias", {H}, &count, &bytes);
    s.pos_embed = read_tensor(&weights, p + "pos_embed.weight", {P, H}, &count, &bytes);
    s.blocks.resize(static_cast<std::size_t>(g.depth));
    for (int li = 0; li < g.depth; ++li) {
      const std::string b = p + "blocks." + std::to_string(li) + ".";
      Impl::Block &layer = s.blocks[static_cast<std::size_t>(li)];
      layer.norm1_w = read_tensor(&weights, b + "norm1.weight", {H}, &count, &bytes);
      layer.norm1_b = read_tensor(&weights, b + "norm1.bias", {H}, &count, &bytes);
      layer.qkv_w = read_tensor(&weights, b + "attn.qkv.weight", {3 * H, H}, &count, &bytes);
      layer.qkv_b = read_tensor(&weights, b + "attn.qkv.bias", {3 * H}, &count, &bytes);
      layer.proj_w = read_tensor(&weights, b + "attn.proj.weight", {H, H}, &count, &bytes);
      layer.proj_b = read_tensor(&weights, b + "attn.proj.bias", {H}, &count, &bytes);
      layer.norm2_w = read_tensor(&weights, b + "norm2.weight", {H}, &count, &bytes);
      layer.norm2_b = read_tensor(&weights, b + "norm2.bias", {H}, &count, &bytes);
      layer.fc1_w = read_tensor(&weights, b + "mlp.linear_fc1.weight", {I, H}, &count, &bytes);
      layer.fc1_b = read_tensor(&weights, b + "mlp.linear_fc1.bias", {I}, &count, &bytes);
      layer.fc2_w = read_tensor(&weights, b + "mlp.linear_fc2.weight", {H, I}, &count, &bytes);
      layer.fc2_b = read_tensor(&weights, b + "mlp.linear_fc2.bias", {H}, &count, &bytes);
    }
    s.merger_norm_w = read_tensor(&weights, p + "merger.norm.weight", {H}, &count, &bytes);
    s.merger_norm_b = read_tensor(&weights, p + "merger.norm.bias", {H}, &count, &bytes);
    s.merger_fc1_w = read_tensor(&weights, p + "merger.linear_fc1.weight", {M, M}, &count, &bytes);
    s.merger_fc1_b = read_tensor(&weights, p + "merger.linear_fc1.bias", {M}, &count, &bytes);
    s.merger_fc2_w = read_tensor(&weights, p + "merger.linear_fc2.weight", {O, M}, &count, &bytes);
    s.merger_fc2_b = read_tensor(&weights, p + "merger.linear_fc2.bias", {O}, &count, &bytes);
    std::string source_file, source_path;
    resolve_vision_source_descriptor(model_dir, &source_file, &source_path);
    s.info.available = true;
    s.info.state = "loaded";
    s.info.blocks = g.depth;
    s.info.hidden = g.hidden_size;
    s.info.out_hidden = g.out_hidden_size;
    s.info.weight_tensors = count;
    s.info.source_tensors = count;
    s.info.weight_bytes_fp32 = bytes;
    s.info.load_ms = now_ms() - start;
    s.info.peak_rss_bytes = process_rss_bytes();
    s.info.source_format = "safetensors";
    s.info.source_path = source_path;
    s.info.source_file = source_file;
    s.info.source_dtype = "bf16-safetensors";
    s.info.architecture = "qwen3_5";
    s.info.projector_type = "qwen3vl_merger";
    s.info.detail = vision_detail_text(g, "loaded from read-only BF16 safetensors as CPU FP32");
    return tower;
  } catch (const std::exception &e) {
    return fail(std::string("cannot load WeMM vision weights: ") + e.what());
  }
}

std::shared_ptr<const WemmVisionTower> WemmVisionTower::load_from_gguf(const std::string &mmproj_path,
                                                                      std::string *error) {
  auto fail = [&](const std::string &message) -> std::shared_ptr<const WemmVisionTower> {
    if (error) *error = message;
    return nullptr;
  };
  const double start = now_ms();
  try {
    std::string validation_error;
    if (!validate_wemm_vision_gguf_file(mmproj_path, &validation_error)) {
      return fail(validation_error);
    }
    gguf::MappedModel model;
    std::string read_error;
    if (!gguf::read_model(mmproj_path, &model, &read_error)) {
      return fail("cannot read WeMM GGUF vision mmproj: " + read_error);
    }
    std::shared_ptr<WemmVisionTower> tower(new WemmVisionTower());
    Impl &s = *tower->impl_;
    std::size_t count = 0, bytes = 0;
    auto decode = [&](const char *canonical, std::vector<float> *dst) -> bool {
      const WemmGgufVisionTensorMapping *mapping = wemm_vision_gguf_find_by_canonical(canonical);
      if (mapping == nullptr) {
        if (error) *error = "internal: unmapped canonical vision tensor '" + std::string(canonical) + "'";
        return false;
      }
      std::vector<float> values;
      std::string decode_error;
      if (!wemm_vision_gguf_decode_tensor(model, *mapping, &values, &decode_error)) {
        if (error) *error = "cannot decode WeMM GGUF vision mmproj tensor '" + std::string(canonical) +
                            "': " + decode_error;
        return false;
      }
      ++count;
      bytes += values.size() * sizeof(float);
      *dst = std::move(values);
      return true;
    };
    const std::string p = "model.visual.";
    if (!decode((p + "patch_embed.proj.weight").c_str(), &s.patch_w) ||
        !decode((p + "patch_embed.proj.bias").c_str(), &s.patch_b) ||
        !decode((p + "pos_embed.weight").c_str(), &s.pos_embed)) {
      return fail(error ? *error : std::string("cannot decode GGUF vision patch/position tensors"));
    }
    s.blocks.resize(kWemmVisionDepth);
    for (int li = 0; li < kWemmVisionDepth; ++li) {
      const std::string b = p + "blocks." + std::to_string(li) + ".";
      Impl::Block &layer = s.blocks[static_cast<std::size_t>(li)];
      if (!decode((b + "norm1.weight").c_str(), &layer.norm1_w) ||
          !decode((b + "norm1.bias").c_str(), &layer.norm1_b) ||
          !decode((b + "attn.qkv.weight").c_str(), &layer.qkv_w) ||
          !decode((b + "attn.qkv.bias").c_str(), &layer.qkv_b) ||
          !decode((b + "attn.proj.weight").c_str(), &layer.proj_w) ||
          !decode((b + "attn.proj.bias").c_str(), &layer.proj_b) ||
          !decode((b + "norm2.weight").c_str(), &layer.norm2_w) ||
          !decode((b + "norm2.bias").c_str(), &layer.norm2_b) ||
          !decode((b + "mlp.linear_fc1.weight").c_str(), &layer.fc1_w) ||
          !decode((b + "mlp.linear_fc1.bias").c_str(), &layer.fc1_b) ||
          !decode((b + "mlp.linear_fc2.weight").c_str(), &layer.fc2_w) ||
          !decode((b + "mlp.linear_fc2.bias").c_str(), &layer.fc2_b)) {
        return fail(error ? *error : std::string("cannot decode GGUF vision block tensors"));
      }
    }
    if (!decode((p + "merger.norm.weight").c_str(), &s.merger_norm_w) ||
        !decode((p + "merger.norm.bias").c_str(), &s.merger_norm_b) ||
        !decode((p + "merger.linear_fc1.weight").c_str(), &s.merger_fc1_w) ||
        !decode((p + "merger.linear_fc1.bias").c_str(), &s.merger_fc1_b) ||
        !decode((p + "merger.linear_fc2.weight").c_str(), &s.merger_fc2_w) ||
        !decode((p + "merger.linear_fc2.bias").c_str(), &s.merger_fc2_b)) {
      return fail(error ? *error : std::string("cannot decode GGUF vision merger tensors"));
    }
    const std::size_t slash = mmproj_path.find_last_of('/');
    s.info.source_format = "gguf-mmproj";
    s.info.source_path = mmproj_path;
    s.info.source_file = slash == std::string::npos ? mmproj_path : mmproj_path.substr(slash + 1);
    s.info.source_sha256 = sha256_file(mmproj_path);
    s.info.source_dtype = wemm_vision_gguf_source_dtype(model);
    s.info.architecture = "clip";
    s.info.projector_type = "qwen3vl_merger";
    std::map<std::string, std::size_t> type_counts;
    for (const gguf::TensorInfo &tensor : model.tensors()) ++type_counts[tensor.type_name];
    s.info.tensor_type_counts.assign(type_counts.begin(), type_counts.end());
    s.info.available = true;
    s.info.state = "loaded";
    s.info.profile = "cpu-fp32";
    s.info.compute_units = "cpu";
    s.info.weight_source = "read-only-gguf-mmproj-clip-per-tensor-dequant-to-cpu-fp32";
    s.info.blocks = kWemmVisionDepth;
    s.info.weight_tensors = count;
    s.info.source_tensors = model.tensors().size();
    s.info.weight_bytes_fp32 = bytes;
    s.info.load_ms = now_ms() - start;
    s.info.peak_rss_bytes = process_rss_bytes();
    s.info.detail = "Qwen3.5 vision tower (12 blocks) + spatial merger 3072->3072->1024 loaded from read-only "
                    "GGUF vision mmproj (" + s.info.source_dtype + ") as CPU FP32";
    return tower;
  } catch (const std::exception &e) {
    return fail(std::string("cannot load WeMM GGUF vision mmproj: ") + e.what());
  }
}

bool WemmVisionTower::project_grid(int grid_t, int grid_h, int grid_w, int patches, int merged_tokens,
                                   const std::vector<float> &pixel_values, std::vector<float> *out,
                                   WemmVisionStats *stats, std::string *error) const {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  if (!impl_ || !impl_->info.available) return fail("WeMM vision tower is not loaded");
  if (out == nullptr) return fail("null vision output");
  if (grid_t <= 0 || grid_h <= 0 || grid_w <= 0 ||
      grid_h % kWemmImageSpatialMergeSize != 0 || grid_w % kWemmImageSpatialMergeSize != 0) {
    return fail("invalid vision patch grid");
  }
  const int S = patches;
  const int slice_patches = grid_h * grid_w;
  if (S != grid_t * slice_patches) return fail("patch count does not match vision grid");
  const int N = merged_tokens;
  if (N != S / (kWemmImageSpatialMergeSize * kWemmImageSpatialMergeSize)) {
    return fail("merged token count does not match patch count");
  }
  if (pixel_values.size() != static_cast<std::size_t>(S) * kWemmVisionPatchChannels) {
    return fail("prepared pixel_values has wrong size");
  }
  const Impl &s = *impl_;
  const WemmVisionGeometry &g = s.geom;
  const int H = g.hidden_size;
  const int I = g.intermediate_size;
  const int O = g.out_hidden_size;
  const int depth = g.depth;
  const int heads = g.num_heads;
  const int head_dim = g.head_dim();
  const int half_head = head_dim / 2;
  const int rot_half = half_head / 2;
  const int side = g.pos_grid_side();
  const int merge_size = g.spatial_merge_size;
  const int merge_unit = g.merge_unit();
  const int merged_dim = g.merged_dim();
  const int patch_channels = g.patch_channels();

  WemmVisionStats out_stats;
  out_stats.blocks = depth;
  out_stats.patches = S;
  out_stats.merged_tokens = N;
  out_stats.temporal_slices = grid_t;
  const double total_start = now_ms();

  // 1. Conv3d patch embedding as a [S, patch_channels] x [H, patch_channels]^T linear + bias.
  double t0 = now_ms();
  std::vector<float> hidden;
  linear_forward(pixel_values.data(), s.patch_w.data(), s.patch_b.data(), S,
                 patch_channels, H, hidden);
  out_stats.patch_embed_ms = now_ms() - t0;

  // 2. Interpolated 2-D absolute position embedding (fast_pos_embed_interpolate)
  // followed by pixel-shuffle token reordering into merged-block order.
  t0 = now_ms();
  const std::vector<float> h_idxs = linspace_float(0.0f, static_cast<float>(side - 1), grid_h);
  const std::vector<float> w_idxs = linspace_float(0.0f, static_cast<float>(side - 1), grid_w);
  std::vector<int> h_floor(grid_h), h_ceil(grid_h);
  std::vector<int> w_floor(grid_w), w_ceil(grid_w);
  std::vector<float> dh(grid_h), dw(grid_w);
  for (int i = 0; i < grid_h; ++i) {
    h_floor[i] = static_cast<int>(h_idxs[static_cast<std::size_t>(i)]);
    h_ceil[i] = std::min(h_floor[i] + 1, side - 1);
    dh[i] = h_idxs[static_cast<std::size_t>(i)] - static_cast<float>(h_floor[i]);
  }
  for (int i = 0; i < grid_w; ++i) {
    w_floor[i] = static_cast<int>(w_idxs[static_cast<std::size_t>(i)]);
    w_ceil[i] = std::min(w_floor[i] + 1, side - 1);
    dw[i] = w_idxs[static_cast<std::size_t>(i)] - static_cast<float>(w_floor[i]);
  }
  std::vector<float> pos_grid(static_cast<std::size_t>(grid_h) * grid_w * H);
  for (int yi = 0; yi < grid_h; ++yi) {
    const int r0 = h_floor[yi] * side, r2 = h_ceil[yi] * side;
    const float dy = dh[yi];
    for (int xi = 0; xi < grid_w; ++xi) {
      const float dx = dw[xi];
      const float weights[4] = {(1.0f - dy) * (1.0f - dx), (1.0f - dy) * dx, dy * (1.0f - dx), dy * dx};
      const int rows[4] = {r0 + w_floor[xi], r0 + w_ceil[xi], r2 + w_floor[xi], r2 + w_ceil[xi]};
      const float *p0 = s.pos_embed.data() + static_cast<std::size_t>(rows[0]) * H;
      const float *p1 = s.pos_embed.data() + static_cast<std::size_t>(rows[1]) * H;
      const float *p2 = s.pos_embed.data() + static_cast<std::size_t>(rows[2]) * H;
      const float *p3 = s.pos_embed.data() + static_cast<std::size_t>(rows[3]) * H;
      float *dst = pos_grid.data() + (static_cast<std::size_t>(yi) * grid_w + xi) * H;
      for (int d = 0; d < H; ++d) {
        dst[d] = weights[0] * p0[d] + weights[1] * p1[d] + weights[2] * p2[d] + weights[3] * p3[d];
      }
    }
  }
  const int merged_h = grid_h / merge_size;
  const int merged_w = grid_w / merge_size;
  std::vector<float> pos_ordered(static_cast<std::size_t>(slice_patches) * H);
  int token = 0;
  for (int br = 0; br < merged_h; ++br) {
    for (int bc = 0; bc < merged_w; ++bc) {
      for (int ir = 0; ir < merge_size; ++ir) {
        for (int ic = 0; ic < merge_size; ++ic) {
          const int y = br * merge_size + ir;
          const int x = bc * merge_size + ic;
          const float *src = pos_grid.data() + (static_cast<std::size_t>(y) * grid_w + x) * H;
          float *dst = pos_ordered.data() + static_cast<std::size_t>(token) * H;
          std::copy(src, src + H, dst);
          ++token;
        }
      }
    }
  }
  for (int slice = 0; slice < grid_t; ++slice) {
    for (int p = 0; p < slice_patches; ++p) {
      float *dst = hidden.data() + (static_cast<std::size_t>(slice) * slice_patches + p) * H;
      const float *src = pos_ordered.data() + static_cast<std::size_t>(p) * H;
      for (int d = 0; d < H; ++d) dst[d] += src[d];
    }
  }
  out_stats.position_embed_ms = now_ms() - t0;

  // 3. Vision rotary tables: row and column frequencies concatenated, then
  // duplicated for rotate_half over the full head_dim.
  t0 = now_ms();
  std::vector<float> inv_freq(rot_half);
  for (int i = 0; i < rot_half; ++i) {
    inv_freq[static_cast<std::size_t>(i)] =
        static_cast<float>(1.0 / std::pow(10000.0, static_cast<double>(2 * i) / static_cast<double>(half_head)));
  }
  const int max_hw = std::max(grid_h, grid_w);
  std::vector<float> freq_table(static_cast<std::size_t>(max_hw) * rot_half);
  for (int p = 0; p < max_hw; ++p) {
    for (int i = 0; i < rot_half; ++i) {
      freq_table[static_cast<std::size_t>(p) * rot_half + i] =
          static_cast<float>(p) * inv_freq[static_cast<std::size_t>(i)];
    }
  }
  std::vector<float> cos_spatial(static_cast<std::size_t>(slice_patches) * head_dim);
  std::vector<float> sin_spatial(static_cast<std::size_t>(slice_patches) * head_dim);
  token = 0;
  for (int br = 0; br < merged_h; ++br) {
    for (int bc = 0; bc < merged_w; ++bc) {
      for (int ir = 0; ir < merge_size; ++ir) {
        for (int ic = 0; ic < merge_size; ++ic) {
          const int row = br * merge_size + ir;
          const int col = bc * merge_size + ic;
          const float *fr = freq_table.data() + static_cast<std::size_t>(row) * rot_half;
          const float *fc = freq_table.data() + static_cast<std::size_t>(col) * rot_half;
          float *cdst = cos_spatial.data() + static_cast<std::size_t>(token) * head_dim;
          float *sdst = sin_spatial.data() + static_cast<std::size_t>(token) * head_dim;
          for (int i = 0; i < half_head; ++i) {
            const float theta = i < rot_half ? fr[i] : fc[i - rot_half];
            const float c = std::cos(theta), sn = std::sin(theta);
            cdst[i] = c; cdst[i + half_head] = c;
            sdst[i] = sn; sdst[i + half_head] = sn;
          }
          ++token;
        }
      }
    }
  }
  std::vector<float> cos_table(static_cast<std::size_t>(S) * head_dim);
  std::vector<float> sin_table(static_cast<std::size_t>(S) * head_dim);
  for (int slice = 0; slice < grid_t; ++slice) {
    for (int p = 0; p < slice_patches; ++p) {
      const std::size_t dst = (static_cast<std::size_t>(slice) * slice_patches + p) * head_dim;
      const std::size_t src = static_cast<std::size_t>(p) * head_dim;
      std::copy(cos_spatial.begin() + src, cos_spatial.begin() + src + head_dim, cos_table.begin() + dst);
      std::copy(sin_spatial.begin() + src, sin_spatial.begin() + src + head_dim, sin_table.begin() + dst);
    }
  }
  out_stats.position_embed_ms += now_ms() - t0;

  // 4. Pre-norm bidirectional vision blocks.
  t0 = now_ms();
  const int qkv_dim = 3 * H;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  std::vector<float> normed, qkv, q_head, k_head, v_head, scores, attn_concat, attn_out, tmp;
  for (int li = 0; li < depth; ++li) {
    const Impl::Block &w = s.blocks[static_cast<std::size_t>(li)];
    normed = layer_norm(hidden.data(), S, H, w.norm1_w.data(), w.norm1_b.data(), 1e-6f);
    linear_forward(normed.data(), w.qkv_w.data(), w.qkv_b.data(), S, H, qkv_dim, qkv);
    q_head.assign(static_cast<std::size_t>(heads) * S * head_dim, 0.0f);
    k_head.assign(q_head.size(), 0.0f);
    v_head.assign(q_head.size(), 0.0f);
    for (int t = 0; t < S; ++t) {
      const float *row = qkv.data() + static_cast<std::size_t>(t) * qkv_dim;
      const float *c = cos_table.data() + static_cast<std::size_t>(t) * head_dim;
      const float *sn = sin_table.data() + static_cast<std::size_t>(t) * head_dim;
      for (int h = 0; h < heads; ++h) {
        float *qd = q_head.data() + (static_cast<std::size_t>(h) * S + t) * head_dim;
        float *kd = k_head.data() + (static_cast<std::size_t>(h) * S + t) * head_dim;
        float *vd = v_head.data() + (static_cast<std::size_t>(h) * S + t) * head_dim;
        const float *qs = row + h * head_dim;
        const float *ks = row + H + h * head_dim;
        const float *vs = row + 2 * H + h * head_dim;
        for (int d = 0; d < head_dim; ++d) {
          const float rot_q = d < half_head ? qs[d + half_head] : qs[d - half_head];
          const float rot_k = d < half_head ? ks[d + half_head] : ks[d - half_head];
          const float rot_sign = d < half_head ? -1.0f : 1.0f;
          qd[d] = qs[d] * c[d] + rot_sign * rot_q * sn[d];
          kd[d] = ks[d] * c[d] + rot_sign * rot_k * sn[d];
          vd[d] = vs[d];
        }
      }
    }
    attn_concat.assign(static_cast<std::size_t>(S) * H, 0.0f);
    constexpr int kQueryTile = 256;
    for (int slice = 0; slice < grid_t; ++slice) {
      const int s0 = slice * slice_patches;
      for (int h = 0; h < heads; ++h) {
        const float *qh = q_head.data() + (static_cast<std::size_t>(h) * S + s0) * head_dim;
        const float *kh = k_head.data() + (static_cast<std::size_t>(h) * S + s0) * head_dim;
        const float *vh = v_head.data() + (static_cast<std::size_t>(h) * S + s0) * head_dim;
        for (int q0 = 0; q0 < slice_patches; q0 += kQueryTile) {
          const int qn = std::min(kQueryTile, slice_patches - q0);
          scores.assign(static_cast<std::size_t>(qn) * slice_patches, 0.0f);
          cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, qn, slice_patches, head_dim, attn_scale,
                      qh + static_cast<std::size_t>(q0) * head_dim, head_dim, kh, head_dim, 0.0f,
                      scores.data(), slice_patches);
          for (int r = 0; r < qn; ++r) {
            float *row = scores.data() + static_cast<std::size_t>(r) * slice_patches;
            float max_value = row[0];
            for (int j = 1; j < slice_patches; ++j) max_value = std::max(max_value, row[j]);
            double sum = 0.0;
            for (int j = 0; j < slice_patches; ++j) {
              const float e = std::exp(row[j] - max_value);
              row[j] = e;
              sum += e;
            }
            const float inv = static_cast<float>(1.0 / sum);
            for (int j = 0; j < slice_patches; ++j) row[j] *= inv;
          }
          cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, qn, head_dim, slice_patches, 1.0f,
                      scores.data(), slice_patches, vh, head_dim, 0.0f,
                      attn_concat.data() + static_cast<std::size_t>(s0 + q0) * H +
                          static_cast<std::size_t>(h) * head_dim,
                      H);
        }
      }
    }
    linear_forward(attn_concat.data(), w.proj_w.data(), w.proj_b.data(), S, H, H, attn_out);
    for (std::size_t i = 0; i < hidden.size(); ++i) hidden[i] += attn_out[i];
    normed = layer_norm(hidden.data(), S, H, w.norm2_w.data(), w.norm2_b.data(), 1e-6f);
    linear_forward(normed.data(), w.fc1_w.data(), w.fc1_b.data(), S, H, I, tmp);
    for (float &value : tmp) value = gelu_tanh(value);
    linear_forward(tmp.data(), w.fc2_w.data(), w.fc2_b.data(), S, I, H, attn_out);
    for (std::size_t i = 0; i < hidden.size(); ++i) hidden[i] += attn_out[i];
  }
  out_stats.blocks_ms = now_ms() - t0;

  // 5. Spatial merger/projector: per-patch LayerNorm(H), merge_unit concat
  // to merged_dim, linear merged_dim->merged_dim + erf GELU, linear merged_dim->O.
  t0 = now_ms();
  const std::vector<float> normed_merge =
      layer_norm(hidden.data(), S, H, s.merger_norm_w.data(), s.merger_norm_b.data(), 1e-6f);
  std::vector<float> merged(static_cast<std::size_t>(N) * merged_dim);
  for (int blk = 0; blk < N; ++blk) {
    for (int p = 0; p < merge_unit; ++p) {
      const float *src = normed_merge.data() + (static_cast<std::size_t>(blk) * merge_unit + p) * H;
      std::copy(src, src + H, merged.data() + static_cast<std::size_t>(blk) * merged_dim + p * H);
    }
  }
  std::vector<float> projected;
  linear_forward(merged.data(), s.merger_fc1_w.data(), s.merger_fc1_b.data(), N, merged_dim, merged_dim, tmp);
  for (float &value : tmp) value = gelu_erf(value);
  linear_forward(tmp.data(), s.merger_fc2_w.data(), s.merger_fc2_b.data(), N, merged_dim, O, projected);
  out_stats.merger_ms = now_ms() - t0;
  out_stats.forward_ms = now_ms() - total_start;
  out_stats.total_ms = out_stats.forward_ms;
  if (!all_finite(projected)) return fail("vision tower produced a non-finite projected embedding");
  *out = std::move(projected);
  if (stats) *stats = out_stats;
  return true;
}

bool WemmVisionTower::project(const WemmImagePreprocessInfo &prepared, std::vector<float> *image_embeds,
                              WemmVisionStats *stats, std::string *error) const {
  if (prepared.grid_t != 1) {
    if (error) *error = "single-image vision projection requires image_grid_thw[0] == 1";
    return false;
  }
  return project_grid(prepared.grid_t, prepared.grid_h, prepared.grid_w, prepared.patches,
                      prepared.merged_tokens, prepared.pixel_values, image_embeds, stats, error);
}

bool WemmVisionTower::project(const WemmVideoPreprocessInfo &prepared, std::vector<float> *video_embeds,
                              WemmVisionStats *stats, std::string *error) const {
  return project_grid(prepared.grid_t, prepared.grid_h, prepared.grid_w, prepared.patches,
                      prepared.merged_tokens, prepared.pixel_values, video_embeds, stats, error);
}

bool WemmVisionTower::encode_image(const DecodedImage &image, std::vector<float> *image_embeds,
                                   WemmImagePreprocessInfo *preprocess_info, WemmVisionStats *stats,
                                   std::string *preprocess_error, std::string *error) const {
  const double start = now_ms();
  WemmImagePreprocessInfo prepared;
  if (!prepare_wemm_vision_inputs(image, &prepared, preprocess_error)) return false;
  const double prep_ms = now_ms() - start;
  WemmVisionStats local;
  if (!project(prepared, image_embeds, &local, error)) return false;
  local.preprocess_ms = prep_ms;
  local.forward_ms = local.total_ms;
  local.total_ms = local.forward_ms + prep_ms;
  if (stats) *stats = local;
  if (preprocess_info) *preprocess_info = std::move(prepared);
  return true;
}

}  // namespace ghostane
