#include "wemm_tensor.h"

#include <Accelerate/Accelerate.h>

#include <cmath>
#include <cstring>

namespace ghostane {

std::uint16_t float_to_bf16(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    // NaN: keep a quiet NaN payload.
    return static_cast<std::uint16_t>((bits >> 16) | 0x0040u);
  }
  const std::uint32_t lsb = (bits >> 16) & 1u;
  const std::uint32_t rounding_bias = 0x7fffu + lsb;
  bits += rounding_bias;
  return static_cast<std::uint16_t>(bits >> 16);
}

float bf16_to_float(std::uint16_t bits) {
  const std::uint32_t expanded = static_cast<std::uint32_t>(bits) << 16;
  float value = 0.0f;
  std::memcpy(&value, &expanded, sizeof(value));
  return value;
}

float softplus(float x) {
  if (x > 20.0f) return x;
  if (x < -20.0f) return std::exp(x);
  return std::log1p(std::exp(x));
}

void rmsnorm_rows(const float *x, const float *weight, int rows, int cols, float eps,
                  bool plus_one_weight, std::vector<float> &out) {
  out.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));
  for (int r = 0; r < rows; ++r) {
    const float *row = x + static_cast<std::size_t>(r) * cols;
    float *dst = out.data() + static_cast<std::size_t>(r) * cols;
    double sum = 0.0;
    for (int c = 0; c < cols; ++c) sum += static_cast<double>(row[c]) * row[c];
    const float inv = 1.0f / std::sqrt(static_cast<float>(sum / cols) + eps);
    for (int c = 0; c < cols; ++c) {
      const float scale = plus_one_weight ? (1.0f + weight[c]) : weight[c];
      dst[c] = row[c] * inv * scale;
    }
  }
}

void l2norm_rows(const float *x, int rows, int cols, float eps, std::vector<float> &out) {
  out.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));
  for (int r = 0; r < rows; ++r) {
    const float *row = x + static_cast<std::size_t>(r) * cols;
    float *dst = out.data() + static_cast<std::size_t>(r) * cols;
    double sum = 0.0;
    for (int c = 0; c < cols; ++c) sum += static_cast<double>(row[c]) * row[c];
    const float inv = 1.0f / std::sqrt(static_cast<float>(sum) + eps);
    for (int c = 0; c < cols; ++c) dst[c] = row[c] * inv;
  }
}

std::vector<float> mrl_prefix_pool(const float *hidden, int hidden_size, int output_dimension,
                                   int dimension) {
  const int native = output_dimension > 0 ? output_dimension : hidden_size;
  const int dim = dimension > 0 ? dimension : native;
  if (native <= 0 || native > hidden_size) return {};
  if (dim <= 0 || dim > native) return {};
  // bf16_prefix: truncate to output_dimension and cast to bfloat16, slice to
  // MRL dimension, normalize in bfloat16, then return float32 values.
  std::vector<float> bf(static_cast<std::size_t>(native));
  for (int i = 0; i < native; ++i) bf[i] = bf16_to_float(float_to_bf16(hidden[i]));
  double sum = 0.0;
  for (int i = 0; i < dim; ++i) sum += static_cast<double>(bf[i]) * bf[i];
  const float norm = static_cast<float>(std::sqrt(sum));
  // PyTorch F.normalize divides by max(norm, eps=1e-12).
  const float denom = norm > 1e-12f ? norm : 1e-12f;
  std::vector<float> out(static_cast<std::size_t>(dim));
  for (int i = 0; i < dim; ++i) out[i] = bf16_to_float(float_to_bf16(bf[i] / denom));
  return out;
}

bool all_finite(const float *values, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) {
    if (!std::isfinite(values[i])) return false;
  }
  return true;
}

bool all_finite(const std::vector<float> &values) { return all_finite(values.data(), values.size()); }

void linear_forward(const float *x, const float *w, const float *bias, int m, int k, int n,
                    std::vector<float> &out) {
  out.assign(static_cast<std::size_t>(m) * static_cast<std::size_t>(n), 0.0f);
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, n, k, 1.0f, x, k, w, k, 0.0f, out.data(), n);
  if (bias != nullptr) {
    for (int i = 0; i < m; ++i) {
      float *row = out.data() + static_cast<std::size_t>(i) * n;
      for (int j = 0; j < n; ++j) row[j] += bias[j];
    }
  }
}

}  // namespace ghostane
