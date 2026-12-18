#pragma once

#include <cstddef>
#include <cstdint>
#include <cmath>
#include <vector>

namespace ghostane {

// BF16 <-> FP32 conversions (round-to-nearest-even), matching PyTorch's
// float -> bfloat16 cast used by the official bf16_prefix pooling protocol.
std::uint16_t float_to_bf16(float value);
float bf16_to_float(std::uint16_t bits);

// Elementwise helpers.
inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float silu(float x) { return x * sigmoid(x); }
float softplus(float x);

// RMSNorm for rows x cols.
//   plus_one_weight=true  : Qwen3_5RMSNorm, y = x * rsqrt(mean(x^2)+eps) * (1 + weight)
//   plus_one_weight=false : Qwen3_5RMSNormGated, y = x * rsqrt(mean(x^2)+eps) * weight
void rmsnorm_rows(const float *x, const float *weight, int rows, int cols, float eps,
                  bool plus_one_weight, std::vector<float> &out);

// FLA-style l2norm: x * rsqrt(sum(x^2) + eps) per row (or per head when rows/cols are heads).
void l2norm_rows(const float *x, int rows, int cols, float eps, std::vector<float> &out);

// bf16_prefix pooling: take first output_dimension values, round to bf16, slice
// to `dimension` (0 means native output_dimension), normalize in bf16 precision
// (norm computed from bf16 values, division result rounded to bf16), return as
// float32 values that are exactly bf16-representable.
std::vector<float> mrl_prefix_pool(const float *hidden, int hidden_size, int output_dimension,
                                   int dimension);

bool all_finite(const std::vector<float> &values);
bool all_finite(const float *values, std::size_t count);

// Row-major GEMM wrapper over Accelerate: Y[M,N] = X[M,K] * W[N,K]^T (+ optional bias).
void linear_forward(const float *x, const float *w, const float *bias, int m, int k, int n,
                    std::vector<float> &out);

}  // namespace ghostane
