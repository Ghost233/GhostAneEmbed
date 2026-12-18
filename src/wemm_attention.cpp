#include "wemm_attention.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "wemm_tensor.h"

namespace ghostane {

void full_attention_gated(const float *q, const float *k, const float *v, const float *gate,
                          int length, int query_heads, int kv_heads, int head_dim, float scale,
                          std::vector<float> &out) {
  const int group = query_heads / kv_heads;
  const std::size_t q_stride = static_cast<std::size_t>(query_heads) * head_dim;
  const std::size_t kv_stride = static_cast<std::size_t>(kv_heads) * head_dim;
  out.assign(static_cast<std::size_t>(length) * q_stride, 0.0f);
  std::vector<float> scores(static_cast<std::size_t>(length));
  for (int h = 0; h < query_heads; ++h) {
    const int kh = h / group;
    for (int t = 0; t < length; ++t) {
      const float *qt = q + static_cast<std::size_t>(t) * q_stride + static_cast<std::size_t>(h) * head_dim;
      float max_score = -std::numeric_limits<float>::infinity();
      for (int s = 0; s <= t; ++s) {
        const float *ks = k + static_cast<std::size_t>(s) * kv_stride + static_cast<std::size_t>(kh) * head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) dot += qt[d] * ks[d];
        const float score = dot * scale;
        scores[s] = score;
        if (score > max_score) max_score = score;
      }
      float denom = 0.0f;
      for (int s = 0; s <= t; ++s) {
        scores[s] = std::exp(scores[s] - max_score);
        denom += scores[s];
      }
      float *dst = out.data() + static_cast<std::size_t>(t) * q_stride + static_cast<std::size_t>(h) * head_dim;
      for (int s = 0; s <= t; ++s) {
        const float weight = scores[s] / denom;
        const float *vs = v + static_cast<std::size_t>(s) * kv_stride + static_cast<std::size_t>(kh) * head_dim;
        for (int d = 0; d < head_dim; ++d) dst[d] += weight * vs[d];
      }
      const float *gt = gate + static_cast<std::size_t>(t) * q_stride + static_cast<std::size_t>(h) * head_dim;
      for (int d = 0; d < head_dim; ++d) dst[d] *= sigmoid(gt[d]);
    }
  }
}

void apply_partial_rope(float *x, const float *cos_table, const float *sin_table, int length,
                        int heads, int head_dim, int rotary_dim) {
  const int half = rotary_dim / 2;
  for (int t = 0; t < length; ++t) {
    const float *cos_t = cos_table + static_cast<std::size_t>(t) * rotary_dim;
    const float *sin_t = sin_table + static_cast<std::size_t>(t) * rotary_dim;
    for (int h = 0; h < heads; ++h) {
      float *row = x + (static_cast<std::size_t>(t) * heads + h) * head_dim;
      // rotate_half: [-x2, x1] over the first rotary_dim dims.
      for (int d = 0; d < half; ++d) {
        const float x1 = row[d];
        const float x2 = row[d + half];
        const float r1 = x1 * cos_t[d] - x2 * sin_t[d];
        const float r2 = x2 * cos_t[d + half] + x1 * sin_t[d + half];
        row[d] = r1;
        row[d + half] = r2;
      }
    }
  }
}

}  // namespace ghostane
