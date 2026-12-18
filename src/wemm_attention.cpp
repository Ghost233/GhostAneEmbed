#include "wemm_attention.h"

#include <Accelerate/Accelerate.h>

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

void full_attention_gated_cache(const float *q, const float *k, const float *v, const float *gate,
                                int length, int query_heads, int kv_heads, int head_dim, float scale,
                                int past_length, int cache_capacity, float *key_cache,
                                float *value_cache, std::vector<float> &out) {
  const int group = query_heads / kv_heads;
  const int q_stride = query_heads * head_dim;
  const int kv_stride = kv_heads * head_dim;
  out.assign(static_cast<std::size_t>(length) * q_stride, 0.0f);
  if (length <= 0) return;
  // Append this chunk's keys/values into the head-major caches.
  for (int t = 0; t < length; ++t) {
    const int pos = past_length + t;
    const float *kt = k + static_cast<std::size_t>(t) * kv_stride;
    const float *vt = v + static_cast<std::size_t>(t) * kv_stride;
    for (int kh = 0; kh < kv_heads; ++kh) {
      float *key_head = key_cache + static_cast<std::size_t>(kh) * head_dim * cache_capacity;
      float *value_head = value_cache + static_cast<std::size_t>(kh) * cache_capacity * head_dim;
      for (int d = 0; d < head_dim; ++d) {
        key_head[static_cast<std::size_t>(d) * cache_capacity + pos] = kt[kh * head_dim + d];
      }
      std::copy(vt + kh * head_dim, vt + (kh + 1) * head_dim,
                value_head + static_cast<std::size_t>(pos) * head_dim);
    }
  }
  // Query tile bounds score scratch memory for long single-chunk passes.
  const int kTile = 256;
  std::vector<float> scores;
  for (int h = 0; h < query_heads; ++h) {
    const int kh = h / group;
    const float *key_head = key_cache + static_cast<std::size_t>(kh) * head_dim * cache_capacity;
    const float *value_head = value_cache + static_cast<std::size_t>(kh) * cache_capacity * head_dim;
    for (int tile_start = 0; tile_start < length; tile_start += kTile) {
      const int rows = std::min(kTile, length - tile_start);
      // Every key needed by this query tile is in [0, key_limit).
      const int key_limit = past_length + std::min(length, tile_start + rows);
      scores.resize(static_cast<std::size_t>(rows) * key_limit);
      const float *q_tile = q + static_cast<std::size_t>(tile_start) * q_stride + h * head_dim;
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, key_limit, head_dim, scale, q_tile,
                  q_stride, key_head, cache_capacity, 0.0f, scores.data(), key_limit);
      for (int r = 0; r < rows; ++r) {
        float *row = scores.data() + static_cast<std::size_t>(r) * key_limit;
        const int valid = past_length + tile_start + r + 1;  // causal keys 0..valid-1
        float max_score = -std::numeric_limits<float>::infinity();
        for (int s = 0; s < valid; ++s) max_score = std::max(max_score, row[s]);
        float denom = 0.0f;
        for (int s = 0; s < valid; ++s) {
          row[s] = std::exp(row[s] - max_score);
          denom += row[s];
        }
        const float inv = 1.0f / denom;
        for (int s = 0; s < valid; ++s) row[s] *= inv;
        for (int s = valid; s < key_limit; ++s) row[s] = 0.0f;
      }
      float *out_tile = out.data() + static_cast<std::size_t>(tile_start) * q_stride + h * head_dim;
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, head_dim, key_limit, 1.0f,
                  scores.data(), key_limit, value_head, head_dim, 0.0f, out_tile, q_stride);
    }
  }
  for (int t = 0; t < length; ++t) {
    for (int h = 0; h < query_heads; ++h) {
      float *dst = out.data() + static_cast<std::size_t>(t) * q_stride + h * head_dim;
      const float *gt = gate + static_cast<std::size_t>(t) * q_stride + h * head_dim;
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
