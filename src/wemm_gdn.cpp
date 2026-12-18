#include "wemm_gdn.h"

#include <cmath>
#include <vector>

#include "wemm_tensor.h"

namespace ghostane {

void causal_conv1d_silu(const float *x, const float *weight, int length, int channels,
                        int kernel_size, std::vector<float> &out) {
  out.resize(static_cast<std::size_t>(length) * channels);
  for (int c = 0; c < channels; ++c) {
    const float *w = weight + static_cast<std::size_t>(c) * kernel_size;
    for (int t = 0; t < length; ++t) {
      float acc = 0.0f;
      for (int tap = 0; tap < kernel_size; ++tap) {
        const int src = t - (kernel_size - 1) + tap;
        const float value = src >= 0 ? x[static_cast<std::size_t>(src) * channels + c] : 0.0f;
        acc += value * w[tap];
      }
      out[static_cast<std::size_t>(t) * channels + c] = silu(acc);
    }
  }
}

void gated_delta_recurrence(const float *q, const float *k, const float *v, const float *g,
                            const float *beta, int length, int heads, int key_dim, int value_dim,
                            std::vector<float> &out) {
  const std::size_t state_size = static_cast<std::size_t>(heads) * key_dim * value_dim;
  std::vector<float> state(state_size, 0.0f);
  out.assign(static_cast<std::size_t>(length) * heads * value_dim, 0.0f);
  std::vector<float> qn(static_cast<std::size_t>(heads) * key_dim);
  std::vector<float> kn(static_cast<std::size_t>(heads) * key_dim);
  std::vector<float> kv(static_cast<std::size_t>(heads) * value_dim);
  std::vector<float> delta(static_cast<std::size_t>(heads) * value_dim);
  const float scale = 1.0f / std::sqrt(static_cast<float>(key_dim));

  for (int t = 0; t < length; ++t) {
    const float *qt = q + static_cast<std::size_t>(t) * heads * key_dim;
    const float *kt = k + static_cast<std::size_t>(t) * heads * key_dim;
    const float *vt = v + static_cast<std::size_t>(t) * heads * value_dim;
    l2norm_rows(qt, heads, key_dim, 1e-6f, qn);
    l2norm_rows(kt, heads, key_dim, 1e-6f, kn);
    for (int h = 0; h < heads; ++h) {
      const float decay = std::exp(g[t * heads + h]);
      const float bt = beta[t * heads + h];
      float *s = state.data() + static_cast<std::size_t>(h) * key_dim * value_dim;
      const float *qh = qn.data() + static_cast<std::size_t>(h) * key_dim;
      const float *kh = kn.data() + static_cast<std::size_t>(h) * key_dim;
      const float *vh = vt + static_cast<std::size_t>(h) * value_dim;
      float *kvh = kv.data() + static_cast<std::size_t>(h) * value_dim;
      float *dh = delta.data() + static_cast<std::size_t>(h) * value_dim;
      // Decay state and compute kv_mem = sum_k S[k, :] * k[k].
      for (std::size_t i = 0; i < static_cast<std::size_t>(value_dim); ++i) kvh[i] = 0.0f;
      for (int kk = 0; kk < key_dim; ++kk) {
        const float kf = kh[kk];
        float *row = s + static_cast<std::size_t>(kk) * value_dim;
        for (int i = 0; i < value_dim; ++i) {
          const float decayed = row[i] * decay;
          row[i] = decayed;
          kvh[i] += decayed * kf;
        }
      }
      // delta = (v - kv_mem) * beta; state += k outer delta.
      for (int i = 0; i < value_dim; ++i) dh[i] = (vh[i] - kvh[i]) * bt;
      for (int kk = 0; kk < key_dim; ++kk) {
        const float kf = kh[kk];
        float *row = s + static_cast<std::size_t>(kk) * value_dim;
        for (int i = 0; i < value_dim; ++i) row[i] += kf * dh[i];
      }
      // Output: (state^T q) over key dim.
      float *dst = out.data() + (static_cast<std::size_t>(t) * heads + h) * value_dim;
      for (int i = 0; i < value_dim; ++i) dst[i] = 0.0f;
      for (int kk = 0; kk < key_dim; ++kk) {
        const float qs = qh[kk] * scale;
        const float *row = s + static_cast<std::size_t>(kk) * value_dim;
        for (int i = 0; i < value_dim; ++i) dst[i] += row[i] * qs;
      }
    }
  }
}

}  // namespace ghostane
