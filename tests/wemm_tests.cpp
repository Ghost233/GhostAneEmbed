// Unit tests for WeMM numerical building blocks (T20).
//
// These verify the tensor helpers (bf16 decoding/rounding, RMSNorm, L2 norm,
// bf16_prefix MRL pooling), the GDN FP32 recurrence, and causal full attention
// against hand-computable values.

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>

#include "wemm_attention.h"
#include "wemm_gdn.h"
#include "wemm_tensor.h"

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool condition, const std::string &what) {
  ++g_checks;
  if (condition) {
    std::printf("ok   %s\n", what.c_str());
  } else {
    ++g_failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}

bool near(float a, float b, float eps = 1e-5f) { return std::fabs(a - b) <= eps; }

void test_bf16() {
  std::printf("\n[bf16]\n");
  check(ghostane::bf16_to_float(0x3f80) == 1.0f, "0x3f80 -> 1.0");
  check(ghostane::bf16_to_float(0xbf80) == -1.0f, "0xbf80 -> -1.0");
  check(ghostane::bf16_to_float(0x3f00) == 0.5f, "0x3f00 -> 0.5");
  check(ghostane::bf16_to_float(0x4000) == 2.0f, "0x4000 -> 2.0");
  check(ghostane::bf16_to_float(0x0000) == 0.0f, "0x0000 -> 0.0");
  // Round to nearest even: 1.0 + 2^-8 (exact tie between 1.0 and 1.0+2^-7) rounds to even 1.0.
  const float tie_even = 1.0f + 0.00390625f;
  check(ghostane::float_to_bf16(tie_even) == 0x3f80, "tie rounds to even (1.0)");
  const float above_tie = 1.0f + 0.00390625f + 0.0000001f;
  check(ghostane::float_to_bf16(above_tie) == 0x3f81, "above tie rounds up");
  // bf16(0.1f) = 0.10009765625
  check(near(ghostane::bf16_to_float(ghostane::float_to_bf16(0.1f)), 0.10009765625f, 1e-7f),
        "0.1f rounds to nearest bf16");
  check(std::isnan(ghostane::bf16_to_float(ghostane::float_to_bf16(std::nanf("")))), "NaN stays NaN");
  check(ghostane::float_to_bf16(INFINITY) == 0x7f80, "inf encodes as bf16 inf");
}

void test_rmsnorm_l2norm() {
  std::printf("\n[rmsnorm and l2norm]\n");
  // Qwen3_5RMSNorm: (1 + weight) scaling, eps 1e-6.
  const std::vector<float> x = {3.0f, 4.0f};
  const std::vector<float> w = {0.0f, 1.0f};  // scale = [1, 2]
  std::vector<float> out;
  ghostane::rmsnorm_rows(x.data(), w.data(), 1, 2, 1e-6f, true, out);
  const float inv = 1.0f / std::sqrt((9.0f + 16.0f) / 2.0f + 1e-6f);
  check(near(out[0], 3.0f * inv) && near(out[1], 4.0f * inv * 2.0f), "rmsnorm applies (1+weight)");
  const std::vector<float> w_plain = {1.0f, 2.0f};
  ghostane::rmsnorm_rows(x.data(), w_plain.data(), 1, 2, 1e-6f, false, out);
  check(near(out[0], 3.0f * inv) && near(out[1], 8.0f * inv), "rmsnorm can use plain weight (no +1)");

  // l2norm with eps=1e-6 (FLA style): x * rsqrt(sum(x^2) + eps)
  const std::vector<float> z = {3.0f, 4.0f};
  ghostane::l2norm_rows(z.data(), 1, 2, 1e-6f, out);
  const float r = 1.0f / std::sqrt(25.0f + 1e-6f);
  check(near(out[0], 3.0f * r) && near(out[1], 4.0f * r), "l2norm uses rsqrt(sum + eps)");
  const std::vector<float> zero = {0.0f, 0.0f};
  ghostane::l2norm_rows(zero.data(), 1, 2, 1e-6f, out);
  check(out[0] == 0.0f && out[1] == 0.0f, "l2norm of zero is finite zero");
}

void test_activations() {
  std::printf("\n[activations]\n");
  check(near(ghostane::sigmoid(0.0f), 0.5f), "sigmoid(0) = 0.5");
  check(near(ghostane::sigmoid(100.0f), 1.0f, 1e-6f), "sigmoid saturates");
  check(near(ghostane::silu(2.0f), 2.0f * ghostane::sigmoid(2.0f)), "silu(x) = x*sigmoid(x)");
  check(near(ghostane::softplus(0.0f), std::log(2.0f)), "softplus(0) = ln 2");
  check(near(ghostane::softplus(30.0f), 30.0f, 1e-5f), "softplus large is linear");
  check(near(ghostane::softplus(-30.0f), 0.0f, 1e-6f), "softplus very negative is 0");
}

void test_mrl_prefix_pool() {
  std::printf("\n[bf16_prefix MRL pooling]\n");
  // Native hidden 8, output_dimension 4, MRL dims 2 and 4.
  // hidden[:4] = [3, 4, 0, 0]; bf16 prefix of length 2 = [3, 4] -> normalize in bf16.
  std::vector<float> hidden(8, 0.0f);
  hidden[0] = 3.0f;
  hidden[1] = 4.0f;
  hidden[4] = 100.0f;  // beyond output_dimension, must be ignored
  const std::vector<float> d2 = ghostane::mrl_prefix_pool(hidden.data(), 8, 4, 2);
  check(d2.size() == 2, "dim 2 has length 2");
  check(near(d2[0], 0.6f, 2e-3f) && near(d2[1], 0.8f, 2e-3f), "prefix of 2 normalized from first 2 dims only");
  const std::vector<float> d4 = ghostane::mrl_prefix_pool(hidden.data(), 8, 4, 4);
  check(d4.size() == 4, "dim 4 has length 4");
  check(near(d4[0], 0.6f, 2e-3f) && near(d4[1], 0.8f, 2e-3f) && d4[2] == 0.0f && d4[3] == 0.0f,
        "dim 4 uses first 4 dims of the bf16 prefix");
  // Output must be exactly representable in bf16 (low 16 bits of float zero).
  bool bf16_exact = true;
  for (float v : d4) {
    const std::uint32_t bits = *reinterpret_cast<const std::uint32_t *>(&v);
    if ((bits & 0xffffu) != 0) bf16_exact = false;
  }
  check(bf16_exact, "pooled values are bf16-representable");
  // Native dimension = output_dimension when dimension omitted.
  const std::vector<float> native = ghostane::mrl_prefix_pool(hidden.data(), 8, 4, 0);
  check(native.size() == 4, "native pooling uses output_dimension");
  // bf16 truncation happens before normalization: 1.0 + 2^-8 rounds to 1.0, not 1.0039.
  std::vector<float> h2 = {1.0f + 0.00390625f, 0.0f, 0.0f, 0.0f};
  const std::vector<float> v2 = ghostane::mrl_prefix_pool(h2.data(), 4, 4, 2);
  check(v2[0] == 1.0f && v2[1] == 0.0f, "bf16 rounding precedes normalization");
  // Non-finite input is detected.
  std::vector<float> bad = {INFINITY, 0.0f, 0.0f, 0.0f};
  check(!ghostane::all_finite(bad), "all_finite rejects infinity");
  check(ghostane::all_finite(hidden), "all_finite accepts finite values");
  // Zero vector must stay finite zero (eps protects the denominator).
  std::vector<float> zeros(4, 0.0f);
  const std::vector<float> zout = ghostane::mrl_prefix_pool(zeros.data(), 4, 4, 2);
  check(zout[0] == 0.0f && zout[1] == 0.0f, "zero hidden pools to finite zero");
}

void test_gated_delta_recurrence() {
  std::printf("\n[GDN FP32 recurrence]\n");
  // One head, key_dim=2, value_dim=2, two steps.
  // Step 0: q=[1,0], k=[1,0], v=[1,2], g=0, beta=1.
  //   l2norm(q)=[1,0], l2norm(k)=[1,0], scale=1/sqrt(2)
  //   S = 0*exp(0) + k outer delta, delta=(v-0)*1=[1,2]
  //   out0 = (S*q^T) = [1,2]*1/sqrt(2)
  // Step 1: q=[0,1], k=[0,1], v=[3,4], g=-ln2 (decay 0.5), beta=0.5.
  //   S before update = 0.5*S0 = [[0.5,1],[0,0]]
  //   kv_mem = S^T k = [0, 0] (row 1 of S is zero)
  //   delta = (v - 0)*0.5 = [1.5,2]
  //   S += k outer delta => row1 = [1.5,2], row0 stays [0.5,1]
  //   out1 = S^T q = [1.5,2] * 1/sqrt(2)
  const int heads = 1, kd = 2, vd = 2;
  std::vector<float> q = {1, 0, 0, 1};
  std::vector<float> k = {1, 0, 0, 1};
  std::vector<float> v = {1, 2, 3, 4};
  std::vector<float> g = {0.0f, -std::log(2.0f)};
  std::vector<float> beta = {1.0f, 0.5f};
  std::vector<float> out;
  ghostane::gated_delta_recurrence(q.data(), k.data(), v.data(), g.data(), beta.data(), 2, heads, kd, vd, out);
  const float s = 1.0f / std::sqrt(2.0f);
  check(out.size() == 4, "recurrence output shape");
  check(near(out[0], 1.0f * s) && near(out[1], 2.0f * s), "step 0 matches hand calculation");
  check(near(out[2], 1.5f * s) && near(out[3], 2.0f * s), "step 1 matches hand calculation");
  // (The strong-decay case below uses beta=1 and must reflect only the current write.)
  // beta=0 means no write: output stays zero.
  std::vector<float> beta0 = {0.0f, 0.0f};
  ghostane::gated_delta_recurrence(q.data(), k.data(), v.data(), g.data(), beta0.data(), 2, heads, kd, vd, out);
  check(out[0] == 0.0f && out[2] == 0.0f, "beta=0 leaves state zero");
  // g very negative decays state to zero.
  std::vector<float> gdecay = {-1000.0f, -1000.0f};
  std::vector<float> beta1 = {1.0f, 1.0f};
  ghostane::gated_delta_recurrence(q.data(), k.data(), v.data(), gdecay.data(), beta1.data(), 2, heads, kd, vd, out);
  check(near(out[2], 3.0f * s, 1e-4f) && near(out[3], 4.0f * s, 1e-4f), "strong decay forgets prior state (only current write remains)");
}

void test_causal_conv() {
  std::printf("\n[causal conv1d + silu]\n");
  // channels=1, kernel=3, weight=[1,2,3] (oldest->newest), input x=[1,2,3,4].
  // Padding 2 on left with zeros:
  // t=0: 0*1+0*2+1*3=3 -> silu(3)
  // t=1: 0*1+1*2+2*3=8 -> silu(8)
  // t=2: 1*1+2*2+3*3=14 -> silu(14)
  // t=3: 2*1+3*2+4*3=20 -> silu(20)
  const std::vector<float> x = {1, 2, 3, 4};
  const std::vector<float> w = {1, 2, 3};
  std::vector<float> out;
  ghostane::causal_conv1d_silu(x.data(), w.data(), 4, 1, 3, out);
  check(out.size() == 4, "conv output shape");
  check(near(out[0], ghostane::silu(3.0f)), "t=0 conv");
  check(near(out[1], ghostane::silu(8.0f)), "t=1 conv");
  check(near(out[2], ghostane::silu(14.0f)), "t=2 conv");
  check(near(out[3], ghostane::silu(20.0f)), "t=3 conv");
}

void test_full_attention() {
  std::printf("\n[causal full attention with output gate]\n");
  // 1 head, head_dim=2, length=2, scale=1.
  // q0=[1,0], k0=[1,0], v0=[1,2]; q1=[0,1], k1=[0,1], v1=[3,4].
  // Causal: row0 attends only to 0 -> out0 = v0 = [1,2].
  // row1 scores = [q1.k0, q1.k1] = [0,1]; softmax=[1/(1+e), e/(1+e)]; out1 = p0*v0 + p1*v1.
  const int L = 2, heads = 1, head_dim = 2;
  std::vector<float> q = {1, 0, 0, 1};
  std::vector<float> k = {1, 0, 0, 1};
  std::vector<float> v = {1, 2, 3, 4};
  std::vector<float> gate = {0, 0, 0, 0};  // sigmoid(0)=0.5
  std::vector<float> out;
  ghostane::full_attention_gated(q.data(), k.data(), v.data(), gate.data(), L, heads, 1, head_dim, 1.0f, out);
  check(out.size() == 4, "attention output shape");
  check(near(out[0], 0.5f) && near(out[1], 1.0f), "row0 attends causally to token 0 and is gated");
  const float e = std::exp(1.0f);
  const float p0 = 1.0f / (1.0f + e), p1 = e / (1.0f + e);
  check(near(out[2], (p0 * 1.0f + p1 * 3.0f) * 0.5f) && near(out[3], (p0 * 2.0f + p1 * 4.0f) * 0.5f),
        "row1 mixes values with causal softmax and gate");
  // GQA: 2 query heads sharing 1 KV head.
  std::vector<float> q2 = {1, 0, 0, 1, 0, 1, 1, 0};
  std::vector<float> gate2(8, 0.0f);
  ghostane::full_attention_gated(q2.data(), k.data(), v.data(), gate2.data(), L, 2, 1, 2, 1.0f, out);
  check(out.size() == 8, "GQA output shape");
  check(near(out[0], 0.5f) && near(out[1], 1.0f), "GQA head 0 row0");
}

void test_stateful_causal_conv() {
  std::printf("\n[stateful causal conv1d + silu]\n");
  const int channels = 3, kernel = 4, length = 13;
  std::vector<float> x(static_cast<std::size_t>(length) * channels);
  std::vector<float> w(static_cast<std::size_t>(channels) * kernel);
  for (int t = 0; t < length; ++t)
    for (int c = 0; c < channels; ++c) x[t * channels + c] = 0.17f * (t + 1) - 0.09f * c;
  for (int c = 0; c < channels; ++c)
    for (int k = 0; k < kernel; ++k) w[c * kernel + k] = 0.11f + 0.07f * c - 0.03f * k;
  std::vector<float> reference;
  ghostane::causal_conv1d_silu(x.data(), w.data(), length, channels, kernel, reference);
  const int chunks[] = {1, 2, 5, 5};
  std::vector<float> state(static_cast<std::size_t>(channels) * (kernel - 1), 0.0f);
  std::vector<float> chunked;
  int offset = 0;
  for (const int chunk : chunks) {
    std::vector<float> out;
    ghostane::causal_conv1d_silu_stateful(x.data() + static_cast<std::size_t>(offset) * channels,
                                          w.data(), chunk, channels, kernel, state.data(), out);
    chunked.insert(chunked.end(), out.begin(), out.end());
    offset += chunk;
  }
  check(offset == length && chunked.size() == reference.size(), "chunked conv shape matches full sequence");
  bool all_close = chunked.size() == reference.size();
  for (std::size_t i = 0; i < std::min(chunked.size(), reference.size()); ++i) {
    if (!near(chunked[i], reference[i], 1e-6f)) all_close = false;
  }
  check(all_close, "chunked conv outputs match full-sequence conv+silu");
  bool history_ok = true;
  for (int c = 0; c < channels; ++c) {
    for (int r = 0; r < kernel - 1; ++r) {
      const int t = length - (kernel - 1) + r;
      if (!near(state[c * (kernel - 1) + r], x[t * channels + c], 1e-7f)) history_ok = false;
    }
  }
  check(history_ok, "conv state retains the last kernel-1 raw projected inputs per channel");
  std::fill(state.begin(), state.end(), 0.0f);
  std::vector<float> repeated;
  offset = 0;
  for (const int chunk : chunks) {
    std::vector<float> out;
    ghostane::causal_conv1d_silu_stateful(x.data() + static_cast<std::size_t>(offset) * channels,
                                          w.data(), chunk, channels, kernel, state.data(), out);
    repeated.insert(repeated.end(), out.begin(), out.end());
    offset += chunk;
  }
  check(repeated == chunked, "zeroed conv state reproduces the first request exactly");
}

void test_stateful_gdn_recurrence() {
  std::printf("\n[stateful GDN recurrence]\n");
  const int heads = 2, kd = 3, vd = 2, length = 9;
  std::vector<float> q(static_cast<std::size_t>(length) * heads * kd);
  std::vector<float> k(q.size()), v(static_cast<std::size_t>(length) * heads * vd);
  std::vector<float> g(static_cast<std::size_t>(length) * heads);
  std::vector<float> beta(g.size());
  for (int t = 0; t < length; ++t) {
    for (int h = 0; h < heads; ++h) {
      for (int d = 0; d < kd; ++d) {
        const int idx = (t * heads + h) * kd + d;
        q[idx] = 0.3f * std::sin(0.7f * (t + 1) + 1.1f * (d + 1) + h);
        k[idx] = 0.4f * std::cos(0.5f * (t + 1) + 0.8f * (d + 2) - h);
      }
      for (int d = 0; d < vd; ++d) {
        v[(t * heads + h) * vd + d] = 0.6f * std::sin(0.4f * (t + 2) + 0.9f * (d + 1) - 0.3f * h);
      }
      g[t * heads + h] = -0.15f - 0.03f * ((t + h) % 4);
      beta[t * heads + h] = 0.2f + 0.05f * ((t * 2 + h) % 5);
    }
  }
  std::vector<float> reference;
  ghostane::gated_delta_recurrence(q.data(), k.data(), v.data(), g.data(), beta.data(), length,
                                     heads, kd, vd, reference);
  const std::size_t state_size = static_cast<std::size_t>(heads) * kd * vd;
  std::vector<float> state(state_size, 0.0f);
  const int chunks[] = {1, 2, 4, 2};
  std::vector<float> chunked;
  int offset = 0;
  for (const int chunk : chunks) {
    std::vector<float> out;
    const std::size_t off = static_cast<std::size_t>(offset) * heads;
    ghostane::gated_delta_recurrence_stateful(
        q.data() + off * kd, k.data() + off * kd, v.data() + off * vd,
        g.data() + off, beta.data() + off, chunk, heads, kd, vd, state.data(), out);
    chunked.insert(chunked.end(), out.begin(), out.end());
    offset += chunk;
  }
  bool all_close = chunked.size() == reference.size() && offset == length;
  for (std::size_t i = 0; i < std::min(chunked.size(), reference.size()); ++i) {
    if (!near(chunked[i], reference[i], 1e-5f)) all_close = false;
  }
  check(all_close, "chunked GDN outputs match the carried FP32 recurrence state");
  check(ghostane::all_finite(state) && !(state == std::vector<float>(state_size, 0.0f)),
        "recurrence state matrix is finite and updated across chunks");
  std::fill(state.begin(), state.end(), 0.0f);
  std::vector<float> repeated;
  offset = 0;
  for (const int chunk : chunks) {
    std::vector<float> out;
    const std::size_t off = static_cast<std::size_t>(offset) * heads;
    ghostane::gated_delta_recurrence_stateful(
        q.data() + off * kd, k.data() + off * kd, v.data() + off * vd,
        g.data() + off, beta.data() + off, chunk, heads, kd, vd, state.data(), out);
    repeated.insert(repeated.end(), out.begin(), out.end());
    offset += chunk;
  }
  check(repeated == chunked, "zeroed recurrence state reproduces the first request exactly");
}

void test_full_attention_cache() {
  std::printf("\n[stateful full attention cache]\n");
  const int L = 7, qheads = 4, kvheads = 2, D = 3;
  const int qs = qheads * D, ks = kvheads * D;
  std::vector<float> q(static_cast<std::size_t>(L) * qs), k(static_cast<std::size_t>(L) * ks);
  std::vector<float> v(k.size()), gate(static_cast<std::size_t>(L) * qs);
  for (int t = 0; t < L; ++t) {
    for (int h = 0; h < qheads; ++h)
      for (int d = 0; d < D; ++d) {
        q[t * qs + h * D + d] = 0.5f * std::sin(0.3f * (t + 1) + 0.7f * d + 0.2f * h);
        gate[t * qs + h * D + d] = 0.25f * std::cos(0.4f * t + 0.8f * d - h);
      }
    for (int kh = 0; kh < kvheads; ++kh)
      for (int d = 0; d < D; ++d) {
        k[t * ks + kh * D + d] = 0.4f * std::cos(0.2f * (t + 2) + 0.9f * d - 0.3f * kh);
        v[t * ks + kh * D + d] = 0.6f * std::sin(0.5f * (t + 1) + 0.4f * d + 0.8f * kh);
      }
  }
  std::vector<float> reference;
  ghostane::full_attention_gated(q.data(), k.data(), v.data(), gate.data(), L, qheads, kvheads, D,
                                  0.73f, reference);
  const int chunks[] = {1, 2, 1, 3};
  const int capacity = L;
  std::vector<float> key_cache(static_cast<std::size_t>(kvheads) * D * capacity, 0.0f);
  std::vector<float> value_cache(static_cast<std::size_t>(kvheads) * capacity * D, 0.0f);
  std::vector<float> chunked;
  int offset = 0;
  for (const int chunk : chunks) {
    std::vector<float> out;
    ghostane::full_attention_gated_cache(
        q.data() + static_cast<std::size_t>(offset) * qs,
        k.data() + static_cast<std::size_t>(offset) * ks,
        v.data() + static_cast<std::size_t>(offset) * ks,
        gate.data() + static_cast<std::size_t>(offset) * qs, chunk, qheads, kvheads, D, 0.73f,
        offset, capacity, key_cache.data(), value_cache.data(), out);
    chunked.insert(chunked.end(), out.begin(), out.end());
    offset += chunk;
  }
  bool all_close = chunked.size() == reference.size() && offset == L;
  for (std::size_t i = 0; i < std::min(chunked.size(), reference.size()); ++i) {
    if (!near(chunked[i], reference[i], 2e-5f)) all_close = false;
  }
  check(all_close, "chunked GQA attention with KV cache matches full causal attention");
  std::fill(key_cache.begin(), key_cache.end(), 0.0f);
  std::fill(value_cache.begin(), value_cache.end(), 0.0f);
  std::vector<float> repeated;
  offset = 0;
  for (const int chunk : chunks) {
    std::vector<float> out;
    ghostane::full_attention_gated_cache(
        q.data() + static_cast<std::size_t>(offset) * qs,
        k.data() + static_cast<std::size_t>(offset) * ks,
        v.data() + static_cast<std::size_t>(offset) * ks,
        gate.data() + static_cast<std::size_t>(offset) * qs, chunk, qheads, kvheads, D, 0.73f,
        offset, capacity, key_cache.data(), value_cache.data(), out);
    repeated.insert(repeated.end(), out.begin(), out.end());
    offset += chunk;
  }
  check(repeated == chunked, "cleared KV cache reproduces the first request exactly");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_bf16();
  test_rmsnorm_l2norm();
  test_activations();
  test_mrl_prefix_pool();
  test_gated_delta_recurrence();
  test_causal_conv();
  test_full_attention();
  test_stateful_causal_conv();
  test_stateful_gdn_recurrence();
  test_full_attention_cache();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
