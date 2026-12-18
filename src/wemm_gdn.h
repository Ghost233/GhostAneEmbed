#pragma once

#include <vector>

namespace ghostane {

// Depthwise causal conv1d with left zero-padding (kernel_size - 1), followed by
// SiLU. x is [length, channels] row-major; weight is [channels, kernel_size]
// row-major (oldest tap first, matching PyTorch Conv1d weights). Output is
// [length, channels].
void causal_conv1d_silu(const float *x, const float *weight, int length, int channels,
                        int kernel_size, std::vector<float> &out);

// Stateful chunked variant of causal_conv1d_silu. conv_state is
// [channels, kernel_size - 1] FP32 holding the most recent raw (pre-conv) inputs
// per channel, oldest first, and is updated in place after this chunk. A fresh
// sequence starts from an all-zero state; resetting it reproduces the full
// causal_conv1d_silu output over the concatenated chunks.
void causal_conv1d_silu_stateful(const float *x, const float *weight, int length, int channels,
                                 int kernel_size, float *conv_state, std::vector<float> &out);

// Gated DeltaNet FP32 recurrence over a single sequence.
//   q, k: [length, heads, key_dim]   (l2-normalized internally with eps=1e-6, q scaled by 1/sqrt(key_dim))
//   v:    [length, heads, value_dim]
//   g:    [length, heads]  log decay per step (state multiplied by exp(g))
//   beta: [length, heads]  write gate
// State is [heads, key_dim, value_dim] FP32, zero-initialized. Output is
// [length, heads, value_dim] row-major.
void gated_delta_recurrence(const float *q, const float *k, const float *v, const float *g,
                            const float *beta, int length, int heads, int key_dim, int value_dim,
                            std::vector<float> &out);

// Stateful variant carrying an FP32 [heads, key_dim, value_dim] recurrent
// state matrix in place across chunks. It must be zero-initialized for a new
// sequence; resetting it reproduces the single-sequence recurrence output.
void gated_delta_recurrence_stateful(const float *q, const float *k, const float *v, const float *g,
                                     const float *beta, int length, int heads, int key_dim,
                                     int value_dim, float *recurrent_state, std::vector<float> &out);

}  // namespace ghostane
