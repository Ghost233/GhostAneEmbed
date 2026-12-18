#pragma once

#include <vector>

namespace ghostane {

// Causal multi-head / grouped-query attention with an output gate:
//   out = softmax(causal(q @ k^T) * scale) @ v, then multiplied by sigmoid(gate).
// q:    [length, query_heads, head_dim]
// k,v:  [length, kv_heads, head_dim]    (kv_heads must divide query_heads)
// gate: [length, query_heads * head_dim]
// Output: [length, query_heads * head_dim]
void full_attention_gated(const float *q, const float *k, const float *v, const float *gate,
                          int length, int query_heads, int kv_heads, int head_dim, float scale,
                          std::vector<float> &out);

// Rotary position embedding with partial rotation (first `rotary_dim` dims),
// cos/sin tables of shape [length, rotary_dim] (duplicated halves, as produced
// by cat(freqs, freqs)). x is [length, heads, head_dim]; rotated in place.
void apply_partial_rope(float *x, const float *cos_table, const float *sin_table, int length,
                        int heads, int head_dim, int rotary_dim);

}  // namespace ghostane
