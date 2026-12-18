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

// Chunked causal GQA attention with append-only KV caches. The cache stores
// `cache_capacity` positions: keys are [kv_heads, head_dim, cache_capacity] and
// values are [kv_heads, cache_capacity, head_dim]. `past_length` keys are
// already present; this chunk's k/v are appended at that offset before attention.
// Queries attend causally over positions [0, past_length + length). The affine
// outputs match full_attention_gated within FP32 reduction-order tolerance.
void full_attention_gated_cache(const float *q, const float *k, const float *v, const float *gate,
                                int length, int query_heads, int kv_heads, int head_dim, float scale,
                                int past_length, int cache_capacity, float *key_cache,
                                float *value_cache, std::vector<float> &out);

// Rotary position embedding with partial rotation (first `rotary_dim` dims),
// cos/sin tables of shape [length, rotary_dim] (duplicated halves, as produced
// by cat(freqs, freqs)). x is [length, heads, head_dim]; rotated in place.
void apply_partial_rope(float *x, const float *cos_table, const float *sin_table, int length,
                        int heads, int head_dim, int rotary_dim);

}  // namespace ghostane
