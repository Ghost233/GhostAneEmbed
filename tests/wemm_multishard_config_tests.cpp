// Unit tests for T46: multi-shard safetensors loading, dynamic WemmConfig
// validation, model identity / pooling / IndexSignature generalization, and
// backward compatibility with WeMM-Embedding-Omni-0.9B.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "json_dom.h"
#include "model_metadata.h"
#include "pooling.h"
#include "wemm_embedding.h"
#include "wemm_model.h"
#include "wemm_tensor.h"
#include "wemm_vision.h"
#include "wemm_weights.h"

namespace fs = std::filesystem;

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

std::uint16_t float_to_bf16_bits(float v) { return ghostane::float_to_bf16(v); }

void write_text(const fs::path &path, const std::string &text) {
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("cannot write " + path.string());
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
}

struct TensorDef {
  std::string name;
  std::string dtype;  // "BF16" or "F32"
  std::vector<std::int64_t> shape;
  std::vector<std::uint8_t> bytes;
};

TensorDef make_bf16_tensor(const std::string &name, const std::vector<std::int64_t> &shape,
                           const std::vector<float> &vals) {
  TensorDef t;
  t.name = name;
  t.dtype = "BF16";
  t.shape = shape;
  t.bytes.resize(vals.size() * 2);
  for (std::size_t i = 0; i < vals.size(); ++i) {
    const std::uint16_t bits = float_to_bf16_bits(vals[i]);
    t.bytes[i * 2] = static_cast<std::uint8_t>(bits & 0xffu);
    t.bytes[i * 2 + 1] = static_cast<std::uint8_t>((bits >> 8) & 0xffu);
  }
  return t;
}

TensorDef make_f32_tensor(const std::string &name, const std::vector<std::int64_t> &shape,
                          const std::vector<float> &vals) {
  TensorDef t;
  t.name = name;
  t.dtype = "F32";
  t.shape = shape;
  t.bytes.resize(vals.size() * 4);
  std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
  return t;
}

void write_safetensors_file(const fs::path &path, const std::vector<TensorDef> &tensors) {
  fs::create_directories(path.parent_path());
  ghostane::Json header = ghostane::Json::object();
  std::size_t offset = 0;
  for (const auto &t : tensors) {
    ghostane::Json entry = ghostane::Json::object();
    entry.set("dtype", ghostane::Json(t.dtype));
    ghostane::Json shape = ghostane::Json::array();
    for (const auto d : t.shape) shape.push(ghostane::Json(static_cast<long long>(d)));
    entry.set("shape", std::move(shape));
    ghostane::Json offs = ghostane::Json::array();
    offs.push(ghostane::Json(static_cast<long long>(offset)));
    offs.push(ghostane::Json(static_cast<long long>(offset + t.bytes.size())));
    entry.set("data_offsets", std::move(offs));
    header.set(t.name, std::move(entry));
    offset += t.bytes.size();
  }
  const std::string header_str = header.dump(-1);
  const std::uint64_t header_len = static_cast<std::uint64_t>(header_str.size());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("cannot write safetensors " + path.string());
  out.write(reinterpret_cast<const char *>(&header_len), sizeof(header_len));
  out.write(header_str.data(), static_cast<std::streamsize>(header_str.size()));
  for (const auto &t : tensors) {
    if (!t.bytes.empty()) {
      out.write(reinterpret_cast<const char *>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
    }
  }
}

ghostane::WemmConfig make_base_config(int H, int L, int q_heads, int kv_heads, int head_dim,
                                      int I, int gdn_kh, int gdn_vh, int gdn_kd, int gdn_vd,
                                      int emb_dim, const std::vector<int> &mrl, int vocab = 248078) {
  ghostane::WemmConfig cfg;
  cfg.architectures = "WeMMEmbeddingOmniModel";
  cfg.hidden_size = H;
  cfg.num_hidden_layers = L;
  cfg.num_attention_heads = q_heads;
  cfg.num_key_value_heads = kv_heads;
  cfg.head_dim = head_dim;
  cfg.linear_num_key_heads = gdn_kh;
  cfg.linear_num_value_heads = gdn_vh;
  cfg.linear_key_head_dim = gdn_kd;
  cfg.linear_value_head_dim = gdn_vd;
  cfg.linear_conv_kernel_dim = 4;
  cfg.intermediate_size = I;
  cfg.rms_norm_eps = 1e-6f;
  cfg.rope_theta = 1e7f;
  cfg.rotary_dim = head_dim / 4;
  cfg.vocab_size = vocab;
  cfg.embedding_token_id = vocab - 1;
  cfg.output_dimension = emb_dim;
  cfg.mrl_dimensions = mrl;
  cfg.pooling_normalization = "bf16_prefix";
  cfg.pooling_type = "LAST";
  cfg.max_tokens = 32768;
  cfg.hidden_act = "silu";
  cfg.attn_output_gate = true;
  cfg.attention_bias = false;
  for (int i = 0; i < L; ++i) {
    cfg.layer_types.push_back((i % 4 == 3) ? "full_attention" : "linear_attention");
  }
  return cfg;
}

float cosine_similarity(const std::vector<float> &a, const std::vector<float> &b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb)));
}

float l2_norm(const std::vector<float> &v) {
  double s = 0.0;
  for (float x : v) s += static_cast<double>(x) * static_cast<double>(x);
  return static_cast<float>(std::sqrt(s));
}

void test_wemm_config_and_naming(const fs::path &) {
  std::printf("\n[config validation & naming]\n");
  std::string err;

  const auto c09 = make_base_config(1024, 24, 8, 2, 256, 3584, 16, 16, 128, 128, 1024, {64, 128, 256, 512, 1024});
  check(ghostane::validate_wemm_config(c09, &err), "0.9B config valid: " + err);
  check(ghostane::wemm_model_name(c09) == "wemm-embedding-omni-0.9b", "0.9B model name preserved");
  check(ghostane::wemm_function_name(c09, 64) == "wemm_ane_24l_64", "0.9B function_name preserved");

  const auto c3 = make_base_config(2048, 24, 8, 2, 256, 6144, 16, 16, 128, 128, 2048, {64, 128, 256, 512, 1024, 2048});
  check(ghostane::validate_wemm_config(c3, &err), "3B config valid: " + err);
  check(ghostane::wemm_model_name(c3) == "wemm-embedding-omni-3b", "3B model name");
  check(ghostane::wemm_function_name(c3, 64) == "wemm_ane_24l_h2048_64", "3B function_name distinct");

  const auto c5 = make_base_config(2560, 32, 16, 4, 256, 9216, 16, 32, 128, 128, 2560, {256, 512, 1024, 2560});
  check(ghostane::validate_wemm_config(c5, &err), "5B/4B GQA+GVA config valid: " + err);
  check(ghostane::wemm_model_name(c5) == "wemm-embedding-omni-5b", "5B model name");

  const auto c9 = make_base_config(4096, 32, 16, 4, 256, 12288, 16, 32, 128, 128, 4096, {512, 1024, 2048, 4096});
  check(ghostane::validate_wemm_config(c9, &err), "9B config valid: " + err);
  check(ghostane::wemm_model_name(c9) == "wemm-embedding-omni-9b", "9B model name");

  auto bad_gqa = c3;
  bad_gqa.num_key_value_heads = 3;
  check(!ghostane::validate_wemm_config(bad_gqa, &err), "rejects non-divisible GQA head count");

  auto bad_gdn = c3;
  bad_gdn.linear_num_key_heads = 6;
  check(!ghostane::validate_wemm_config(bad_gdn, &err), "rejects non-divisible GDN value/key heads");

  auto bad_rotary = c3;
  bad_rotary.rotary_dim = 63;
  check(!ghostane::validate_wemm_config(bad_rotary, &err), "rejects odd rotary_dim");

  auto bad_rotary2 = c3;
  bad_rotary2.rotary_dim = 512;
  check(!ghostane::validate_wemm_config(bad_rotary2, &err), "rejects rotary_dim > head_dim");

  auto bad_out = c3;
  bad_out.output_dimension = 4096;
  check(!ghostane::validate_wemm_config(bad_out, &err), "rejects output_dimension > hidden_size");

  auto bad_mrl = c3;
  bad_mrl.mrl_dimensions = {64, 4096};
  check(!ghostane::validate_wemm_config(bad_mrl, &err), "rejects MRL dimension > output_dimension");

  auto bad_hidden = c3;
  bad_hidden.hidden_size = 0;
  check(!ghostane::validate_wemm_config(bad_hidden, &err), "rejects zero hidden_size");

  auto bad_layers = c3;
  bad_layers.layer_types.pop_back();
  check(!ghostane::validate_wemm_config(bad_layers, &err), "rejects layer_types length mismatch");

  // Pooling constraint and index signature preimage
  const auto p3 = ghostane::wemm_pooling_constraint(248077, "wemm-embedding-omni-3b");
  const auto decision = ghostane::resolve_pooling_constraint(p3, true, ghostane::PoolingMode::kMean);
  check(!decision.ok && decision.error.find("wemm-embedding-omni-3b") != std::string::npos,
        "pooling rejection names wemm-embedding-omni-3b");

  const auto p09 = ghostane::wemm_pooling_constraint(248077);
  check(p09.model == "wemm-embedding-omni-0.9b", "default wemm_pooling_constraint stays 0.9B");

  ghostane::ModelMetadata m09;
  m09.model = "wemm-embedding-omni-0.9b";
  m09.normalization = "bf16_prefix";
  m09.weight_source_sha256 = "abc";
  m09.profile = "ane-fp16+cpu-fp32";
  m09.compute_units = "privateANE+CPU";
  m09.source_dtype = "bf16-safetensors";
  m09.requested_quant = "original";
  const std::string pre09 = ghostane::index_signature_preimage(m09, 1024);
  check(pre09.find("source_dtype=") == std::string::npos, "0.9B BF16 legacy IndexSignature preimage unchanged");

  ghostane::ModelMetadata m3_mlx = m09;
  m3_mlx.model = "wemm-embedding-omni-3b";
  m3_mlx.source_dtype = "mlx-affine-4bit-g64";
  check(ghostane::index_signature_preimage(m3_mlx, 2048).find("|source_dtype=mlx-affine-4bit-g64") != std::string::npos,
        "3B MLX IndexSignature isolates source_dtype");

  ghostane::ModelMetadata m3_gguf = m09;
  m3_gguf.model = "wemm-embedding-omni-3b";
  m3_gguf.source_dtype = "q8_0-gguf";
  check(ghostane::index_signature_preimage(m3_gguf, 2048).find("|source_dtype=q8_0-gguf") != std::string::npos,
        "3B GGUF IndexSignature isolates source_dtype");

  // Non-audio WeMM VL (2B/4B/9B) naming and IndexSignature isolation vs Omni-3B.
  auto vl2 = c3;
  vl2.architectures = "Qwen3_5ForConditionalGeneration";
  vl2.has_audio = false;
  check(ghostane::wemm_model_name(vl2) == "wemm-embedding-2b", "non-audio 2B VL model name");
  auto vl4 = c5;
  vl4.architectures = "Qwen3_5ForConditionalGeneration";
  vl4.has_audio = false;
  check(ghostane::wemm_model_name(vl4) == "wemm-embedding-4b", "non-audio 4B VL model name");
  auto vl9 = c9;
  vl9.architectures = "Qwen3_5ForConditionalGeneration";
  vl9.has_audio = false;
  check(ghostane::wemm_model_name(vl9) == "wemm-embedding-9b", "non-audio 9B VL model name");

  ghostane::ModelMetadata m2b = m09;
  m2b.model = "wemm-embedding-2b";
  ghostane::ModelMetadata m3o = m09;
  m3o.model = "wemm-embedding-omni-3b";
  check(ghostane::compute_index_signature(m2b, 2048) != ghostane::compute_index_signature(m3o, 2048),
        "2B VL and Omni-3B IndexSignatures are strictly isolated");
  check(ghostane::index_signature_preimage(m2b, 2048).find("model=wemm-embedding-2b|") != std::string::npos,
        "2B VL IndexSignature preimage records wemm-embedding-2b");
}

void test_multishard_safetensors(const fs::path &root) {
  std::printf("\n[multi-shard safetensors]\n");

  // Single-file layout + sha256 compat
  const fs::path single_dir = root / "single";
  write_safetensors_file(single_dir / "model.safetensors", {
      make_bf16_tensor("a.weight", {2, 2}, {1.0f, 2.0f, 3.0f, 4.0f}),
  });
  ghostane::SafetensorsLayout single_layout;
  std::string err;
  check(ghostane::resolve_safetensors_layout(single_dir.string(), &single_layout, &err),
        "single-file layout resolves: " + err);
  check(!single_layout.is_sharded && single_layout.shard_files.size() == 1 &&
            single_layout.shard_files[0] == "model.safetensors",
        "single-file layout metadata");
  check(ghostane::wemm_safetensors_weights_sha256(single_dir.string(), single_layout, nullptr) ==
            ghostane::sha256_file((single_dir / "model.safetensors").string()),
        "single-file weights sha256 matches raw sha256_file");

  // Multi-shard layout
  const fs::path multi_dir = root / "multi";
  write_safetensors_file(multi_dir / "model-00001-of-00002.safetensors", {
      make_bf16_tensor("emb.weight", {3, 2}, {1.0f, 0.5f, -2.0f, 4.0f, 0.25f, 8.0f}),
  });
  write_safetensors_file(multi_dir / "model-00002-of-00002.safetensors", {
      make_f32_tensor("norm.weight", {2}, {1.5f, -0.5f}),
  });
  write_text(multi_dir / "model.safetensors.index.json",
             R"({"metadata":{},"weight_map":{"emb.weight":"model-00001-of-00002.safetensors","norm.weight":"model-00002-of-00002.safetensors"}})");

  ghostane::SafetensorsLayout multi_layout;
  check(ghostane::resolve_safetensors_layout(multi_dir.string(), &multi_layout, &err),
        "multi-shard layout resolves: " + err);
  check(multi_layout.is_sharded && multi_layout.index_file == "model.safetensors.index.json" &&
            multi_layout.shard_files.size() == 2,
        "multi-shard layout lists index + 2 shards");

  ghostane::SafetensorsFile sf = ghostane::SafetensorsFile::open_model_dir_readonly(multi_dir.string());
  check(sf.contains("emb.weight") && sf.contains("norm.weight") && !sf.contains("missing"),
        "multi-shard contains()");
  const auto names = sf.names();
  check(names.size() == 2 && names[0] == "emb.weight" && names[1] == "norm.weight",
        "multi-shard sorted names()");
  const auto row1 = sf.row_to_float32("emb.weight", 1);
  check(row1.size() == 2 && near(row1[0], -2.0f) && near(row1[1], 4.0f),
        "multi-shard row_to_float32 from shard 1");
  const auto norm = sf.to_float32("norm.weight");
  check(norm.size() == 2 && near(norm[0], 1.5f) && near(norm[1], -0.5f),
        "multi-shard to_float32 from shard 2");
  const auto raw = sf.raw_view("norm.weight");
  check(raw.data != nullptr && raw.bytes == 8, "multi-shard raw_view valid for shard 2");

  std::vector<std::pair<std::string, std::string>> per_file;
  const std::string sha_a = ghostane::wemm_safetensors_weights_sha256(multi_dir.string(), multi_layout, &per_file);
  check(!sha_a.empty() && per_file.size() == 3, "multi-shard sha hashes index + 2 shards");

  // Mutating shard 2 changes aggregate weights sha256
  write_safetensors_file(multi_dir / "model-00002-of-00002.safetensors", {
      make_f32_tensor("norm.weight", {2}, {2.5f, -0.5f}),
  });
  const std::string sha_b = ghostane::wemm_safetensors_weights_sha256(multi_dir.string(), multi_layout, nullptr);
  check(sha_a != sha_b, "mutating shard 2 invalidates aggregate sha256");

  // Rejection cases
  const fs::path empty_dir = root / "bad_empty";
  write_text(empty_dir / "model.safetensors.index.json", R"({"weight_map":{}})");
  check(!ghostane::resolve_safetensors_layout(empty_dir.string(), &multi_layout, &err),
        "rejects empty weight_map");

  const fs::path trav_dir = root / "bad_trav";
  write_text(trav_dir / "model.safetensors.index.json",
             R"({"weight_map":{"a":"../escape.safetensors"}})");
  check(!ghostane::resolve_safetensors_layout(trav_dir.string(), &multi_layout, &err),
        "rejects path traversal in weight_map");

  const fs::path abs_dir = root / "bad_abs";
  write_text(abs_dir / "model.safetensors.index.json",
             R"({"weight_map":{"a":"/tmp/evil.safetensors"}})");
  check(!ghostane::resolve_safetensors_layout(abs_dir.string(), &multi_layout, &err),
        "rejects absolute shard path in weight_map");

  const fs::path missing_shard_dir = root / "bad_missing_shard";
  write_text(missing_shard_dir / "model.safetensors.index.json",
             R"({"weight_map":{"a":"model-00001-of-00002.safetensors"}})");
  check(!ghostane::resolve_safetensors_layout(missing_shard_dir.string(), &multi_layout, &err),
        "rejects missing shard file");

  const fs::path missing_tensor_dir = root / "bad_missing_tensor";
  write_safetensors_file(missing_tensor_dir / "model-00001-of-00001.safetensors", {
      make_bf16_tensor("other.weight", {2}, {1.0f, 2.0f}),
  });
  write_text(missing_tensor_dir / "model.safetensors.index.json",
             R"({"weight_map":{"missing.weight":"model-00001-of-00001.safetensors"}})");
  bool threw_missing = false;
  try {
    (void)ghostane::SafetensorsFile::open_model_dir_readonly(missing_tensor_dir.string());
  } catch (const std::exception &) {
    threw_missing = true;
  }
  check(threw_missing, "rejects tensor listed in weight_map but absent in shard");

  const fs::path dup_dir = root / "bad_dup";
  write_safetensors_file(dup_dir / "s1.safetensors", {make_bf16_tensor("x", {1}, {1.0f})});
  write_safetensors_file(dup_dir / "s2.safetensors", {make_bf16_tensor("x", {1}, {2.0f})});
  write_text(dup_dir / "model.safetensors.index.json",
             R"({"weight_map":{"x":"s1.safetensors","y":"s2.safetensors"}})");
  bool threw_dup = false;
  try {
    (void)ghostane::SafetensorsFile::open_model_dir_readonly(dup_dir.string());
  } catch (const std::exception &) {
    threw_dup = true;
  }
  check(threw_dup, "rejects duplicate tensor across shards");
}

void test_synthetic_multishard_wemm_model(const fs::path &root) {
  std::printf("\n[synthetic multi-shard WemmModel forward]\n");
  const fs::path model_dir = root / "tiny_sharded_wemm";
  const int H = 64, I = 128, L = 4, q_heads = 2, kv_heads = 1, hd = 32;
  const int gdn_kh = 2, gdn_vh = 2, gdn_kd = 16, gdn_vd = 16, conv_k = 4, vocab = 32;
  const int key_dim = gdn_kh * gdn_kd;
  const int val_dim = gdn_vh * gdn_vd;
  const int conv_dim = key_dim * 2 + val_dim;

  write_text(model_dir / "config.json",
             R"({
  "architectures": ["WeMMEmbeddingOmniModel"],
  "model_type": "qwen3_5",
  "embedding_token_id": 31,
  "embedding_dimension": 64,
  "matryoshka_dimensions": [16, 32, 64],
  "pooling_type": "LAST",
  "embedding_inference": {"pooling_normalization": "bf16_prefix", "max_tokens": 512},
  "text_config": {
    "model_type": "qwen3_5_text",
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 32,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 2,
    "linear_key_head_dim": 16,
    "linear_value_head_dim": 16,
    "linear_conv_kernel_dim": 4,
    "intermediate_size": 128,
    "rms_norm_eps": 1e-6,
    "vocab_size": 32,
    "hidden_act": "silu",
    "attention_bias": false,
    "attn_output_gate": true,
    "tie_word_embeddings": false,
    "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25},
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
  }
})");
  write_text(model_dir / "tokenizer.json", "{}");

  auto det = [](std::size_t n, int seed, float scale) {
    std::vector<float> v(n);
    std::uint32_t s = static_cast<std::uint32_t>(seed * 2654435761u + 17u);
    for (std::size_t i = 0; i < n; ++i) {
      s = s * 1664525u + 1013904223u;
      v[i] = (static_cast<float>((s >> 8) & 0xffffu) / 32768.0f - 1.0f) * scale;
    }
    return v;
  };

  std::vector<TensorDef> shard1, shard2;
  int seed = 1;
  shard1.push_back(make_bf16_tensor("model.language_model.embed_tokens.weight", {vocab, H}, det(vocab * H, seed++, 0.1f)));
  for (int li = 0; li < L; ++li) {
    auto &target = (li < 2) ? shard1 : shard2;
    const std::string p = "model.language_model.layers." + std::to_string(li) + ".";
    target.push_back(make_bf16_tensor(p + "input_layernorm.weight", {H}, std::vector<float>(H, 0.0f)));
    target.push_back(make_bf16_tensor(p + "post_attention_layernorm.weight", {H}, std::vector<float>(H, 0.0f)));
    target.push_back(make_bf16_tensor(p + "mlp.gate_proj.weight", {I, H}, det(I * H, seed++, 0.05f)));
    target.push_back(make_bf16_tensor(p + "mlp.up_proj.weight", {I, H}, det(I * H, seed++, 0.05f)));
    target.push_back(make_bf16_tensor(p + "mlp.down_proj.weight", {H, I}, det(H * I, seed++, 0.05f)));
    if (li < 3) {
      target.push_back(make_bf16_tensor(p + "linear_attn.in_proj_qkv.weight", {conv_dim, H}, det(conv_dim * H, seed++, 0.05f)));
      target.push_back(make_bf16_tensor(p + "linear_attn.in_proj_z.weight", {val_dim, H}, det(val_dim * H, seed++, 0.05f)));
      target.push_back(make_bf16_tensor(p + "linear_attn.in_proj_b.weight", {gdn_vh, H}, det(gdn_vh * H, seed++, 0.05f)));
      target.push_back(make_bf16_tensor(p + "linear_attn.in_proj_a.weight", {gdn_vh, H}, det(gdn_vh * H, seed++, 0.05f)));
      target.push_back(make_bf16_tensor(p + "linear_attn.out_proj.weight", {H, val_dim}, det(H * val_dim, seed++, 0.05f)));
      target.push_back(make_bf16_tensor(p + "linear_attn.conv1d.weight", {conv_dim, 1, conv_k}, det(conv_dim * conv_k, seed++, 0.1f)));
      target.push_back(make_f32_tensor(p + "linear_attn.A_log", {gdn_vh}, std::vector<float>(gdn_vh, -0.5f)));
      target.push_back(make_bf16_tensor(p + "linear_attn.dt_bias", {gdn_vh}, std::vector<float>(gdn_vh, 0.0f)));
      target.push_back(make_f32_tensor(p + "linear_attn.norm.weight", {gdn_vd}, std::vector<float>(gdn_vd, 1.0f)));
    } else {
      target.push_back(make_bf16_tensor(p + "self_attn.q_proj.weight", {q_heads * hd * 2, H}, det(q_heads * hd * 2 * H, seed++, 0.05f)));
      target.push_back(make_bf16_tensor(p + "self_attn.k_proj.weight", {kv_heads * hd, H}, det(kv_heads * hd * H, seed++, 0.05f)));
      target.push_back(make_bf16_tensor(p + "self_attn.v_proj.weight", {kv_heads * hd, H}, det(kv_heads * hd * H, seed++, 0.05f)));
      target.push_back(make_bf16_tensor(p + "self_attn.o_proj.weight", {H, q_heads * hd}, det(H * q_heads * hd, seed++, 0.05f)));
      target.push_back(make_bf16_tensor(p + "self_attn.q_norm.weight", {hd}, std::vector<float>(hd, 0.0f)));
      target.push_back(make_bf16_tensor(p + "self_attn.k_norm.weight", {hd}, std::vector<float>(hd, 0.0f)));
    }
  }
  shard2.push_back(make_bf16_tensor("model.language_model.norm.weight", {H}, std::vector<float>(H, 0.0f)));

  write_safetensors_file(model_dir / "model-00001-of-00002.safetensors", shard1);
  write_safetensors_file(model_dir / "model-00002-of-00002.safetensors", shard2);

  ghostane::Json wmap = ghostane::Json::object();
  for (const auto &t : shard1) wmap.set(t.name, ghostane::Json("model-00001-of-00002.safetensors"));
  for (const auto &t : shard2) wmap.set(t.name, ghostane::Json("model-00002-of-00002.safetensors"));
  ghostane::Json index = ghostane::Json::object();
  index.set("metadata", ghostane::Json::object());
  index.set("weight_map", std::move(wmap));
  write_text(model_dir / "model.safetensors.index.json", index.dump(2));

  check(ghostane::looks_like_wemm_model_directory(model_dir.string()),
        "looks_like_wemm_model_directory detects sharded dir");
  std::string err;
  check(ghostane::validate_wemm_model_directory(model_dir.string(), &err),
        "validate_wemm_model_directory accepts sharded model: " + err);

  ghostane::WemmModel model(model_dir.string());
  ghostane::WemmForwardTrace trace_full, trace_chunked;
  const std::vector<int> ids = {1, 5, 12, 3, 7, 31};
  model.forward(ids, trace_full);
  model.forward_chunked(ids, 2, trace_chunked, false);

  check(trace_full.native_embedding.size() == static_cast<std::size_t>(H), "forward native dim == 64");
  check(near(l2_norm(trace_full.native_embedding), 1.0f, 1e-2f), "forward native embedding L2-normalized");
  check(cosine_similarity(trace_full.native_embedding, trace_chunked.native_embedding) >= 0.99999f,
        "forward vs forward_chunked match on sharded model");
  check(trace_full.pooled.size() == 3, "all 3 MRL dims pooled [16, 32, 64]");
  for (const auto &pair : trace_full.pooled) {
    check(static_cast<int>(pair.second.size()) == pair.first && near(l2_norm(pair.second), 1.0f, 1e-2f),
          "MRL dim " + std::to_string(pair.first) + " L2-normalized");
  }

  // Missing shard fails validate_wemm_model_directory
  fs::remove(model_dir / "model-00002-of-00002.safetensors");
  check(!ghostane::validate_wemm_model_directory(model_dir.string(), &err),
        "validate_wemm_model_directory rejects missing shard");
}

void test_wemm_vl_config_loading(const fs::path &root) {
  std::printf("\n[WeMM VL non-audio config loading]\n");
  const std::string vl_text_cfg = R"(
  "text_config": {
    "model_type": "qwen3_5_text",
    "hidden_size": 2048,
    "num_hidden_layers": 24,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 16,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "intermediate_size": 6144,
    "rms_norm_eps": 1e-6,
    "max_position_embeddings": 262144,
    "vocab_size": 248078,
    "hidden_act": "silu",
    "attention_bias": false,
    "attn_output_gate": true,
    "tie_word_embeddings": false,
    "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25},
    "layer_types": [
      "linear_attention","linear_attention","linear_attention","full_attention",
      "linear_attention","linear_attention","linear_attention","full_attention",
      "linear_attention","linear_attention","linear_attention","full_attention",
      "linear_attention","linear_attention","linear_attention","full_attention",
      "linear_attention","linear_attention","linear_attention","full_attention",
      "linear_attention","linear_attention","linear_attention","full_attention"
    ]
  })";

  // Valid WeMM-Embedding-2B style config (no audio_config, no pooling_type/embedding_inference/embedding_dimension/embedding_token_id)
  const fs::path vl_dir = root / "vl_2b";
  write_text(vl_dir / "config.json",
             std::string("{\n") +
                 "  \"architectures\": [\"Qwen3_5ForConditionalGeneration\"],\n" +
                 "  \"auto_map\": {\"AutoModel\": \"modeling_wemm_embedding.WeMMEmbedding\"},\n" +
                 "  \"model_type\": \"qwen3_5\",\n" +
                 "  \"matryoshka_dimensions\": [64, 128, 256, 512, 1024, 2048],\n" +
                 vl_text_cfg + "\n}\n");
  write_text(vl_dir / "tokenizer.json",
             R"({"added_tokens":[{"id":248044,"content":"<|endoftext|>"},{"id":248077,"content":"<embedding>"}]})");
  const ghostane::WemmConfig cfg = ghostane::load_wemm_config(vl_dir.string());
  check(!cfg.has_audio, "VL 2B config sets has_audio=false");
  check(ghostane::wemm_model_name(cfg) == "wemm-embedding-2b", "VL 2B loads as wemm-embedding-2b");
  check(cfg.output_dimension == 2048, "VL 2B defaults output_dimension to hidden_size=2048");
  check(cfg.embedding_token_id == 248077, "VL 2B reads embedding_token_id from tokenizer.json");
  check(cfg.pooling_type == "LAST", "VL 2B defaults pooling_type to LAST");
  check(cfg.pooling_normalization == "bf16_prefix", "VL 2B defaults pooling_normalization to bf16_prefix");
  check(cfg.max_tokens == 32768, "VL 2B caps max_tokens to supported 32768 boundary");

  // Reject Qwen3_5ForConditionalGeneration without WeMMEmbedding auto_map
  const fs::path bad_arch = root / "vl_no_automap";
  write_text(bad_arch / "config.json",
             std::string("{\n") +
                 "  \"architectures\": [\"Qwen3_5ForConditionalGeneration\"],\n" +
                 "  \"model_type\": \"qwen3_5\",\n" +
                 "  \"matryoshka_dimensions\": [64, 2048],\n" +
                 vl_text_cfg + "\n}\n");
  write_text(bad_arch / "tokenizer.json",
             R"({"added_tokens":[{"id":248077,"content":"<embedding>"}]})");
  bool threw = false;
  try { (void)ghostane::load_wemm_config(bad_arch.string()); } catch (const std::exception &) { threw = true; }
  check(threw, "rejects Qwen3_5ForConditionalGeneration without WeMMEmbedding auto_map");

  // Reject VL config when tokenizer.json lacks <embedding>
  const fs::path bad_tok = root / "vl_no_emb_tok";
  write_text(bad_tok / "config.json",
             std::string("{\n") +
                 "  \"architectures\": [\"Qwen3_5ForConditionalGeneration\"],\n" +
                 "  \"auto_map\": {\"AutoModel\": \"modeling_wemm_embedding.WeMMEmbedding\"},\n" +
                 "  \"model_type\": \"qwen3_5\",\n" +
                 "  \"matryoshka_dimensions\": [64, 2048],\n" +
                 vl_text_cfg + "\n}\n");
  write_text(bad_tok / "tokenizer.json", R"({"added_tokens":[{"id":248044,"content":"<|endoftext|>"}]})");
  threw = false;
  try { (void)ghostane::load_wemm_config(bad_tok.string()); } catch (const std::exception &) { threw = true; }
  check(threw, "rejects VL config missing <embedding> in tokenizer.json");

  // Omni config missing pooling_type must still be rejected (T05b contract)
  const fs::path omni_no_pool = root / "omni_no_pool";
  write_text(omni_no_pool / "config.json",
             std::string("{\n") +
                 "  \"architectures\": [\"WeMMEmbeddingOmniModel\"],\n" +
                 "  \"model_type\": \"qwen3_5\",\n" +
                 "  \"embedding_token_id\": 248077,\n" +
                 "  \"embedding_dimension\": 2048,\n" +
                 "  \"matryoshka_dimensions\": [64, 2048],\n" +
                 "  \"embedding_inference\": {\"pooling_normalization\": \"bf16_prefix\", \"max_tokens\": 32768},\n" +
                 vl_text_cfg + "\n}\n");
  std::string err_msg;
  try { (void)ghostane::load_wemm_config(omni_no_pool.string()); } catch (const std::exception &e) { err_msg = e.what(); }
  check(err_msg.find("missing pooling_type") != std::string::npos,
        "Omni config missing pooling_type still rejected: " + err_msg);
}

void test_omni_5b_asymmetric_gdn_and_three_shards(const fs::path &root) {
  std::printf("\n[T47 Omni 5B config, naming, signature & asymmetric GDN 3-shard]\n");
  std::string err;

  const auto c5 = make_base_config(2560, 32, 16, 4, 256, 9216, 16, 32, 128, 128, 2560,
                                   {64, 128, 256, 512, 1024, 2560});
  check(ghostane::validate_wemm_config(c5, &err), "5B full config valid: " + err);
  check(c5.linear_layers() == 24 && c5.full_attention_layers() == 8, "5B 24 GDN + 8 full attention layers");
  check(ghostane::wemm_model_name(c5) == "wemm-embedding-omni-5b", "5B canonical model name");
  check(ghostane::wemm_function_name(c5, 64) == "wemm_ane_32l_h2560_64", "5B canonical function_name");

  // Asymmetric GDN validation boundaries
  auto gdn_k_gt_v = c5;
  gdn_k_gt_v.linear_num_key_heads = 32;
  gdn_k_gt_v.linear_num_value_heads = 16;
  check(!ghostane::validate_wemm_config(gdn_k_gt_v, &err), "rejects key_heads > value_heads");

  auto gdn_nondiv = c5;
  gdn_nondiv.linear_num_key_heads = 12;
  gdn_nondiv.linear_num_value_heads = 32;
  check(!ghostane::validate_wemm_config(gdn_nondiv, &err), "rejects 32 % 12 != 0 GDN heads");

  auto gdn_zero_k = c5;
  gdn_zero_k.linear_num_key_heads = 0;
  check(!ghostane::validate_wemm_config(gdn_zero_k, &err), "rejects zero linear_num_key_heads");

  // Pooling & IndexSignature isolation for 5B
  const auto p5 = ghostane::wemm_pooling_constraint(248077, "wemm-embedding-omni-5b");
  const auto p5_reject = ghostane::resolve_pooling_constraint(p5, true, ghostane::PoolingMode::kMean);
  check(!p5_reject.ok && p5_reject.error.find("wemm-embedding-omni-5b") != std::string::npos,
        "pooling rejection names wemm-embedding-omni-5b");

  ghostane::ModelMetadata m5;
  m5.model = "wemm-embedding-omni-5b";
  m5.normalization = "bf16_prefix";
  m5.weight_source_sha256 = "5bdeadbeef";
  m5.profile = "ane-fp16+cpu-fp32";
  m5.compute_units = "privateANE+CPU";
  m5.source_dtype = "bf16-safetensors";
  m5.requested_quant = "original";
  const std::string pre5 = ghostane::index_signature_preimage(m5, 2560);
  check(pre5.find("model=wemm-embedding-omni-5b|dimensions=2560") != std::string::npos,
        "5B IndexSignature preimage names model and 2560 dim");
  check(ghostane::index_signature_preimage(m5, 64) != pre5,
        "5B IndexSignature distinguishes MRL dim 64 vs 2560");

  // Synthetic 3-shard model with asymmetric GDN (k_heads=2, v_heads=4, ratio=2) and 4:1 GQA (q=4, kv=1).
  const fs::path model_dir = root / "synthetic_3shard_gva";
  const int H = 64, I = 128, L = 4, vocab = 32;
  const int q_heads = 4, kv_heads = 1, hd = 16;
  const int gdn_kh = 2, gdn_vh = 4, gdn_kd = 16, gdn_vd = 16, conv_k = 4;
  const int key_dim = gdn_kh * gdn_kd;   // 32
  const int val_dim = gdn_vh * gdn_vd;   // 64
  const int conv_dim = key_dim * 2 + val_dim;  // 128 (vs symmetric 192!)

  write_text(model_dir / "config.json", R"({
  "architectures": ["WeMMEmbeddingOmniModel"],
  "model_type": "qwen3_5",
  "embedding_token_id": 31,
  "embedding_dimension": 64,
  "matryoshka_dimensions": [16, 32, 64],
  "pooling_type": "LAST",
  "embedding_inference": {"pooling_normalization": "bf16_prefix", "max_tokens": 512},
  "text_config": {
    "model_type": "qwen3_5_text",
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 1,
    "head_dim": 16,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 16,
    "linear_value_head_dim": 16,
    "linear_conv_kernel_dim": 4,
    "intermediate_size": 128,
    "rms_norm_eps": 1e-6,
    "vocab_size": 32,
    "hidden_act": "silu",
    "attention_bias": false,
    "attn_output_gate": true,
    "tie_word_embeddings": false,
    "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25},
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
  }
})");
  write_text(model_dir / "tokenizer.json", "{}");

  auto det = [](std::size_t n, int seed, float scale) {
    std::vector<float> v(n);
    std::uint32_t s = static_cast<std::uint32_t>(seed * 2654435761u + 97u);
    for (std::size_t i = 0; i < n; ++i) {
      s = s * 1664525u + 1013904223u;
      v[i] = (static_cast<float>((s >> 8) & 0xffffu) / 32768.0f - 1.0f) * scale;
    }
    return v;
  };

  std::vector<TensorDef> shard1, shard2, shard3;
  int seed = 101;
  shard1.push_back(make_bf16_tensor("model.language_model.embed_tokens.weight", {vocab, H}, det(vocab * H, seed++, 0.1f)));
  for (int li = 0; li < L; ++li) {
    auto &target = (li < 1) ? shard1 : ((li < 3) ? shard2 : shard3);
    const std::string p = "model.language_model.layers." + std::to_string(li) + ".";
    target.push_back(make_bf16_tensor(p + "input_layernorm.weight", {H}, std::vector<float>(H, 0.0f)));
    target.push_back(make_bf16_tensor(p + "post_attention_layernorm.weight", {H}, std::vector<float>(H, 0.0f)));
    target.push_back(make_bf16_tensor(p + "mlp.gate_proj.weight", {I, H}, det(I * H, seed++, 0.05f)));
    target.push_back(make_bf16_tensor(p + "mlp.up_proj.weight", {I, H}, det(I * H, seed++, 0.05f)));
    target.push_back(make_bf16_tensor(p + "mlp.down_proj.weight", {H, I}, det(H * I, seed++, 0.05f)));
    if (li < 3) {
      target.push_back(make_bf16_tensor(p + "linear_attn.in_proj_qkv.weight", {conv_dim, H}, det(conv_dim * H, seed++, 0.08f)));
      target.push_back(make_bf16_tensor(p + "linear_attn.in_proj_z.weight", {val_dim, H}, det(val_dim * H, seed++, 0.08f)));
      target.push_back(make_bf16_tensor(p + "linear_attn.in_proj_b.weight", {gdn_vh, H}, det(gdn_vh * H, seed++, 0.08f)));
      target.push_back(make_bf16_tensor(p + "linear_attn.in_proj_a.weight", {gdn_vh, H}, det(gdn_vh * H, seed++, 0.08f)));
      target.push_back(make_bf16_tensor(p + "linear_attn.out_proj.weight", {H, val_dim}, det(H * val_dim, seed++, 0.08f)));
      target.push_back(make_bf16_tensor(p + "linear_attn.conv1d.weight", {conv_dim, 1, conv_k}, det(conv_dim * conv_k, seed++, 0.1f)));
      target.push_back(make_f32_tensor(p + "linear_attn.A_log", {gdn_vh}, {-0.8f, -0.3f, -1.1f, -0.2f}));
      target.push_back(make_bf16_tensor(p + "linear_attn.dt_bias", {gdn_vh}, {0.1f, -0.2f, 0.3f, -0.1f}));
      target.push_back(make_f32_tensor(p + "linear_attn.norm.weight", {gdn_vd}, std::vector<float>(gdn_vd, 1.0f)));
    } else {
      target.push_back(make_bf16_tensor(p + "self_attn.q_proj.weight", {q_heads * hd * 2, H}, det(q_heads * hd * 2 * H, seed++, 0.05f)));
      target.push_back(make_bf16_tensor(p + "self_attn.k_proj.weight", {kv_heads * hd, H}, det(kv_heads * hd * H, seed++, 0.05f)));
      target.push_back(make_bf16_tensor(p + "self_attn.v_proj.weight", {kv_heads * hd, H}, det(kv_heads * hd * H, seed++, 0.05f)));
      target.push_back(make_bf16_tensor(p + "self_attn.o_proj.weight", {H, q_heads * hd}, det(H * q_heads * hd, seed++, 0.05f)));
      target.push_back(make_bf16_tensor(p + "self_attn.q_norm.weight", {hd}, std::vector<float>(hd, 0.0f)));
      target.push_back(make_bf16_tensor(p + "self_attn.k_norm.weight", {hd}, std::vector<float>(hd, 0.0f)));
    }
  }
  shard3.push_back(make_bf16_tensor("model.language_model.norm.weight", {H}, std::vector<float>(H, 0.0f)));

  write_safetensors_file(model_dir / "model-00001-of-00003.safetensors", shard1);
  write_safetensors_file(model_dir / "model-00002-of-00003.safetensors", shard2);
  write_safetensors_file(model_dir / "model-00003-of-00003.safetensors", shard3);

  ghostane::Json wmap = ghostane::Json::object();
  for (const auto &t : shard1) wmap.set(t.name, ghostane::Json("model-00001-of-00003.safetensors"));
  for (const auto &t : shard2) wmap.set(t.name, ghostane::Json("model-00002-of-00003.safetensors"));
  for (const auto &t : shard3) wmap.set(t.name, ghostane::Json("model-00003-of-00003.safetensors"));
  ghostane::Json index = ghostane::Json::object();
  index.set("metadata", ghostane::Json::object());
  index.set("weight_map", std::move(wmap));
  write_text(model_dir / "model.safetensors.index.json", index.dump(2));

  ghostane::SafetensorsLayout layout;
  check(ghostane::resolve_safetensors_layout(model_dir.string(), &layout, &err) &&
            layout.is_sharded && layout.shard_files.size() == 3,
        "3-shard layout resolves with 3 shards");
  check(ghostane::validate_wemm_model_directory(model_dir.string(), &err),
        "validate_wemm_model_directory accepts 3-shard asymmetric GDN model: " + err);

  ghostane::WemmModel model(model_dir.string());
  const std::vector<int> ids = {2, 9, 14, 4, 17, 6, 31};
  ghostane::WemmForwardTrace trace_full, trace_c2, trace_c3;
  model.forward(ids, trace_full);
  model.forward_chunked(ids, 2, trace_c2, false);
  model.forward_chunked(ids, 3, trace_c3, false);

  check(trace_full.native_embedding.size() == static_cast<std::size_t>(H), "GVA 3-shard native dim == 64");
  check(near(l2_norm(trace_full.native_embedding), 1.0f, 1e-2f), "GVA 3-shard native embedding L2-normalized");
  check(cosine_similarity(trace_full.native_embedding, trace_c2.native_embedding) >= 0.99999f,
        "GVA forward vs chunk_size=2 match");
  check(cosine_similarity(trace_full.native_embedding, trace_c3.native_embedding) >= 0.99999f,
        "GVA forward vs chunk_size=3 match");

  // Independent check of layer 0 GDN mixer using explicit repeat_interleave(2)
  // vs wrong tiled repeat [k0, k1, k0, k1], verifying the model uses repeat_interleave.
  auto run_l0_with_pairing = [&](bool use_repeat_interleave) {
    const auto &w = model.weights();
    const int seq = static_cast<int>(ids.size());
    std::vector<float> normed;
    ghostane::rmsnorm_rows(trace_full.layers[0].input.data(),
                           w.to_float32("model.language_model.layers.0.input_layernorm.weight").data(),
                           seq, H, 1e-6f, true, normed);
    const std::string p = "model.language_model.layers.0.linear_attn.";
    const auto w_qkv = w.to_float32(p + "in_proj_qkv.weight");
    const auto w_z = w.to_float32(p + "in_proj_z.weight");
    const auto w_b = w.to_float32(p + "in_proj_b.weight");
    const auto w_a = w.to_float32(p + "in_proj_a.weight");
    const auto w_conv = w.to_float32(p + "conv1d.weight");
    const auto w_alog = w.to_float32(p + "A_log");
    const auto w_dt = w.to_float32(p + "dt_bias");
    const auto w_norm = w.to_float32(p + "norm.weight");
    const auto w_out = w.to_float32(p + "out_proj.weight");
    std::vector<float> qkv, z, b, a;
    ghostane::linear_forward(normed.data(), w_qkv.data(), nullptr, seq, H, conv_dim, qkv);
    ghostane::linear_forward(normed.data(), w_z.data(), nullptr, seq, H, val_dim, z);
    ghostane::linear_forward(normed.data(), w_b.data(), nullptr, seq, H, gdn_vh, b);
    ghostane::linear_forward(normed.data(), w_a.data(), nullptr, seq, H, gdn_vh, a);
    // Manual causal conv1d + SiLU
    std::vector<float> mixed(static_cast<std::size_t>(seq) * conv_dim, 0.0f);
    for (int t = 0; t < seq; ++t) {
      for (int c = 0; c < conv_dim; ++c) {
        float acc = 0.0f;
        for (int tap = 0; tap < conv_k; ++tap) {
          const int src = t - (conv_k - 1) + tap;
          if (src >= 0) acc += qkv[src * conv_dim + c] * w_conv[c * conv_k + tap];
        }
        mixed[t * conv_dim + c] = ghostane::silu(acc);
      }
    }
    // Manual GDN recurrence with explicit pairing mode
    const float scale = 1.0f / std::sqrt(static_cast<float>(gdn_kd));
    std::vector<float> state(static_cast<std::size_t>(gdn_vh) * gdn_kd * gdn_vd, 0.0f);
    std::vector<float> core(static_cast<std::size_t>(seq) * val_dim, 0.0f);
    for (int t = 0; t < seq; ++t) {
      const float *row = mixed.data() + static_cast<std::size_t>(t) * conv_dim;
      for (int h = 0; h < gdn_vh; ++h) {
        const int kh = use_repeat_interleave ? (h / (gdn_vh / gdn_kh)) : (h % gdn_kh);
        const float *qr = row + kh * gdn_kd;
        const float *kr = row + key_dim + kh * gdn_kd;
        const float *vr = row + 2 * key_dim + h * gdn_vd;
        double qn2 = 1e-6, kn2 = 1e-6;
        for (int d = 0; d < gdn_kd; ++d) {
          qn2 += static_cast<double>(qr[d]) * qr[d];
          kn2 += static_cast<double>(kr[d]) * kr[d];
        }
        const float qinv = static_cast<float>(1.0 / std::sqrt(qn2));
        const float kinv = static_cast<float>(1.0 / std::sqrt(kn2));
        const int idx = t * gdn_vh + h;
        const float beta = ghostane::sigmoid(b[idx]);
        const float decay = std::exp(-std::exp(w_alog[h]) * ghostane::softplus(a[idx] + w_dt[h]));
        float *s = state.data() + static_cast<std::size_t>(h) * gdn_kd * gdn_vd;
        std::vector<float> kv(gdn_vd, 0.0f);
        for (int kk = 0; kk < gdn_kd; ++kk) {
          const float kf = kr[kk] * kinv;
          for (int vv = 0; vv < gdn_vd; ++vv) {
            s[kk * gdn_vd + vv] *= decay;
            kv[vv] += s[kk * gdn_vd + vv] * kf;
          }
        }
        for (int kk = 0; kk < gdn_kd; ++kk) {
          const float kf = kr[kk] * kinv;
          const float qs = qr[kk] * qinv * scale;
          for (int vv = 0; vv < gdn_vd; ++vv) {
            const float dh = (vr[vv] - kv[vv]) * beta;
            s[kk * gdn_vd + vv] += kf * dh;
            core[(t * gdn_vh + h) * gdn_vd + vv] += s[kk * gdn_vd + vv] * qs;
          }
        }
      }
    }
    std::vector<float> gated;
    ghostane::rmsnorm_rows(core.data(), w_norm.data(), seq * gdn_vh, gdn_vd, 1e-6f, false, gated);
    for (std::size_t i = 0; i < gated.size(); ++i) gated[i] *= ghostane::silu(z[i]);
    std::vector<float> mixer;
    ghostane::linear_forward(gated.data(), w_out.data(), nullptr, seq, val_dim, H, mixer);
    return mixer;
  };

  const auto ref_interleave = run_l0_with_pairing(true);
  const auto ref_tiled = run_l0_with_pairing(false);
  const float cos_interleave = cosine_similarity(trace_full.layers[0].mixer, ref_interleave);
  const float cos_tiled = cosine_similarity(trace_full.layers[0].mixer, ref_tiled);
  check(cos_interleave >= 0.99999f,
        "layer0 mixer matches repeat_interleave(2) reference (cos=" + std::to_string(cos_interleave) + ")");
  check(cos_tiled < 0.99f,
        "layer0 mixer clearly differs from wrong tiled pairing (cos=" + std::to_string(cos_tiled) + ")");
}

void test_omni_9b_identity_and_4shard_asymmetric_gdn(const fs::path &root) {
  std::printf("\n[Omni 9B identity & 4-shard asymmetric GDN]\n");
  std::string err;

  const auto c9 = make_base_config(4096, 32, 16, 4, 256, 12288, 16, 32, 128, 128, 4096,
                                   {64, 128, 256, 512, 1024, 2048, 4096});
  check(ghostane::validate_wemm_config(c9, &err), "Omni 9B full config valid: " + err);
  check(ghostane::wemm_model_name(c9) == "wemm-embedding-omni-9b",
        "Omni 9B model name is wemm-embedding-omni-9b");
  check(ghostane::wemm_function_name(c9, 64) == "wemm_ane_32l_h4096_64",
        "Omni 9B function_name is wemm_ane_32l_h4096_64");
  check(c9.linear_layers() == 24 && c9.full_attention_layers() == 8,
        "Omni 9B layer mix is 24 linear + 8 full attention");

  // Pooling rejection explicitly names wemm-embedding-omni-9b
  const auto p9 = ghostane::wemm_pooling_constraint(248077, "wemm-embedding-omni-9b");
  const auto d9 = ghostane::resolve_pooling_constraint(p9, true, ghostane::PoolingMode::kMean);
  check(!d9.ok && d9.error.find("wemm-embedding-omni-9b") != std::string::npos,
        "pooling rejection names wemm-embedding-omni-9b");

  // IndexSignature strictly separates Omni 9B from 0.9B, 3B, and non-audio 9B
  auto make_meta = [](const std::string &model) {
    ghostane::ModelMetadata m;
    m.model = model;
    m.normalization = "bf16_prefix";
    m.weight_source_sha256 = "deadbeef";
    m.profile = "ane-fp16+cpu-fp32";
    m.compute_units = "privateANE+CPU";
    m.source_dtype = "bf16-safetensors";
    m.requested_quant = "original";
    return m;
  };
  const std::string sig_omni9 = ghostane::compute_index_signature(make_meta("wemm-embedding-omni-9b"), 4096);
  const std::string sig_noaudio9 = ghostane::compute_index_signature(make_meta("wemm-embedding-9b"), 4096);
  const std::string sig_omni3 = ghostane::compute_index_signature(make_meta("wemm-embedding-omni-3b"), 4096);
  const std::string sig_omni09 = ghostane::compute_index_signature(make_meta("wemm-embedding-omni-0.9b"), 4096);
  check(sig_omni9 != sig_noaudio9, "Omni 9B IndexSignature distinct from non-audio 9B");
  check(sig_omni9 != sig_omni3, "Omni 9B IndexSignature distinct from Omni 3B");
  check(sig_omni9 != sig_omni09, "Omni 9B IndexSignature distinct from Omni 0.9B");

  // Synthetic 4-shard model with 2:1 asymmetric GDN heads (key_heads=2, value_heads=4)
  // matching Omni 9B's 16:32 ratio. Verify shard routing and repeat_interleave mapping.
  const fs::path model_dir = root / "synth_4shard_asym_gdn";
  const int H = 32, L = 4, q_heads = 4, kv_heads = 2, hd = 8, I = 64;
  const int gdn_kh = 2, gdn_vh = 4, gdn_kd = 4, gdn_vd = 4, conv_k = 4, vocab = 24;
  const int key_dim = gdn_kh * gdn_kd;      // 8
  const int val_dim = gdn_vh * gdn_vd;      // 16
  const int conv_dim = key_dim * 2 + val_dim;  // 32

  write_text(model_dir / "config.json", R"({
  "architectures": ["WeMMEmbeddingOmniModel"],
  "model_type": "qwen3_5",
  "embedding_token_id": 23,
  "embedding_dimension": 32,
  "matryoshka_dimensions": [8, 16, 32],
  "pooling_type": "LAST",
  "embedding_inference": {
    "max_tokens": 128,
    "pooling_normalization": "bf16_prefix"
  },
  "text_config": {
    "model_type": "qwen3_5_text",
    "hidden_size": 32,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 4,
    "linear_value_head_dim": 4,
    "linear_conv_kernel_dim": 4,
    "intermediate_size": 64,
    "rms_norm_eps": 1e-6,
    "vocab_size": 24,
    "hidden_act": "silu",
    "attention_bias": false,
    "attn_output_gate": true,
    "tie_word_embeddings": false,
    "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25},
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
  }
})");
  write_text(model_dir / "tokenizer.json", "{}");

  auto det = [](std::size_t n, int seed, float scale) {
    std::vector<float> v(n);
    std::uint32_t s = static_cast<std::uint32_t>(seed * 2654435761u + 29u);
    for (std::size_t i = 0; i < n; ++i) {
      s = s * 1664525u + 1013904223u;
      v[i] = (static_cast<float>((s >> 8) & 0xffffu) / 32768.0f - 1.0f) * scale;
    }
    return v;
  };

  std::vector<TensorDef> shards[4];
  int seed = 101;
  shards[0].push_back(make_bf16_tensor("model.language_model.embed_tokens.weight", {vocab, H},
                                       det(vocab * H, seed++, 0.15f)));
  for (int li = 0; li < L; ++li) {
    auto &target = shards[li];
    const std::string p = "model.language_model.layers." + std::to_string(li) + ".";
    target.push_back(make_bf16_tensor(p + "input_layernorm.weight", {H}, std::vector<float>(H, 0.0f)));
    target.push_back(make_bf16_tensor(p + "post_attention_layernorm.weight", {H}, std::vector<float>(H, 0.0f)));
    target.push_back(make_bf16_tensor(p + "mlp.gate_proj.weight", {I, H}, det(I * H, seed++, 0.05f)));
    target.push_back(make_bf16_tensor(p + "mlp.up_proj.weight", {I, H}, det(I * H, seed++, 0.05f)));
    target.push_back(make_bf16_tensor(p + "mlp.down_proj.weight", {H, I}, det(H * I, seed++, 0.05f)));
    if (li < 3) {
      std::vector<float> qkv_w = det(conv_dim * H, seed++, 0.05f);
      // Make key head 0 and key head 1 strongly distinct on layer 0 so
      // repeat_interleave ([0,0,1,1]) differs sharply from modulo ([0,1,0,1]).
      if (li == 0) {
        for (int c = 0; c < gdn_kd; ++c) qkv_w[c * H] = 1.0f;
        for (int c = 0; c < gdn_kd; ++c) qkv_w[(gdn_kd + c) * H] = -1.0f;
        for (int c = 0; c < gdn_kd; ++c) qkv_w[(key_dim + c) * H] = 1.0f;
        for (int c = 0; c < gdn_kd; ++c) qkv_w[(key_dim + gdn_kd + c) * H] = -1.0f;
      }
      target.push_back(make_bf16_tensor(p + "linear_attn.in_proj_qkv.weight", {conv_dim, H}, qkv_w));
      target.push_back(make_bf16_tensor(p + "linear_attn.in_proj_z.weight", {val_dim, H}, det(val_dim * H, seed++, 0.05f)));
      target.push_back(make_bf16_tensor(p + "linear_attn.in_proj_b.weight", {gdn_vh, H}, det(gdn_vh * H, seed++, 0.05f)));
      target.push_back(make_bf16_tensor(p + "linear_attn.in_proj_a.weight", {gdn_vh, H}, det(gdn_vh * H, seed++, 0.05f)));
      target.push_back(make_bf16_tensor(p + "linear_attn.out_proj.weight", {H, val_dim}, det(H * val_dim, seed++, 0.05f)));
      target.push_back(make_bf16_tensor(p + "linear_attn.conv1d.weight", {conv_dim, 1, conv_k}, det(conv_dim * conv_k, seed++, 0.1f)));
      target.push_back(make_bf16_tensor(p + "linear_attn.A_log", {gdn_vh}, std::vector<float>(gdn_vh, -0.5f)));
      target.push_back(make_bf16_tensor(p + "linear_attn.dt_bias", {gdn_vh}, std::vector<float>(gdn_vh, 0.0f)));
      target.push_back(make_bf16_tensor(p + "linear_attn.norm.weight", {gdn_vd}, std::vector<float>(gdn_vd, 1.0f)));
    } else {
      target.push_back(make_bf16_tensor(p + "self_attn.q_proj.weight", {q_heads * hd * 2, H}, det(q_heads * hd * 2 * H, seed++, 0.05f)));
      target.push_back(make_bf16_tensor(p + "self_attn.k_proj.weight", {kv_heads * hd, H}, det(kv_heads * hd * H, seed++, 0.05f)));
      target.push_back(make_bf16_tensor(p + "self_attn.v_proj.weight", {kv_heads * hd, H}, det(kv_heads * hd * H, seed++, 0.05f)));
      target.push_back(make_bf16_tensor(p + "self_attn.o_proj.weight", {H, q_heads * hd}, det(H * q_heads * hd, seed++, 0.05f)));
      target.push_back(make_bf16_tensor(p + "self_attn.q_norm.weight", {hd}, std::vector<float>(hd, 0.0f)));
      target.push_back(make_bf16_tensor(p + "self_attn.k_norm.weight", {hd}, std::vector<float>(hd, 0.0f)));
    }
  }
  shards[3].push_back(make_bf16_tensor("model.language_model.norm.weight", {H}, std::vector<float>(H, 0.0f)));

  ghostane::Json wmap = ghostane::Json::object();
  for (int si = 0; si < 4; ++si) {
    const std::string name = "model-0000" + std::to_string(si + 1) + "-of-00004.safetensors";
    write_safetensors_file(model_dir / name, shards[si]);
    for (const auto &t : shards[si]) wmap.set(t.name, ghostane::Json(name));
  }
  ghostane::Json index = ghostane::Json::object();
  index.set("metadata", ghostane::Json::object());
  index.set("weight_map", std::move(wmap));
  write_text(model_dir / "model.safetensors.index.json", index.dump(2));

  ghostane::SafetensorsLayout layout4;
  check(ghostane::resolve_safetensors_layout(model_dir.string(), &layout4, &err) &&
            layout4.is_sharded && layout4.shard_files.size() == 4,
        "4-shard layout resolves cleanly: " + err);
  check(ghostane::validate_wemm_model_directory(model_dir.string(), &err),
        "validate_wemm_model_directory accepts 4-shard asymmetric GDN model: " + err);

  ghostane::WemmModel model(model_dir.string());
  ghostane::WemmForwardTrace trace_full, trace_chunked;
  const std::vector<int> ids = {2, 5, 9, 13, 17, 23};
  model.forward(ids, trace_full);
  model.forward_chunked(ids, 2, trace_chunked, false);

  check(trace_full.native_embedding.size() == static_cast<std::size_t>(H),
        "4-shard asymmetric GDN native dim == 32");
  check(near(l2_norm(trace_full.native_embedding), 1.0f, 1e-2f),
        "4-shard asymmetric GDN embedding L2-normalized");
  check(cosine_similarity(trace_full.native_embedding, trace_chunked.native_embedding) >= 0.99999f,
        "4-shard asymmetric GDN forward vs forward_chunked match");
  check(trace_full.layers.size() == 4 && trace_full.layers[0].mixer.size() == static_cast<std::size_t>(ids.size() * H),
        "4-shard asymmetric GDN layer 0 mixer populated");

}

// T50: WeMM-Embedding-4B is the non-audio VL checkpoint built on the same
// 2560/32 text trunk as Omni-5B. Its HF packaging declares Qwen3.5 + auto_map
// WeMMEmbedding, omits WeMM root metadata, and derives <embedding> from
// tokenizer.json. The 4B identity must stay distinct from Omni-5B.
void test_wemm_4b_vl_config_loading(const fs::path &root) {
  std::printf("\n[T50 WeMM 4B non-audio VL config loading]\n");
  std::string layer_types;
  for (int i = 0; i < 32; ++i) {
    if (!layer_types.empty()) layer_types += ",";
    layer_types += (i % 4 == 3) ? "\"full_attention\"" : "\"linear_attention\"";
  }
  const std::string text_and_vision =
      "  \"text_config\": {\n"
      "    \"model_type\": \"qwen3_5_text\",\n"
      "    \"hidden_size\": 2560, \"num_hidden_layers\": 32,\n"
      "    \"num_attention_heads\": 16, \"num_key_value_heads\": 4, \"head_dim\": 256,\n"
      "    \"linear_num_key_heads\": 16, \"linear_num_value_heads\": 32,\n"
      "    \"linear_key_head_dim\": 128, \"linear_value_head_dim\": 128,\n"
      "    \"linear_conv_kernel_dim\": 4, \"intermediate_size\": 9216,\n"
      "    \"rms_norm_eps\": 1e-6, \"max_position_embeddings\": 262144, \"vocab_size\": 248078,\n"
      "    \"hidden_act\": \"silu\", \"attention_bias\": false, \"attn_output_gate\": true,\n"
      "    \"tie_word_embeddings\": false,\n"
      "    \"rope_parameters\": {\"rope_theta\": 10000000, \"partial_rotary_factor\": 0.25},\n"
      "    \"layer_types\": [" + layer_types + "]\n"
      "  },\n"
      "  \"vision_config\": {\n"
      "    \"model_type\": \"qwen3_5\", \"depth\": 24, \"hidden_size\": 1024, \"num_heads\": 16,\n"
      "    \"intermediate_size\": 4096, \"out_hidden_size\": 2560, \"in_channels\": 3,\n"
      "    \"patch_size\": 16, \"spatial_merge_size\": 2, \"temporal_patch_size\": 2,\n"
      "    \"num_position_embeddings\": 2304, \"hidden_act\": \"gelu_pytorch_tanh\",\n"
      "    \"deepstack_visual_indexes\": []\n"
      "  }\n";
  const std::string config_4b =
      "{\n"
      "  \"architectures\": [\"Qwen3_5ForConditionalGeneration\"],\n"
      "  \"auto_map\": {\"AutoModel\": \"modeling_wemm_embedding.WeMMEmbedding\",\n"
      "                \"AutoModelForCausalLM\": \"modeling_wemm_embedding.WeMMEmbedding\"},\n"
      "  \"model_type\": \"qwen3_5\", \"tie_word_embeddings\": false,\n"
      "  \"image_token_id\": 248056, \"video_token_id\": 248057,\n"
      "  \"vision_start_token_id\": 248053, \"vision_end_token_id\": 248054,\n"
      "  \"matryoshka_dimensions\": [64, 128, 256, 512, 1024, 2560],\n" +
      text_and_vision + "}\n";

  const fs::path dir_4b = root / "vl_4b";
  write_text(dir_4b / "config.json", config_4b);
  write_text(dir_4b / "tokenizer.json",
             R"({"added_tokens":[{"id":248044,"content":"<​|endoftext|>"},{"id":248077,"content":"<embedding>"}]})");
  check(ghostane::is_wemm_vl_config_json((dir_4b / "config.json").string()),
         "4B HF-packaged config is recognized as a WeMM VL checkpoint");

  std::string err;
  const ghostane::WemmConfig cfg = ghostane::load_wemm_config(dir_4b.string());
  check(!cfg.has_audio, "4B config sets has_audio=false");
  check(ghostane::wemm_model_name(cfg) == "wemm-embedding-4b",
        "4B loads as wemm-embedding-4b, not wemm-embedding-omni-5b");
  check(cfg.hidden_size == 2560 && cfg.num_hidden_layers == 32 && cfg.linear_layers() == 24 &&
            cfg.full_attention_layers() == 8,
        "4B text trunk geometry: 32 layers (24 GDN + 8 full attention), H=2560");
  check(cfg.linear_num_key_heads == 16 && cfg.linear_num_value_heads == 32 && cfg.head_dim == 256 &&
            cfg.num_attention_heads == 16 && cfg.num_key_value_heads == 4,
        "4B asymmetric GDN and GQA geometry preserved from config");
  check(cfg.output_dimension == 2560, "4B defaults output_dimension to hidden_size=2560");
  check(cfg.mrl_dimensions == std::vector<int>({64, 128, 256, 512, 1024, 2560}),
        "4B full MRL dimension set [64,128,256,512,1024,2560]");
  check(cfg.embedding_token_id == 248077, "4B reads <embedding> id 248077 from tokenizer.json");
  check(cfg.pooling_type == "LAST" && cfg.pooling_normalization == "bf16_prefix",
        "4B defaults to native LAST pooling with bf16_prefix normalization");
  check(cfg.max_tokens == 32768, "4B max_tokens caps 262144 positions to supported 32768 boundary");
  check(ghostane::wemm_function_name(cfg, 64) == "wemm_ane_32l_h2560_64",
        "4B function_name is wemm_ane_32l_h2560_64");
  check(ghostane::validate_wemm_config(cfg, &err), "4B config validates: " + err);
  const ghostane::WemmVideoRules &vr = cfg.video_rules;
  check(vr.sampler == ghostane::WemmVideoSampler::kQwenVlSmartNframes &&
            vr.resize_kernel == ghostane::WemmVideoResizeKernel::kTorchvisionAntialias && vr.qwen3vl_prompt &&
            vr.sample_fps == 2.0 && vr.min_frames == 4 && vr.max_frames == 768 && vr.resize_factor == 32 &&
            vr.min_pixels == 131072 && vr.max_pixels == 786432.0 &&
            vr.total_pixels == 128000.0 * 1024.0 * 0.9 && vr.max_pixels_floor == 137625 &&
            vr.processor_resize_factor == 32 && vr.processor_min_pixels == 4096 &&
            vr.processor_max_pixels == 234881024LL,
        "4B defaults select the non-audio VL Qwen3VL video rules");

  // T54i: 4B video_processor bounds/factor are checkpoint-config driven; an
  // unsupported patch*merge geometry is rejected instead of silently running.
  const fs::path dir_proc = root / "vl_4b_processor";
  write_text(dir_proc / "config.json", config_4b);
  write_text(dir_proc / "tokenizer.json",
             R"({"added_tokens":[{"id":248044,"content":"<​|endoftext|>"},{"id":248077,"content":"<embedding>"}]})");
  write_text(dir_proc / "processor_config.json",
             R"({"video_processor":{"patch_size":16,"merge_size":2,"size":{"shortest_edge":8192,"longest_edge":117440512}}})");
  const ghostane::WemmConfig proc_cfg = ghostane::load_wemm_config(dir_proc.string());
  check(proc_cfg.video_rules.processor_resize_factor == 32 &&
            proc_cfg.video_rules.processor_min_pixels == 8192 &&
            proc_cfg.video_rules.processor_max_pixels == 117440512LL,
        "4B processor_config video_processor factor/size are read into WemmVideoRules");
  const fs::path dir_badproc = root / "vl_4b_bad_processor";
  write_text(dir_badproc / "config.json", config_4b);
  write_text(dir_badproc / "tokenizer.json",
             R"({"added_tokens":[{"id":248044,"content":"<​|endoftext|>"},{"id":248077,"content":"<embedding>"}]})");
  write_text(dir_badproc / "processor_config.json",
             R"({"video_processor":{"patch_size":14,"merge_size":2,"size":{"shortest_edge":4096,"longest_edge":234881024}}})");
  bool bad_proc_threw = false;
  try {
    (void)ghostane::load_wemm_config(dir_badproc.string());
  } catch (const std::exception &) {
    bad_proc_threw = true;
  }
  check(bad_proc_threw, "4B rejects unsupported video_processor patch_size*merge_size=28");

  // Same 2560/32 trunk with the Omni architecture and an audio tower stays Omni-5B.
  const fs::path dir_omni = root / "omni_5b_same_trunk";
  write_text(dir_omni / "config.json",
             "{\n  \"architectures\": [\"WeMMEmbeddingOmniModel\"],\n"
             "  \"model_type\": \"qwen3_5\", \"embedding_token_id\": 248077, \"embedding_dimension\": 2560,\n"
             "  \"matryoshka_dimensions\": [64, 128, 256, 512, 1024, 2560],\n"
             "  \"pooling_type\": \"LAST\", \"audio_config\": {\"model_type\": \"whisper\"},\n"
             "  \"embedding_inference\": {\"pooling_normalization\": \"bf16_prefix\", \"max_tokens\": 32768},\n" +
             text_and_vision + "}\n");
  const ghostane::WemmConfig omni = ghostane::load_wemm_config(dir_omni.string());
  check(omni.has_audio && ghostane::wemm_model_name(omni) == "wemm-embedding-omni-5b",
        "same 2560/32 trunk with Omni architecture remains wemm-embedding-omni-5b");
  check(ghostane::wemm_model_name(cfg) != ghostane::wemm_model_name(omni),
        "4B and Omni-5B model identities are strictly distinct");

  ghostane::ModelMetadata m4b;
  m4b.model = ghostane::wemm_model_name(cfg);
  m4b.normalization = cfg.pooling_normalization;
  m4b.weight_source_sha256 = "4bdeadbeef";
  m4b.profile = "ane-fp16+cpu-fp32";
  m4b.compute_units = "privateANE+CPU";
  m4b.source_dtype = "bf16-safetensors";
  ghostane::ModelMetadata m5b = m4b;
  m5b.model = ghostane::wemm_model_name(omni);
  check(ghostane::index_signature_preimage(m4b, 2560).find("model=wemm-embedding-4b|dimensions=2560") !=
            std::string::npos,
        "4B IndexSignature preimage names wemm-embedding-4b and 2560 dim");
  check(ghostane::compute_index_signature(m4b, 2560) != ghostane::compute_index_signature(m5b, 2560),
        "4B and Omni-5B IndexSignatures are strictly isolated");
}

// T54j: WeMM-Embedding-9B is the non-audio 4096/32 VL checkpoint with a
// 27-block Qwen3.5 vision tower (hidden=1152, out_hidden=4096) and a
// checkpoint-specific Qwen3VL video_processor.longest_edge=25165824. Its
// identity must stay distinct from Omni-9B and its config must drive the
// shared video rules and vision geometry rather than 4B constants.
void test_wemm_9b_vl_config_loading(const fs::path &root) {
  std::printf("\n[T54j WeMM 9B non-audio VL config loading]\n");
  std::string layer_types;
  for (int i = 0; i < 32; ++i) {
    if (!layer_types.empty()) layer_types += ",";
    layer_types += (i % 4 == 3) ? "\"full_attention\"" : "\"linear_attention\"";
  }
  const std::string config_9b =
      "{\n"
      "  \"architectures\": [\"Qwen3_5ForConditionalGeneration\"],\n"
      "  \"auto_map\": {\"AutoModel\": \"modeling_wemm_embedding.WeMMEmbedding\",\n"
      "                \"AutoModelForCausalLM\": \"modeling_wemm_embedding.WeMMEmbedding\"},\n"
      "  \"model_type\": \"qwen3_5\", \"tie_word_embeddings\": false,\n"
      "  \"image_token_id\": 248056, \"video_token_id\": 248057,\n"
      "  \"vision_start_token_id\": 248053, \"vision_end_token_id\": 248054,\n"
      "  \"matryoshka_dimensions\": [64, 128, 256, 512, 1024, 2048, 4096],\n"
      "  \"text_config\": {\n"
      "    \"model_type\": \"qwen3_5_text\",\n"
      "    \"hidden_size\": 4096, \"num_hidden_layers\": 32,\n"
      "    \"num_attention_heads\": 16, \"num_key_value_heads\": 4, \"head_dim\": 256,\n"
      "    \"linear_num_key_heads\": 16, \"linear_num_value_heads\": 32,\n"
      "    \"linear_key_head_dim\": 128, \"linear_value_head_dim\": 128,\n"
      "    \"linear_conv_kernel_dim\": 4, \"intermediate_size\": 12288,\n"
      "    \"rms_norm_eps\": 1e-6, \"max_position_embeddings\": 262144, \"vocab_size\": 248078,\n"
      "    \"hidden_act\": \"silu\", \"attention_bias\": false, \"attn_output_gate\": true,\n"
      "    \"tie_word_embeddings\": false,\n"
      "    \"rope_parameters\": {\"rope_theta\": 10000000, \"partial_rotary_factor\": 0.25},\n"
      "    \"layer_types\": [" + layer_types + "]\n"
      "  },\n"
      "  \"vision_config\": {\n"
      "    \"model_type\": \"qwen3_5\", \"depth\": 27, \"hidden_size\": 1152, \"num_heads\": 16,\n"
      "    \"intermediate_size\": 4304, \"out_hidden_size\": 4096, \"in_channels\": 3,\n"
      "    \"patch_size\": 16, \"spatial_merge_size\": 2, \"temporal_patch_size\": 2,\n"
      "    \"num_position_embeddings\": 2304, \"hidden_act\": \"gelu_pytorch_tanh\",\n"
      "    \"deepstack_visual_indexes\": []\n"
      "  }\n"
      "}\n";
  const std::string processor_9b =
      R"({"video_processor":{"patch_size":16,"merge_size":2,"temporal_patch_size":2,)"
      R"("do_sample_frames":true,"fps":2,"min_frames":4,"max_frames":768,)"
      R"("resample":3,"size":{"shortest_edge":4096,"longest_edge":25165824}}})";

  const fs::path dir_9b = root / "vl_9b";
  write_text(dir_9b / "config.json", config_9b);
  write_text(dir_9b / "processor_config.json", processor_9b);
  write_text(dir_9b / "tokenizer.json",
             R"({"normalizer":{"type":"Sequence","normalizers":[{"type":"Replace","pattern":{"Regex":"\n$"},"content":""},{"type":"NFC"}]},"added_tokens":[{"id":248044,"content":"<\u200b|endoftext|>"},{"id":248077,"content":"<embedding>"}]})");
  check(ghostane::is_wemm_vl_config_json((dir_9b / "config.json").string()),
        "9B HF-packaged config is recognized as a WeMM VL checkpoint");

  std::string err;
  const ghostane::WemmConfig cfg = ghostane::load_wemm_config(dir_9b.string());
  check(!cfg.has_audio, "9B config sets has_audio=false");
  check(ghostane::wemm_model_name(cfg) == "wemm-embedding-9b",
        "9B loads as wemm-embedding-9b, distinct from wemm-embedding-omni-9b");
  check(cfg.hidden_size == 4096 && cfg.num_hidden_layers == 32 && cfg.intermediate_size == 12288 &&
            cfg.linear_layers() == 24 && cfg.full_attention_layers() == 8,
        "9B text trunk geometry: 32 layers (24 GDN + 8 full attention), H=4096, I=12288");
  check(cfg.linear_num_key_heads == 16 && cfg.linear_num_value_heads == 32 && cfg.head_dim == 256 &&
            cfg.num_attention_heads == 16 && cfg.num_key_value_heads == 4,
        "9B asymmetric GDN and GQA geometry preserved from config");
  check(cfg.output_dimension == 4096, "9B defaults output_dimension to hidden_size=4096");
  check(cfg.mrl_dimensions == std::vector<int>({64, 128, 256, 512, 1024, 2048, 4096}),
        "9B full MRL dimension set [64,128,256,512,1024,2048,4096]");
  check(cfg.embedding_token_id == 248077, "9B reads <embedding> id 248077 from tokenizer.json");
  check(cfg.pooling_type == "LAST" && cfg.pooling_normalization == "bf16_prefix",
        "9B defaults to native LAST pooling with bf16_prefix normalization");
  check(cfg.max_tokens == 32768, "9B max_tokens caps 262144 positions to supported 32768 boundary");
  check(ghostane::wemm_function_name(cfg, 64) == "wemm_ane_32l_h4096_64",
        "9B function_name is wemm_ane_32l_h4096_64");
  check(ghostane::validate_wemm_config(cfg, &err), "9B config validates: " + err);
  const ghostane::WemmVideoRules &vr = cfg.video_rules;
  check(vr.sampler == ghostane::WemmVideoSampler::kQwenVlSmartNframes &&
            vr.resize_kernel == ghostane::WemmVideoResizeKernel::kTorchvisionAntialias && vr.qwen3vl_prompt &&
            vr.sample_fps == 2.0 && vr.min_frames == 4 && vr.max_frames == 768 && vr.resize_factor == 32 &&
            vr.min_pixels == 131072 && vr.max_pixels == 786432.0 &&
            vr.total_pixels == 128000.0 * 1024.0 * 0.9 && vr.max_pixels_floor == 137625 &&
            vr.processor_resize_factor == 32 && vr.processor_min_pixels == 4096 &&
            vr.processor_max_pixels == 25165824LL,
        "9B selects VL qwen_vl_utils rules and reads video_processor stage 4096..25165824 from checkpoint");

  ghostane::WemmVisionGeometry geom;
  check(ghostane::parse_wemm_vision_config_json(dir_9b.string(), &geom, &err) && geom.depth == 27 &&
            geom.hidden_size == 1152 && geom.num_heads == 16 && geom.intermediate_size == 4304 &&
            geom.out_hidden_size == 4096 && geom.num_position_embeddings == 2304 && geom.patch_size == 16 &&
            geom.spatial_merge_size == 2 && geom.temporal_patch_size == 2 &&
            geom.weight_tensor_count() == 333 && geom.weight_bytes_fp32() == 1824041920ULL,
        "9B vision geometry is config-driven: 27 blocks H=1152 I=4304 out=4096, 333 tensors / 1824041920 FP32 bytes: " + err);

  ghostane::WemmConfig omni9 = cfg;
  omni9.architectures = "WeMMEmbeddingOmniModel";
  omni9.has_audio = true;
  check(ghostane::wemm_model_name(omni9) == "wemm-embedding-omni-9b" &&
            ghostane::wemm_model_name(omni9) != ghostane::wemm_model_name(cfg),
        "non-audio 9B and Omni-9B model identities are strictly distinct");
  ghostane::ModelMetadata m9b;
  m9b.model = ghostane::wemm_model_name(cfg);
  m9b.normalization = cfg.pooling_normalization;
  m9b.weight_source_sha256 = "9bdeadbeef";
  m9b.profile = "ane-fp16+cpu-fp32";
  m9b.compute_units = "privateANE+CPU";
  m9b.source_dtype = "bf16-safetensors";
  ghostane::ModelMetadata m9o = m9b;
  m9o.model = ghostane::wemm_model_name(omni9);
  check(ghostane::index_signature_preimage(m9b, 4096).find("model=wemm-embedding-9b|dimensions=4096") !=
            std::string::npos,
        "9B IndexSignature preimage names wemm-embedding-9b and 4096 dim");
  check(ghostane::compute_index_signature(m9b, 4096) != ghostane::compute_index_signature(m9o, 4096),
        "non-audio 9B and Omni-9B IndexSignatures are strictly isolated");
}

}  // namespace

int main() {
  const fs::path tmp = fs::temp_directory_path() / "ghostane_t46_multishard_tests";
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp, ec);
  try {
    test_wemm_config_and_naming(tmp);
    test_wemm_vl_config_loading(tmp);
    test_multishard_safetensors(tmp);
    test_synthetic_multishard_wemm_model(tmp);
    test_omni_5b_asymmetric_gdn_and_three_shards(tmp);
    test_omni_9b_identity_and_4shard_asymmetric_gdn(tmp);
    test_wemm_4b_vl_config_loading(tmp);
    test_wemm_9b_vl_config_loading(tmp);
  } catch (const std::exception &e) {
    ++g_failures;
    std::printf("EXCEPTION: %s\n", e.what());
  }
  fs::remove_all(tmp, ec);
  std::printf("\n%d checks, %d failure(s)\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
