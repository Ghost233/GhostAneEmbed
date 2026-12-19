// T54c2 unit tests: MLX multi-tower quantization-config parsing, per-tower
// media plan resolution and shared weight decoding for EmbeddingGemma 2
// vision/audio towers. Synthetic inputs only; no model assets.

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "gemma_mlx_converter.h"
#include "gemma_mlx_media.h"
#include "gemma_safetensors_converter.h"
#include "json_dom.h"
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

bool has(const std::string &text, const std::string &needle) { return text.find(needle) != std::string::npos; }

void write_file(const fs::path &path, const std::string &bytes) {
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  if (!out) {
    std::fprintf(stderr, "cannot write %s\n", path.c_str());
    std::exit(2);
  }
}

std::string temp_root() {
  static const std::string root = [] {
    const char *tmp = std::getenv("TMPDIR");
    std::string pattern = std::string(tmp ? tmp : "/tmp") + "/ghostane-t54c2-unit-XXXXXX";
    std::vector<char> buffer(pattern.begin(), pattern.end());
    buffer.push_back('\0');
    char *created = ::mkdtemp(buffer.data());
    if (created == nullptr) { std::perror("mkdtemp"); std::exit(2); }
    return std::string(created);
  }();
  return root;
}

struct TensorBlob {
  std::string name;
  std::string dtype;
  std::vector<std::int64_t> shape;
  std::string bytes;
};

std::string shape_json(const std::vector<std::int64_t> &shape) {
  std::string out = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i != 0) out += ",";
    out += std::to_string(shape[i]);
  }
  return out + "]";
}

void write_safetensors(const fs::path &path, const std::vector<TensorBlob> &tensors) {
  std::string header = "{\"__metadata__\":{\"format\":\"mlx\"}";
  std::string payload;
  for (const TensorBlob &t : tensors) {
    const std::size_t begin = payload.size();
    payload += t.bytes;
    header += ",\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":" + shape_json(t.shape) +
              ",\"data_offsets\":[" + std::to_string(begin) + "," + std::to_string(payload.size()) + "]}";
  }
  header += "}";
  const std::uint64_t header_size = header.size();
  std::string file;
  file.append(reinterpret_cast<const char *>(&header_size), sizeof(header_size));
  file += header;
  file += payload;
  write_file(path, file);
}

std::string bf16_bytes(const std::vector<float> &values) {
  std::string out;
  for (float value : values) {
    const std::uint16_t bits = ghostane::float32_to_bfloat16_bits(value);
    out.push_back(static_cast<char>(bits & 0xffu));
    out.push_back(static_cast<char>(bits >> 8));
  }
  return out;
}

void test_parse_media_quantization_config() {
  std::printf("\n[MLX multi-tower quantization config: media module inventory and per-tower overrides]\n");
  ghostane::GemmaMlxQuantizationPlan plan;
  std::string error;
  const std::string config_text =
      R"({"model_type":"embedding_gemma2","quantization":{"group_size":64,"bits":4,"mode":"affine","vision_tower.encoder.layers.0.self_attn.q_proj.linear":{"group_size":32,"bits":8,"mode":"affine"},"vision_tower.encoder.layers.0.mlp.down_proj.linear":false,"audio_tower.layers.0.self_attn.q_proj.linear":{"group_size":128,"bits":6,"mode":"affine"},"embed_audio.embedding_projection":true}})";
  ghostane::Json config = ghostane::Json::parse(config_text);
  const bool ok = ghostane::gemma_mlx_parse_quantization(config, &plan, &error);
  check(ok, "multi-tower MLX quantization config parses: " + error);
  check(plan.source_dtype == "mlx-affine-4bit-g64" && plan.modules.size() == 219 && plan.quantized_modules() == 219,
        "text-trunk plan stays 219 modules with its own source_dtype");
  check(plan.vision_tower.modules.size() == 114 && plan.audio_tower.modules.size() == 135,
        "canonical media quantizable module inventories: 114 vision + 135 audio");
  const ghostane::GemmaMlxModuleQuantization *vq = nullptr;
  const ghostane::GemmaMlxModuleQuantization *vd = nullptr;
  const ghostane::GemmaMlxModuleQuantization *vdefault = nullptr;
  for (const auto &entry : plan.vision_tower.modules) {
    if (entry.module == "vision_tower.encoder.layers.0.self_attn.q_proj.linear") vq = &entry;
    if (entry.module == "vision_tower.encoder.layers.0.mlp.down_proj.linear") vd = &entry;
    if (entry.module == "vision_tower.patch_embedder.input_proj") vdefault = &entry;
  }
  check(vq != nullptr && vq->listed && vq->quantized && vq->bits == 8 && vq->group_size == 32 && vq->mode == "affine",
        "vision per-module override records group_size=32 bits=8 affine");
  check(vd != nullptr && vd->listed && !vd->quantized,
        "vision per-module false override keeps high precision");
  check(vdefault != nullptr && !vdefault->listed && vdefault->quantized && vdefault->bits == 4 && vdefault->group_size == 64,
        "unlisted vision module carries global 4-bit g64 default rule");
  const ghostane::GemmaMlxModuleQuantization *aq = nullptr;
  const ghostane::GemmaMlxModuleQuantization *ae = nullptr;
  for (const auto &entry : plan.audio_tower.modules) {
    if (entry.module == "audio_tower.layers.0.self_attn.q_proj.linear") aq = &entry;
    if (entry.module == "embed_audio.embedding_projection") ae = &entry;
  }
  check(aq != nullptr && aq->listed && aq->quantized && aq->bits == 6 && aq->group_size == 128 && aq->mode == "affine",
        "audio per-module override records group_size=128 bits=6 affine");
  check(ae != nullptr && ae->listed && ae->quantized && ae->bits == 4 && ae->group_size == 64,
        "audio module true override uses global defaults");
  ghostane::GemmaMlxQuantizationPlan bad_vision;
  std::string bad_vision_error;
  const std::string bad_vision_text =
      R"({"model_type":"embedding_gemma2","quantization":{"group_size":64,"bits":4,"mode":"affine","vision_tower.encoder.layers.0.self_attn.bogus.linear":false}})";
  const bool bad_vision_ok = ghostane::gemma_mlx_parse_quantization(ghostane::Json::parse(bad_vision_text), &bad_vision, &bad_vision_error);
  check(!bad_vision_ok && has(bad_vision_error, "vision_tower.encoder.layers.0.self_attn.bogus.linear") &&
            has(bad_vision_error, "vision-tower quantizable module"),
        "unknown vision module key rejected naming the key and tower: " + bad_vision_error);
  ghostane::GemmaMlxQuantizationPlan bad_audio;
  std::string bad_audio_error;
  const std::string bad_audio_text =
      R"({"model_type":"embedding_gemma2","quantization":{"group_size":64,"bits":4,"mode":"affine","audio_tower.layers.0.self_attn.typo.linear":false}})";
  const bool bad_audio_ok = ghostane::gemma_mlx_parse_quantization(ghostane::Json::parse(bad_audio_text), &bad_audio, &bad_audio_error);
  check(!bad_audio_ok && has(bad_audio_error, "audio_tower.layers.0.self_attn.typo.linear") &&
            has(bad_audio_error, "audio-tower quantizable module"),
        "unknown audio module key rejected naming the key and tower: " + bad_audio_error);
}

void test_resolve_media_plan_and_shared_decode() {
  std::printf("\n[MLX media plan resolution from stored tensor dtype + shared affine decode]\n");
  const fs::path dir = fs::path(temp_root()) / "tiny-mlx";
  const std::string base_config =
      R"("architectures":["EmbeddingGemma2Model"],"model_type":"embedding_gemma2","quantization":{"group_size":64,"bits":4,"mode":"affine","audio_tower.layers.0.self_attn.q_proj.linear":{"group_size":64,"bits":4,"mode":"affine"},"audio_tower.layers.0.self_attn.k_proj.linear":false})";
  write_file(dir / "config.json", std::string("{") + base_config + "}\n");
  write_file(dir / "tokenizer.json", "{\"version\":\"1.0\"}\n");
  // q_proj: 1x64 affine 4-bit g64 (one group); q cycles 0..15, scale=0.5, bias=0.25.
  std::string packed(32, '\0');
  for (int col = 0; col < 64; ++col) {
    const unsigned q = static_cast<unsigned>(col % 16);
    const std::size_t byte_index = static_cast<std::size_t>(col * 4) >> 3;
    const unsigned shift = static_cast<unsigned>((col * 4) & 7);
    packed[byte_index] = static_cast<char>(static_cast<unsigned char>(packed[byte_index]) | (q << shift));
  }
  std::vector<float> v_values(64);
  for (int i = 0; i < 64; ++i) v_values[static_cast<std::size_t>(i)] = static_cast<float>((i % 7) - 3) * 0.5f;
  std::vector<float> k_values(64);
  for (int i = 0; i < 64; ++i) k_values[static_cast<std::size_t>(i)] = static_cast<float>((i % 5) - 2) * 0.25f;
  write_safetensors(dir / "model.safetensors", {
      {"audio_tower.layers.0.self_attn.q_proj.linear.weight", "U32", {1, 8}, packed},
      {"audio_tower.layers.0.self_attn.q_proj.linear.scales", "BF16", {1, 1}, bf16_bytes({0.5f})},
      {"audio_tower.layers.0.self_attn.q_proj.linear.biases", "BF16", {1, 1}, bf16_bytes({0.25f})},
      {"audio_tower.layers.0.self_attn.k_proj.linear.weight", "BF16", {1, 64}, bf16_bytes(k_values)},
      {"audio_tower.layers.0.self_attn.v_proj.linear.weight", "BF16", {1, 64}, bf16_bytes(v_values)},
  });
  ghostane::Json config = ghostane::Json::object();
  ghostane::GemmaMlxQuantizationPlan plan;
  std::string error;
  const bool loaded = ghostane::gemma_mlx_load_media_plan(dir.string(), &config, &plan, &error);
  check(loaded, "tiny MLX directory loads resolved media plan: " + error);
  check(!plan.vision_tower.present && plan.vision_tower.source_dtype.empty() && plan.vision_tower.quantized_modules() == 0,
        "absent vision namespace is not reported present and has no source dtype");
  check(plan.audio_tower.present && plan.audio_tower.quantized_modules() == 1 &&
            plan.audio_tower.high_precision_modules() == 2 && plan.audio_tower.source_dtype == "mlx-affine-4bit-g64",
        "audio tower resolves one listed U32 quantized module and two high-precision modules");
  ghostane::SafetensorsFile file = ghostane::SafetensorsFile::open_readonly((dir / "model.safetensors").string());
  std::vector<float> decoded;
  std::string read_error;
  const bool read_ok = ghostane::gemma_mlx_read_tensor_fp32(
      file, plan, "audio_tower.layers.0.self_attn.q_proj.linear.weight", {1, 64}, &decoded, &read_error);
  bool values_ok = read_ok && decoded.size() == 64;
  for (std::size_t i = 0; values_ok && i < 64; ++i) {
    const float want = static_cast<float>(i % 16) * 0.5f + 0.25f;
    values_ok = decoded[i] == want;
  }
  check(values_ok, "quantized audio linear weight decodes with shared affine decoder to q*scale+bias: " + read_error);
  std::vector<float> hp_values;
  read_error.clear();
  const bool hp_ok = ghostane::gemma_mlx_read_tensor_fp32(
      file, plan, "audio_tower.layers.0.self_attn.v_proj.linear.weight", {1, 64}, &hp_values, &read_error);
  check(hp_ok && hp_values == v_values, "unlisted BF16 audio weight resolves as high precision and reads unchanged: " + read_error);
  std::vector<float> k_out;
  read_error.clear();
  const bool k_ok = ghostane::gemma_mlx_read_tensor_fp32(
      file, plan, "audio_tower.layers.0.self_attn.k_proj.linear.weight", {1, 64}, &k_out, &read_error);
  check(k_ok && k_out == k_values, "explicit false override keeps stored BF16 weight high precision: " + read_error);
  std::vector<std::uint16_t> fp16_bits;
  ghostane::GemmaWeightStats stats;
  read_error.clear();
  const bool fp16_ok = ghostane::gemma_mlx_read_tensor_fp16(
      file, plan, "audio_tower.layers.0.self_attn.q_proj.linear.weight", {1, 64}, &fp16_bits, &stats, &read_error);
  bool fp16_match = fp16_ok && fp16_bits.size() == 64 && stats.weight_tensors == 1 && stats.overflow_count == 0 &&
                    stats.nonfinite_count == 0;
  for (std::size_t i = 0; fp16_match && i < 64; ++i) {
    const float want = static_cast<float>(i % 16) * 0.5f + 0.25f;
    fp16_match = fp16_bits[i] == ghostane::float32_to_float16_bits(want);
  }
  check(fp16_match, "MLX media tensor encodes decoded values to FP16 with clean stats: " + read_error);
  std::string described_dtype;
  read_error.clear();
  const bool described = ghostane::gemma_mlx_describe_tensor(
      file, plan, "audio_tower.layers.0.self_attn.q_proj.linear.weight", {1, 64}, &described_dtype, &read_error);
  check(described && described_dtype == "F32", "quantized media header describes the dequantized F32 stream: " + read_error);
  read_error.clear();
  const bool wrong_shape = ghostane::gemma_mlx_read_tensor_fp32(
      file, plan, "audio_tower.layers.0.self_attn.q_proj.linear.weight", {1, 32}, &decoded, &read_error);
  check(!wrong_shape && has(read_error, "audio_tower.layers.0.self_attn.q_proj.linear") &&
            (has(read_error, "shape") || has(read_error, "group_size")),
        "mismatched quantized media shape rejected naming module: " + read_error);

  // Listed override mismatches actual stored layout: explicit rejections.
  const fs::path mismatch_false = fs::path(temp_root()) / "mismatch-false";
  const std::string config_false =
      R"("architectures":["EmbeddingGemma2Model"],"model_type":"embedding_gemma2","quantization":{"group_size":64,"bits":4,"mode":"affine","audio_tower.layers.0.self_attn.q_proj.linear":false})";
  write_file(mismatch_false / "config.json", std::string("{") + config_false + "}\n");
  write_file(mismatch_false / "tokenizer.json", "{\"version\":\"1.0\"}\n");
  write_safetensors(mismatch_false / "model.safetensors", {
      {"audio_tower.layers.0.self_attn.q_proj.linear.weight", "U32", {1, 8}, packed},
  });
  ghostane::GemmaMlxQuantizationPlan plan_false;
  read_error.clear();
  const bool loaded_false = ghostane::gemma_mlx_load_media_plan(mismatch_false.string(), nullptr, &plan_false, &read_error);
  ghostane::SafetensorsFile file_false = ghostane::SafetensorsFile::open_readonly((mismatch_false / "model.safetensors").string());
  read_error.clear();
  const bool read_false = loaded_false && ghostane::gemma_mlx_read_tensor_fp32(
      file_false, plan_false, "audio_tower.layers.0.self_attn.q_proj.linear.weight", {1, 64}, &decoded, &read_error);
  check(!read_false && has(read_error, "audio_tower.layers.0.self_attn.q_proj.linear") &&
            (has(read_error, "does not enable quantization") || has(read_error, ".scales") || has(read_error, ".biases")), 
        "config false override vs stored U32 packed weight rejected: " + read_error);

  const fs::path mismatch_true = fs::path(temp_root()) / "mismatch-true";
  const std::string config_true =
      R"("architectures":["EmbeddingGemma2Model"],"model_type":"embedding_gemma2","quantization":{"group_size":64,"bits":4,"mode":"affine","audio_tower.layers.0.self_attn.v_proj.linear":{"group_size":64,"bits":4,"mode":"affine"}})";
  write_file(mismatch_true / "config.json", std::string("{") + config_true + "}\n");
  write_file(mismatch_true / "tokenizer.json", "{\"version\":\"1.0\"}\n");
  write_safetensors(mismatch_true / "model.safetensors", {
      {"audio_tower.layers.0.self_attn.v_proj.linear.weight", "BF16", {1, 64}, bf16_bytes(v_values)},
  });
  ghostane::GemmaMlxQuantizationPlan plan_true;
  read_error.clear();
  const bool loaded_true = ghostane::gemma_mlx_load_media_plan(mismatch_true.string(), nullptr, &plan_true, &read_error);
  ghostane::SafetensorsFile file_true = ghostane::SafetensorsFile::open_readonly((mismatch_true / "model.safetensors").string());
  read_error.clear();
  const bool read_true = loaded_true && ghostane::gemma_mlx_read_tensor_fp32(
      file_true, plan_true, "audio_tower.layers.0.self_attn.v_proj.linear.weight", {1, 64}, &decoded, &read_error);
  check(!read_true && has(read_error, "audio_tower.layers.0.self_attn.v_proj.linear") &&
            (has(read_error, "U32") || has(read_error, ".scales")),
        "config quantized override vs stored BF16 weight rejected: " + read_error);
}

void test_inspect_media_towers() {
  std::printf("\n[MLX media tower presence and explicit incomplete/mismatch diagnostics]\n");
  const std::string base =
      R"("architectures":["EmbeddingGemma2Model"],"model_type":"embedding_gemma2","vision_config":{"hidden_size":768,"num_hidden_layers":16,"num_attention_heads":12,"num_key_value_heads":12,"head_dim":64,"intermediate_size":3072,"patch_size":16,"pooling_kernel_size":3,"position_embedding_size":10240,"rope_parameters":{"rope_theta":100.0,"rope_type":"axial"},"standardize":false,"rms_norm_eps":1e-6},"audio_config":{"hidden_size":1024,"num_hidden_layers":12})";
  const std::string base_quantized = std::string("{") + base + ",\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\"}}";
  auto make_dir = [&](const std::string &name, const std::string &config_body) -> fs::path {
    const fs::path dir = fs::path(temp_root()) / name;
    write_file(dir / "config.json", config_body + "\n");
    write_file(dir / "tokenizer.json", "{\"version\":\"1.0\"}\n");
    return dir;
  };

  const fs::path text_dir = make_dir("inspect-text", base_quantized);
  write_safetensors(text_dir / "model.safetensors", {
      {"language_model.embed_tokens.weight", "BF16", {1, 2}, bf16_bytes({1.0f, 2.0f})},
  });
  ghostane::GemmaMlxMediaInspection inspection;
  std::string error;
  const bool text_ok = ghostane::inspect_gemma_mlx_media(text_dir.string(), &inspection, &error);
  check(text_ok && !inspection.vision.present && !inspection.vision.valid &&
            !inspection.audio.present && !inspection.audio.valid && inspection.vision.source_dtype.empty() &&
            inspection.audio.source_dtype.empty(),
        "text-only MLX source reports both media towers absent without inventing modalities: " + error);

  const std::string partial_vision_config =
      std::string("{") + base +
      ",\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\",\"vision_tower.patch_embedder.input_proj\":false}}";
  const fs::path partial_vision_dir = make_dir("inspect-partial-vision", partial_vision_config);
  write_safetensors(partial_vision_dir / "model.safetensors", {
      {"embed_vision.embedding_projection.weight", "BF16", {512, 768}, std::string(512ull * 768ull * 2ull, '\0')},
  });
  ghostane::GemmaMlxMediaInspection partial_vision;
  error.clear();
  const bool partial_vision_ok = ghostane::inspect_gemma_mlx_media(partial_vision_dir.string(), &partial_vision, &error);
  check(partial_vision_ok && partial_vision.vision.present && !partial_vision.vision.valid &&
            has(partial_vision.vision.first_problem, "missing tensor") &&
            has(partial_vision.vision.first_problem, "vision_tower.") && !partial_vision.audio.present,
        "partial vision namespace reported present but invalid naming missing canonical tensor: " +
            partial_vision.vision.first_problem);

  const fs::path partial_audio_dir = make_dir("inspect-partial-audio", base_quantized);
  write_safetensors(partial_audio_dir / "model.safetensors", {
      {"audio_tower.output_proj.bias", "BF16", {1536}, std::string(1536ull * 2ull, '\0')},
  });
  ghostane::GemmaMlxMediaInspection partial_audio;
  error.clear();
  const bool partial_audio_ok = ghostane::inspect_gemma_mlx_media(partial_audio_dir.string(), &partial_audio, &error);
  check(partial_audio_ok && partial_audio.audio.present && !partial_audio.audio.valid &&
            has(partial_audio.audio.first_problem, "missing tensor") &&
            (has(partial_audio.audio.first_problem, "audio_tower.") || has(partial_audio.audio.first_problem, "embed_audio.")) &&
            !partial_audio.vision.present,
        "partial audio namespace reported present but invalid naming missing canonical tensor: " +
            partial_audio.audio.first_problem);

  const std::string listed_absent =
      std::string("{") + base +
      ",\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\",\"vision_tower.patch_embedder.input_proj\":false,\"audio_tower.output_proj\":false}}";
  const fs::path listed_dir = make_dir("inspect-listed-absent", listed_absent);
  write_safetensors(listed_dir / "model.safetensors", {
      {"language_model.embed_tokens.weight", "BF16", {1, 2}, bf16_bytes({1.0f, 2.0f})},
  });
  ghostane::GemmaMlxMediaInspection listed;
  error.clear();
  const bool listed_ok = ghostane::inspect_gemma_mlx_media(listed_dir.string(), &listed, &error);
  check(!listed_ok && has(error, "config.quantization lists vision-tower module") &&
            has(error, "no vision_tower/embed_vision tensors"),
        "config naming vision quantized modules without vision weights rejected as mismatch: " + error);
  // Remove vision override -> audio listed without audio weights must be reported too.
  const std::string listed_audio_only =
      std::string("{") + base +
      ",\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\",\"audio_tower.output_proj\":false}}";
  const fs::path listed_audio_dir = make_dir("inspect-listed-audio", listed_audio_only);
  write_safetensors(listed_audio_dir / "model.safetensors", {
      {"language_model.embed_tokens.weight", "BF16", {1, 2}, bf16_bytes({1.0f, 2.0f})},
  });
  error.clear();
  const bool listed_audio_ok = ghostane::inspect_gemma_mlx_media(listed_audio_dir.string(), &listed, &error);
  check(!listed_audio_ok && has(error, "config.quantization lists audio-tower module") &&
            has(error, "no audio_tower/embed_audio tensors"),
        "config naming audio quantized modules without audio weights rejected as mismatch: " + error);
}


void test_validate_quantization_payload_values() {
  std::printf("\n[MLX media quantization metadata value scan rejects non-finite scales]\n");
  const fs::path dir = fs::path(temp_root()) / "nan-scale-mlx";
  const std::string config =
      R"({"architectures":["EmbeddingGemma2Model"],"model_type":"embedding_gemma2","quantization":{"group_size":64,"bits":4,"mode":"affine","audio_tower.layers.0.self_attn.q_proj.linear":{"group_size":64,"bits":4,"mode":"affine"}}})";
  write_file(dir / "config.json", config + "\n");
  write_file(dir / "tokenizer.json", "{\"version\":\"1.0\"}\n");
  write_safetensors(dir / "model.safetensors", {
      {"audio_tower.layers.0.self_attn.q_proj.linear.weight", "U32", {1, 8}, std::string(32, '\0')},
      {"audio_tower.layers.0.self_attn.q_proj.linear.scales", "BF16", {1, 1}, std::string("\xC0\x7F", 2)},
      {"audio_tower.layers.0.self_attn.q_proj.linear.biases", "BF16", {1, 1}, bf16_bytes({0.0f})},
  });
  ghostane::GemmaMlxQuantizationPlan plan;
  std::string error;
  const bool loaded = ghostane::gemma_mlx_load_media_plan(dir.string(), nullptr, &plan, &error);
  ghostane::SafetensorsFile file = ghostane::SafetensorsFile::open_readonly((dir / "model.safetensors").string());
  error.clear();
  const bool ok = loaded && ghostane::gemma_mlx_validate_media_quantization_values(file, plan, false, &error);
  check(!ok && has(error, "audio_tower.layers.0.self_attn.q_proj.linear.scales") && has(error, "non-finite"),
        "BF16 NaN affine scale rejected by media metadata validation: " + error);
  error.clear();
  const bool vision_ok = loaded && ghostane::gemma_mlx_validate_media_quantization_values(file, plan, true, &error);
  check(vision_ok, "vision metadata scan ignores absent vision tower: " + error);
}


void test_media_weight_source_binding() {
  std::printf("\n[MLX media weight-source binding: canonical labels and single-tower change sensitivity]\n");
  ghostane::CoreMlSourceFingerprint source;
  source.sha256 = "source-fingerprint";
  source.files = {
      {"config.json", 10, "config-sha"},
      {"model.safetensors", 100, "model-sha"},
      {"tokenizer.json", 20, "tokenizer-sha"},
  };
  ghostane::GemmaVisionResources vision;
  vision.available = true;
  vision.source = "mlx-native";
  ghostane::GemmaAudioResources audio;
  audio.available = true;
  audio.source = "mlx-native";
  std::vector<std::pair<std::string, std::string>> first;
  std::string error;
  const bool ok = ghostane::gemma_mlx_media_weight_sources(vision, audio, source, &first, &error);
  const std::vector<std::pair<std::string, std::string>> expected = {
      {"media/audio/mlx/config.json", "config-sha"},
      {"media/audio/mlx/model.safetensors", "model-sha"},
      {"media/vision/mlx/config.json", "config-sha"},
      {"media/vision/mlx/model.safetensors", "model-sha"},
  };
  check(ok && first == expected, "native vision+audio towers bind canonical MLX config/model digests: " + error);
  ghostane::CoreMlSourceFingerprint changed = source;
  changed.files[1].sha256 = "model-sha-changed";
  std::vector<std::pair<std::string, std::string>> second;
  error.clear();
  const bool ok2 = ghostane::gemma_mlx_media_weight_sources(vision, audio, changed, &second, &error);
  check(ok2 && second != first, "single shared model.safetensors change alters bound media weight sources");
  // Companion vision package + position table and audio package bind every regular file.
  const fs::path root = fs::path(temp_root()) / "media-weight-sources";
  write_file(root / "vision" / "EmbeddingGemma2Vision.mlpackage" / "Manifest.json", "{}");
  write_file(root / "vision" / "EmbeddingGemma2Vision.mlpackage" / "weights.bin", "W");
  write_file(root / "vision" / "position_embeddings.f16", "P");
  write_file(root / "audio" / "EmbeddingGemma2Audio.mlpackage" / "Manifest.json", "{}");
  ghostane::GemmaVisionResources companion_vision;
  companion_vision.available = true;
  companion_vision.source = "auto";
  companion_vision.package_path = (root / "vision" / "EmbeddingGemma2Vision.mlpackage").string();
  companion_vision.position_embeddings_path = (root / "vision" / "position_embeddings.f16").string();
  ghostane::GemmaAudioResources companion_audio;
  companion_audio.available = true;
  companion_audio.source = "explicit";
  companion_audio.package_path = (root / "audio" / "EmbeddingGemma2Audio.mlpackage").string();
  std::vector<std::pair<std::string, std::string>> companion;
  error.clear();
  const bool ok3 = ghostane::gemma_mlx_media_weight_sources(companion_vision, companion_audio, source, &companion, &error);
  bool labels_ok = ok3 && companion.size() == 4;
  auto has_label = [&](const std::string &label) {
    for (const auto &entry : companion) if (entry.first == label) return true;
    return false;
  };
  labels_ok = labels_ok && has_label("media/vision/EmbeddingGemma2Vision.mlpackage/Manifest.json") &&
              has_label("media/vision/EmbeddingGemma2Vision.mlpackage/weights.bin") &&
              has_label("media/vision/position_embeddings.f16") &&
              has_label("media/audio/EmbeddingGemma2Audio.mlpackage/Manifest.json");
  check(labels_ok, "companion packages bind all regular package files plus vision position table: " + error);
  ghostane::GemmaAudioResources none;
  std::vector<std::pair<std::string, std::string>> vision_only;
  error.clear();
  const bool ok4 = ghostane::gemma_mlx_media_weight_sources(companion_vision, none, source, &vision_only, &error);
  check(ok4 && vision_only.size() == 3, "unavailable audio tower contributes no media weight-source entries: " + error);
}


}  // namespace

int main() {
  std::printf("T54c2 Gemma MLX multi-tower unit tests\n");
  test_parse_media_quantization_config();
  test_resolve_media_plan_and_shared_decode();
  test_inspect_media_towers();
  test_validate_quantization_payload_values();
  test_media_weight_source_binding();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  std::error_code ec;
  fs::remove_all(temp_root(), ec);
  return g_failures == 0 ? 0 : 1;
}
