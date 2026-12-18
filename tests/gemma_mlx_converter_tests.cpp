// Unit tests for T17 MLX affine quantization parsing, raw dequantization
// against MLX reference fixtures, source detection/fingerprint and cache
// source_dtype/requested_quant isolation. Synthetic inputs only; no model.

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

#include "coreml_cache.h"
#include "gemma_mlx_converter.h"
#include "json_dom.h"

#ifndef GHOSTANE_T17_FIXTURE
#define GHOSTANE_T17_FIXTURE "tests/fixtures/gemma_mlx_affine_reference.json"
#endif

namespace fs = std::filesystem;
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

std::string read_file(const fs::path &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

void write_file(const fs::path &path, const std::string &bytes) {
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  if (!out) {
    std::fprintf(stderr, "cannot write %s\n", path.c_str());
    std::exit(2);
  }
}

std::vector<std::uint8_t> hex_decode(const std::string &hex) {
  std::vector<std::uint8_t> out;
  if (hex.size() % 2 != 0) return out;
  out.reserve(hex.size() / 2);
  auto nibble = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  for (std::size_t i = 0; i < hex.size(); i += 2) {
    const int hi = nibble(hex[i]);
    const int lo = nibble(hex[i + 1]);
    if (hi < 0 || lo < 0) return {};
    out.push_back(static_cast<std::uint8_t>((hi << 4) | lo));
  }
  return out;
}

std::string str(const ghostane::Json &object, const char *key) {
  const ghostane::Json *value = object.find(key);
  return value != nullptr && value->is_string() ? value->as_string() : std::string();
}

long long integer(const ghostane::Json &object, const char *key) {
  const ghostane::Json *value = object.find(key);
  return value != nullptr && value->is_number() ? static_cast<long long>(value->as_number()) : -999;
}

void test_decode_fixture() {
  std::printf("\n[MLX affine raw decode vs MLX reference fixture: 2/3/4/5/6/8-bit x group 32/64/128 + BF16/F16 scales]\n");
  ghostane::Json fixture;
  try {
    fixture = ghostane::Json::parse(read_file(GHOSTANE_T17_FIXTURE));
  } catch (const std::exception &e) {
    check(false, std::string("cannot parse MLX unit fixture: ") + e.what());
    return;
  }
  const ghostane::Json *cases = fixture.find("cases");
  check(cases != nullptr && cases->is_array() && cases->as_array().size() == 21,
        "fixture contains 18 F32 scheme cases plus BF16 x2 and F16 x1 scale-encoding cases");
  if (cases == nullptr || !cases->is_array()) return;
  int decoded = 0;
  for (const ghostane::Json &item : cases->as_array()) {
    const int bits = static_cast<int>(integer(item, "bits"));
    const int group_size = static_cast<int>(integer(item, "group_size"));
    const std::int64_t rows = integer(item, "rows");
    const std::int64_t cols = integer(item, "cols");
    const std::string encoding = str(item, "float_encoding");
    ghostane::GemmaMlxFloatEncoding enc = ghostane::GemmaMlxFloatEncoding::kF32;
    if (encoding == "BF16") enc = ghostane::GemmaMlxFloatEncoding::kBF16;
    else if (encoding == "F16") enc = ghostane::GemmaMlxFloatEncoding::kF16;
    const std::vector<std::uint8_t> packed = hex_decode(str(item, "weight_words_hex"));
    const std::vector<std::uint8_t> scales = hex_decode(str(item, "scales_hex"));
    const std::vector<std::uint8_t> biases = hex_decode(str(item, "biases_hex"));
    const ghostane::Json *expected_json = item.find("expected");
    std::vector<float> values;
    std::string error;
    const std::string label = std::to_string(bits) + "-bit g" + std::to_string(group_size) + " " + encoding;
    const bool ok = ghostane::gemma_mlx_decode_affine("language_model.layers.0.self_attn.q_proj", bits, group_size,
                                                       rows, cols, packed.data(), packed.size(), scales.data(),
                                                       scales.size(), biases.data(), biases.size(), enc, &values,
                                                       &error);
    bool match = ok && expected_json != nullptr && expected_json->is_array() &&
                 values.size() == expected_json->as_array().size() &&
                 values.size() == static_cast<std::size_t>(rows * cols);
    double max_rel = 0.0;
    if (match) {
      for (std::size_t i = 0; i < values.size(); ++i) {
        const double want = expected_json->as_array()[i].as_number();
        const double got = static_cast<double>(values[i]);
        if (!std::isfinite(got)) {
          match = false;
          break;
        }
        max_rel = std::max(max_rel, std::fabs(got - want) / std::max(1.0, std::fabs(want)));
      }
      match = match && max_rel <= 1e-5;
    }
    if (!match) std::printf("  mismatch %s: ok=%d error=%s max_rel=%.3g\n", label.c_str(), ok, error.c_str(), max_rel);
    if (match) ++decoded;
  }
  check(decoded == 21, "all 21 MLX fixture cases decode to the MLX FP32 reference values (float32 q*scale+bias, tolerance 1e-5)");

  // Rejection behaviour of the decoder seam.
  const std::vector<std::uint8_t> good_weight(16, 0);
  const std::vector<std::uint8_t> good_scale(4, 0);
  const std::vector<std::uint8_t> good_bias(4, 0);
  std::vector<float> values;
  std::string error;
  auto reject = [&](const std::string &label, int bits, int group_size, std::int64_t rows, std::int64_t cols,
                    const std::vector<std::uint8_t> &weight, const std::vector<std::uint8_t> &scales,
                    const std::vector<std::uint8_t> &biases,
                    ghostane::GemmaMlxFloatEncoding enc, const std::vector<std::string> &needles) {
    std::string decode_error;
    const bool ok = ghostane::gemma_mlx_decode_affine("language_model.layers.0.self_attn.q_proj", bits,
                                                       group_size, rows, cols, weight.data(), weight.size(),
                                                       scales.data(), scales.size(), biases.data(), biases.size(),
                                                       enc, &values, &decode_error);
    bool matched = !ok;
    for (const std::string &needle : needles) matched = matched && has(decode_error, needle);
    check(matched, label + ": " + decode_error);
  };
  reject("unsupported bits 7 rejected naming bits and module", 7, 32, 1, 32, good_weight, good_scale, good_bias,
         ghostane::GemmaMlxFloatEncoding::kF32, {"bits=7", "language_model.layers.0.self_attn.q_proj"});
  reject("unsupported bits 1 rejected", 1, 32, 1, 32, good_weight, good_scale, good_bias,
         ghostane::GemmaMlxFloatEncoding::kF32, {"bits=1", "supported bits: 2, 3, 4, 5, 6, 8"});
  reject("unsupported group_size 16 rejected naming group_size", 4, 16, 1, 32, good_weight, good_scale, good_bias,
         ghostane::GemmaMlxFloatEncoding::kF32, {"group_size=16", "supported group_size: 32, 64, 128"});
  reject("cols not divisible by group_size rejected", 4, 64, 1, 32, good_weight, good_scale, good_bias,
         ghostane::GemmaMlxFloatEncoding::kF32, {"not divisible", "group_size=64"});
  reject("truncated packed U32 weight rejected naming byte counts", 4, 32, 1, 32,
         std::vector<std::uint8_t>(12, 0), good_scale, good_bias, ghostane::GemmaMlxFloatEncoding::kF32,
         {"packed weight", "expected 16", "got 12"});
  reject("truncated scales rejected naming tensor", 4, 32, 1, 32, good_weight, std::vector<std::uint8_t>(2, 0),
         good_bias, ghostane::GemmaMlxFloatEncoding::kF32, {"scales", "expected 4", "got 2"});
  reject("truncated biases rejected naming tensor", 4, 32, 1, 32, good_weight, good_scale,
         std::vector<std::uint8_t>(3, 0), ghostane::GemmaMlxFloatEncoding::kF32, {"biases", "expected 4", "got 3"});
  std::vector<std::uint8_t> nan_scale(4, 0);
  nan_scale[0] = 0x00;
  nan_scale[1] = 0x00;
  nan_scale[2] = 0xc0;
  nan_scale[3] = 0x7f;
  reject("non-finite FP32 scale rejected naming scales tensor", 4, 32, 1, 32, good_weight, nan_scale, good_bias,
         ghostane::GemmaMlxFloatEncoding::kF32, {"non-finite", ".scales"});
  std::vector<std::uint8_t> inf_bias(4, 0);
  inf_bias[0] = 0x00;
  inf_bias[1] = 0x00;
  inf_bias[2] = 0x80;
  inf_bias[3] = 0x7f;
  reject("non-finite FP32 bias rejected naming biases tensor", 4, 32, 1, 32, good_weight, good_scale, inf_bias,
         ghostane::GemmaMlxFloatEncoding::kF32, {"non-finite", ".biases"});
}

ghostane::Json parse_or_throw(const std::string &text) { return ghostane::Json::parse(text); }

void test_quantization_config() {
  std::printf("\n[MLX quantization config parsing: 2/3/4/5/6/8-bit x group 32/64/128 and per-module overrides]\n");
  bool all_ok = true;
  int accepted = 0;
  for (const int bits : {2, 3, 4, 5, 6, 8}) {
    for (const int group_size : {32, 64, 128}) {
      const std::string text = "{\"quantization\":{\"group_size\":" + std::to_string(group_size) +
                               ",\"bits\":" + std::to_string(bits) + ",\"mode\":\"affine\"}}";
      ghostane::GemmaMlxQuantizationPlan plan;
      std::string error;
      const bool ok = ghostane::gemma_mlx_parse_quantization(parse_or_throw(text), &plan, &error);
      const std::string want = "mlx-affine-" + std::to_string(bits) + "bit-g" + std::to_string(group_size);
      const bool valid = ok && plan.source_dtype == want && plan.default_bits == bits &&
                         plan.default_group_size == group_size && plan.mode == "affine" &&
                         plan.modules.size() == 219 && plan.quantized_modules() == 219 &&
                         plan.modules.front().module == "language_model.embed_tokens" &&
                         plan.modules.back().module == "language_model.layers.23.ple_block.per_layer_projection";
      if (!valid) {
        std::printf("  %d-bit g%d invalid: ok=%d dtype=%s error=%s\n", bits, group_size, ok,
                    plan.source_dtype.c_str(), error.c_str());
        all_ok = false;
      }
      if (valid) ++accepted;
    }
  }
  check(all_ok && accepted == 18, "all 18 bit/group_size combinations accepted with expected source_dtype and 219 quantizable modules");

  {
    ghostane::GemmaMlxQuantizationPlan plan;
    std::string error;
    const std::string text =
        "{\"quantization_config\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\"},"
        "\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\"}}";
    const bool ok = ghostane::gemma_mlx_parse_quantization(parse_or_throw(text), &plan, &error);
    check(ok && plan.source_dtype == "mlx-affine-4bit-g64", "equal quantization and quantization_config alias accepted: " + error);
  }
  {
    ghostane::GemmaMlxQuantizationPlan plan;
    std::string error;
    const std::string text =
        "{\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\"},"
        "\"quantization_config\":{\"group_size\":64,\"bits\":8,\"mode\":\"affine\"}}";
    check(!ghostane::gemma_mlx_parse_quantization(parse_or_throw(text), &plan, &error) &&
              has(error, "disagree"),
          "conflicting quantization and quantization_config alias rejected: " + error);
  }
  {
    ghostane::GemmaMlxQuantizationPlan plan;
    std::string error;
    const std::string text =
        "{\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\","
        "\"language_model.embed_tokens\":false,"
        "\"language_model.layers.0.self_attn.k_proj\":false,"
        "\"language_model.layers.0.self_attn.q_proj\":{\"group_size\":32,\"bits\":6,\"mode\":\"affine\"},"
        "\"language_model.layers.0.self_attn.v_proj\":true,"
        "\"language_model.layers.1.mlp.gate_proj\":{\"group_size\":128,\"bits\":8,\"mode\":\"affine\"}}}";
    const bool ok = ghostane::gemma_mlx_parse_quantization(parse_or_throw(text), &plan, &error);
    auto find = [&](const std::string &module) -> const ghostane::GemmaMlxModuleQuantization * {
      for (const auto &entry : plan.modules) if (entry.module == module) return &entry;
      return nullptr;
    };
    const auto *embed = find("language_model.embed_tokens");
    const auto *k = find("language_model.layers.0.self_attn.k_proj");
    const auto *q = find("language_model.layers.0.self_attn.q_proj");
    const auto *v = find("language_model.layers.0.self_attn.v_proj");
    const auto *gate = find("language_model.layers.1.mlp.gate_proj");
    const auto *other = find("language_model.layers.2.mlp.gate_proj");
    const bool valid = ok && plan.source_dtype == "mlx-affine-mixed" && plan.quantized_modules() == 217 &&
                       embed && embed->listed && !embed->quantized && !embed->listed == false &&
                       k && k->listed && !k->quantized && q && q->listed && q->quantized && q->bits == 6 &&
                       q->group_size == 32 && v && v->listed && v->quantized && v->bits == 4 &&
                       v->group_size == 64 && gate && gate->listed && gate->quantized && gate->bits == 8 &&
                       gate->group_size == 128 && other && !other->listed && other->quantized &&
                       other->bits == 4 && other->group_size == 64;
    check(valid, "per-module false/true/object overrides recorded with bits and group_size; mixed source_dtype: " + error);
  }
  {
    ghostane::GemmaMlxQuantizationPlan plan;
    std::string error;
    const std::string text =
        "{\"quantization\":{\"group_size\":64,\"bits\":4,"
        "\"language_model.embed_tokens\":false,"
        "\"language_model.layers.0.self_attn.q_proj\":true}}";
    const bool ok = ghostane::gemma_mlx_parse_quantization(parse_or_throw(text), &plan, &error);
    const auto &first = plan.modules.front();
    check(ok && plan.source_dtype == "mlx-affine-4bit-g64" && plan.quantized_modules() == 218 && first.listed &&
              !first.quantized,
          "uniform scheme with one disabled module stays mlx-affine-4bit-g64 (list override recorded): " + error);
  }

  struct BadCase { const char *label; std::string text; std::vector<std::string> needles; };
  const std::vector<BadCase> bad = {
      {"missing quantization rejected", "{\"model_type\":\"embedding_gemma2\"}", {"quantization"}},
      {"non-object quantization rejected", "{\"quantization\":true}", {"quantization", "object"}},
      {"bits=1 rejected with supported list",
       "{\"quantization\":{\"group_size\":64,\"bits\":1,\"mode\":\"affine\"}}",
       {"bits=1", "2, 3, 4, 5, 6, 8"}},
      {"bits=7 rejected", "{\"quantization\":{\"group_size\":64,\"bits\":7,\"mode\":\"affine\"}}", {"bits=7"}},
      {"non-integer bits rejected", "{\"quantization\":{\"group_size\":64,\"bits\":4.5,\"mode\":\"affine\"}}",
       {"bits", "integer"}},
      {"string bits rejected", "{\"quantization\":{\"group_size\":64,\"bits\":\"4\",\"mode\":\"affine\"}}",
       {"bits", "integer"}},
      {"missing bits rejected", "{\"quantization\":{\"group_size\":64,\"mode\":\"affine\"}}", {"bits", "missing"}},
      {"group_size=16 rejected", "{\"quantization\":{\"group_size\":16,\"bits\":4,\"mode\":\"affine\"}}",
       {"group_size=16", "32, 64, 128"}},
      {"group_size=256 rejected", "{\"quantization\":{\"group_size\":256,\"bits\":4,\"mode\":\"affine\"}}",
       {"group_size=256"}},
      {"group_size 0 rejected", "{\"quantization\":{\"group_size\":0,\"bits\":4,\"mode\":\"affine\"}}",
       {"group_size=0"}},
      {"missing group_size rejected", "{\"quantization\":{\"bits\":4,\"mode\":\"affine\"}}",
       {"group_size", "missing"}},
      {"mode mxfp4 rejected", "{\"quantization\":{\"group_size\":32,\"bits\":4,\"mode\":\"mxfp4\"}}",
       {"mode 'mxfp4'", "affine"}},
      {"mode nvfp4 rejected", "{\"quantization\":{\"group_size\":16,\"bits\":4,\"mode\":\"nvfp4\"}}",
       {"mode 'nvfp4'", "affine"}},
      {"unknown module override rejected",
       "{\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\","
       "\"language_model.layers.0.self_attn.typo_proj\":false}}",
       {"language_model.layers.0.self_attn.typo_proj", "not an EmbeddingGemma 2 text-trunk quantizable module"}},
      {"override missing bits rejected",
       "{\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\","
       "\"language_model.layers.0.self_attn.q_proj\":{\"group_size\":32,\"mode\":\"affine\"}}}",
       {"layers.0.self_attn.q_proj", "bits", "missing"}},
      {"override invalid group_size rejected",
       "{\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\","
       "\"language_model.layers.0.self_attn.q_proj\":{\"group_size\":16,\"bits\":6,\"mode\":\"affine\"}}}",
       {"layers.0.self_attn.q_proj", "group_size=16"}},
      {"override non-affine mode rejected",
       "{\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\","
       "\"language_model.layers.0.self_attn.q_proj\":{\"group_size\":32,\"bits\":4,\"mode\":\"mxfp4\"}}}",
       {"layers.0.self_attn.q_proj", "mode 'mxfp4'"}},
      {"override invalid type rejected",
       "{\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\","
       "\"language_model.layers.0.self_attn.q_proj\":\"yes\"}}",
       {"layers.0.self_attn.q_proj", "false, true, or an object"}},
  };
  {
    std::string disabled = "{\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\"";
    const std::vector<std::string> globals = {"language_model.embed_tokens", "language_model.embedding_projection",
                                              "language_model.ple.per_layer_model_projection"};
    const std::vector<std::string> suffixes = {
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj",
        "mlp.up_proj", "mlp.down_proj", "ple_block.per_layer_input_gate", "ple_block.per_layer_projection"};
    for (const std::string &module : globals) disabled += ",\"" + module + "\":false";
    for (int layer = 0; layer < 24; ++layer) {
      for (const std::string &suffix : suffixes) {
        disabled += ",\"language_model.layers." + std::to_string(layer) + "." + suffix + "\":false";
      }
    }
    disabled += "}}";
    ghostane::GemmaMlxQuantizationPlan plan;
    std::string error;
    const bool rejected = !ghostane::gemma_mlx_parse_quantization(parse_or_throw(disabled), &plan, &error);
    check(rejected && has(error, "no EmbeddingGemma 2 text-trunk module as quantized") && plan.quantized_modules() == 0,
          "config disabling all 219 quantizable modules rejected: " + error);
  }
  for (const BadCase &item : bad) {
    ghostane::GemmaMlxQuantizationPlan plan;
    std::string error;
    const bool rejected = !ghostane::gemma_mlx_parse_quantization(parse_or_throw(item.text), &plan, &error);
    bool named = rejected;
    for (const std::string &needle : item.needles) named = named && has(error, needle);
    check(named, std::string(item.label) + ": " + error);
  }
}

void test_detection_fingerprint_cache(const fs::path &temp) {
  std::printf("\n[MLX directory detection, fingerprint and cache source_dtype/requested_quant isolation]\n");
  const fs::path dir = temp / "mlx-gemma";
  write_file(dir / "config.json",
             "{\"architectures\":[\"EmbeddingGemma2Model\"],\"model_type\":\"embedding_gemma2\","
             "\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\"}}\n");
  write_file(dir / "model.safetensors", "placeholder-weights");
  write_file(dir / "tokenizer.json", "{\"version\":\"1.0\"}\n");
  check(ghostane::looks_like_gemma_mlx_directory(dir.string()), "MLX Gemma directory with quantization config detected");
  const fs::path raw = temp / "raw-gemma";
  write_file(raw / "config.json", "{\"architectures\":[\"EmbeddingGemma2Model\"],\"model_type\":\"embeddinggemma2\"}\n");
  write_file(raw / "model.safetensors", "x");
  write_file(raw / "tokenizer.json", "y");
  check(!ghostane::looks_like_gemma_mlx_directory(raw.string()), "raw safetensors Gemma directory without quantization is not MLX mode");
  check(!ghostane::looks_like_gemma_mlx_directory((temp / "absent").string()), "missing directory is not MLX mode");
  const fs::path package = temp / "package-gemma";
  write_file(package / "config.json",
             "{\"architectures\":[\"EmbeddingGemma2Model\"],\"quantization\":{\"group_size\":64,\"bits\":4}}\n");
  fs::create_directories(package / "EmbeddingGemma2Text.mlpackage");
  check(!ghostane::looks_like_gemma_mlx_directory(package.string()), "directory carrying a Core ML package is not MLX mode");

  ghostane::CoreMlSourceFingerprint first;
  std::string error;
  check(ghostane::compute_gemma_mlx_source_fingerprint(dir.string(), &first, &error),
        "MLX source fingerprint succeeds: " + error);
  check(first.files.size() == 3 && first.sha256.size() == 64, "MLX fingerprint covers config/model/tokenizer files");
  ghostane::CoreMlSourceFingerprint second;
  error.clear();
  check(ghostane::compute_gemma_mlx_source_fingerprint(dir.string(), &second, &error) && second.sha256 == first.sha256 &&
            second.files == first.files,
        "MLX source fingerprint is deterministic");
  write_file(dir / "tokenizer.json", "{\"version\":\"2.0\"}\n");
  ghostane::CoreMlSourceFingerprint changed;
  error.clear();
  check(ghostane::compute_gemma_mlx_source_fingerprint(dir.string(), &changed, &error) && changed.sha256 != first.sha256,
        "changing tokenizer.json changes the MLX source fingerprint");
  write_file(dir / "tokenizer.json", "{\"version\":\"1.0\"}\n");
  fs::remove(dir / "config.json");
  ghostane::CoreMlSourceFingerprint missing;
  error.clear();
  check(!ghostane::compute_gemma_mlx_source_fingerprint(dir.string(), &missing, &error) && has(error, "config.json"),
        "missing MLX config.json rejected with clear diagnostic");

  ghostane::CoreMlSourceFingerprint source;
  source.sha256 = std::string(64, 'a');
  ghostane::CoreMlCacheConfig config;
  config.source_dtype = "mlx-affine-4bit-g64";
  config.requested_quant = "original";
  const std::string k4 = ghostane::compute_coreml_cache_key(source, config);
  ghostane::CoreMlCacheConfig eight = config;
  eight.source_dtype = "mlx-affine-8bit-g64";
  const std::string k8 = ghostane::compute_coreml_cache_key(source, eight);
  ghostane::CoreMlCacheConfig mixed = config;
  mixed.source_dtype = "mlx-affine-mixed";
  const std::string km = ghostane::compute_coreml_cache_key(source, mixed);
  ghostane::CoreMlCacheConfig fp16 = config;
  fp16.requested_quant = "fp16";
  const std::string kf = ghostane::compute_coreml_cache_key(source, fp16);
  check(k4.size() == 64 && k4 != k8 && k4 != km && k8 != km && k4 != kf && k8 != kf &&
            !ghostane::compute_coreml_cache_key(source, config).empty(),
        "cache keys isolate MLX source_dtype (4bit/8bit/mixed) and requested_quant (original/fp16)");
  auto config_document = ghostane::coreml_manifest_to_json(ghostane::CoreMlCacheManifest{});
  (void)config_document;
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const char *tmpdir = std::getenv("TMPDIR");
  std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/ghostane-t17-unit-XXXXXX";
  std::vector<char> buffer(pattern.begin(), pattern.end());
  buffer.push_back('\0');
  char *created = ::mkdtemp(buffer.data());
  if (created == nullptr) {
    std::perror("mkdtemp");
    return 2;
  }
  const fs::path temp(created);
  test_decode_fixture();
  test_quantization_config();
  test_detection_fingerprint_cache(temp);
  std::error_code ec;
  fs::remove_all(temp, ec);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
