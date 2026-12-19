// Unit tests for T17 MLX affine quantization parsing, raw dequantization
// against MLX reference fixtures, T18a MLX MXFP4/MXFP8 parsing and mixed-mode
// overrides, T18b MLX NVFP4 (FP4 E2M1, group_size=16, FP8 E4M3FN group scales,
// optional F32 global_scale) parsing and raw dequantization against MLX
// fixtures, source detection/fingerprint and cache source_dtype/requested_quant
// isolation. Synthetic inputs only; no model.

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
#include <limits>
#include <string>
#include <vector>

#include "coreml_cache.h"
#include "gemma_mlx_converter.h"
#include "json_dom.h"

#ifndef GHOSTANE_T17_FIXTURE
#define GHOSTANE_T17_FIXTURE "tests/fixtures/gemma_mlx_affine_reference.json"
#endif
#ifndef GHOSTANE_T18A_FIXTURE
#define GHOSTANE_T18A_FIXTURE "tests/fixtures/gemma_mlx_mxfp_reference.json"
#endif
#ifndef GHOSTANE_T18B_FIXTURE
#define GHOSTANE_T18B_FIXTURE "tests/fixtures/gemma_mlx_nvfp4_reference.json"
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
      {"unknown mode mxfp3 rejected",
       "{\"quantization\":{\"group_size\":32,\"bits\":4,\"mode\":\"mxfp3\"}}",
       {"mode 'mxfp3'", "supported modes: affine, mxfp4, mxfp8, nvfp4"}},
      {"nvfp4 bits=8 rejected naming mode and required bits",
       "{\"quantization\":{\"group_size\":16,\"bits\":8,\"mode\":\"nvfp4\"}}",
       {"nvfp4", "bits=4", "got bits=8"}},
      {"nvfp4 group_size=32 rejected naming mode and required group_size",
       "{\"quantization\":{\"group_size\":32,\"bits\":4,\"mode\":\"nvfp4\"}}",
       {"nvfp4", "group_size=16", "got group_size=32"}},
      {"global_scale=true on affine rejected naming field",
       "{\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\",\"global_scale\":true}}",
       {"global_scale", "only supported for MLX nvfp4"}},
      {"non-boolean global_scale rejected naming field",
       "{\"quantization\":{\"group_size\":16,\"bits\":4,\"mode\":\"nvfp4\",\"global_scale\":\"yes\"}}",
       {"config.quantization.global_scale", "boolean"}},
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
      {"override nvfp4 wrong group_size rejected naming module",
       "{\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\","
       "\"language_model.layers.0.self_attn.q_proj\":{\"group_size\":32,\"bits\":4,\"mode\":\"nvfp4\"}}}",
       {"layers.0.self_attn.q_proj", "nvfp4", "group_size=16", "got group_size=32"}},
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

void test_mxfp_quantization_config() {
  std::printf("\n[T18a MLX MXFP4/MXFP8 quantization config parsing, per-module overrides including mixed affine and false]\n");
  {
    const std::string text = "{\"quantization\":{\"group_size\":32,\"bits\":4,\"mode\":\"mxfp4\"}}";
    ghostane::GemmaMlxQuantizationPlan plan;
    std::string error;
    const bool ok = ghostane::gemma_mlx_parse_quantization(parse_or_throw(text), &plan, &error);
    bool modules_ok = plan.modules.size() == 219 && plan.quantized_modules() == 219;
    for (const auto &entry : plan.modules) {
      modules_ok = modules_ok && entry.quantized && entry.mode == "mxfp4" && entry.bits == 4 && entry.group_size == 32;
    }
    check(ok && plan.source_dtype == "mlx-mxfp4-g32" && plan.mode == "mxfp4" && plan.default_bits == 4 &&
              plan.default_group_size == 32 && modules_ok,
          "mxfp4 group_size=32 bits=4 accepted: source_dtype=mlx-mxfp4-g32, 219 modules with mode=mxfp4/bits=4/g32: " + error);
  }
  {
    const std::string text = "{\"quantization\":{\"group_size\":32,\"bits\":8,\"mode\":\"mxfp8\"}}";
    ghostane::GemmaMlxQuantizationPlan plan;
    std::string error;
    const bool ok = ghostane::gemma_mlx_parse_quantization(parse_or_throw(text), &plan, &error);
    bool modules_ok = plan.modules.size() == 219 && plan.quantized_modules() == 219;
    for (const auto &entry : plan.modules) {
      modules_ok = modules_ok && entry.quantized && entry.mode == "mxfp8" && entry.bits == 8 && entry.group_size == 32;
    }
    check(ok && plan.source_dtype == "mlx-mxfp8-g32" && plan.mode == "mxfp8" && plan.default_bits == 8 &&
              plan.default_group_size == 32 && modules_ok,
          "mxfp8 group_size=32 bits=8 accepted: source_dtype=mlx-mxfp8-g32, 219 modules with mode=mxfp8/bits=8/g32: " + error);
  }
  {
    const std::string text =
        "{\"quantization_config\":{\"group_size\":32,\"bits\":4,\"mode\":\"mxfp4\"},"
        "\"quantization\":{\"group_size\":32,\"bits\":4,\"mode\":\"mxfp4\"}}";
    ghostane::GemmaMlxQuantizationPlan plan;
    std::string error;
    const bool ok = ghostane::gemma_mlx_parse_quantization(parse_or_throw(text), &plan, &error);
    check(ok && plan.source_dtype == "mlx-mxfp4-g32", "equal quantization and quantization_config alias accepted for mxfp4: " + error);
  }
  {
    // Default mxfp4-g32 with mixed per-module overrides: false high-precision
    // retention, true explicit default, mxfp8-g32, and affine g32/g64 overrides.
    const std::string text =
        "{\"quantization\":{\"group_size\":32,\"bits\":4,\"mode\":\"mxfp4\","
        "\"language_model.embed_tokens\":false,"
        "\"language_model.layers.0.self_attn.v_proj\":false,"
        "\"language_model.embedding_projection\":{\"group_size\":32,\"bits\":8,\"mode\":\"mxfp8\"},"
        "\"language_model.layers.0.self_attn.q_proj\":true,"
        "\"language_model.layers.0.self_attn.k_proj\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\"},"
        "\"language_model.ple.per_layer_model_projection\":{\"group_size\":32,\"bits\":4,\"mode\":\"affine\"}}}";
    ghostane::GemmaMlxQuantizationPlan plan;
    std::string error;
    const bool ok = ghostane::gemma_mlx_parse_quantization(parse_or_throw(text), &plan, &error);
    auto find = [&](const std::string &module) -> const ghostane::GemmaMlxModuleQuantization * {
      for (const auto &entry : plan.modules) if (entry.module == module) return &entry;
      return nullptr;
    };
    const auto *embed = find("language_model.embed_tokens");
    const auto *v = find("language_model.layers.0.self_attn.v_proj");
    const auto *proj = find("language_model.embedding_projection");
    const auto *q = find("language_model.layers.0.self_attn.q_proj");
    const auto *k = find("language_model.layers.0.self_attn.k_proj");
    const auto *ple = find("language_model.ple.per_layer_model_projection");
    const auto *other = find("language_model.layers.1.mlp.gate_proj");
    const bool valid = ok && plan.source_dtype == "mlx-mxfp-mixed" && plan.quantized_modules() == 217 &&
                       embed && embed->listed && !embed->quantized && v && v->listed && !v->quantized &&
                       proj && proj->listed && proj->quantized && proj->mode == "mxfp8" && proj->bits == 8 && proj->group_size == 32 &&
                       q && q->listed && q->quantized && q->mode == "mxfp4" && q->bits == 4 && q->group_size == 32 &&
                       k && k->listed && k->quantized && k->mode == "affine" && k->bits == 4 && k->group_size == 64 &&
                       ple && ple->listed && ple->quantized && ple->mode == "affine" && ple->bits == 4 && ple->group_size == 32 &&
                       other && !other->listed && other->quantized && other->mode == "mxfp4" && other->bits == 4 && other->group_size == 32;
    check(valid, "mxfp4 default with false/true/mxfp8/affine overrides yields source_dtype=mlx-mxfp-mixed and per-module modes: " + error);
  }
  {
    const std::string text =
        "{\"quantization\":{\"group_size\":32,\"bits\":4,\"mode\":\"mxfp4\","
        "\"language_model.embed_tokens\":false}}";
    ghostane::GemmaMlxQuantizationPlan plan;
    std::string error;
    const bool ok = ghostane::gemma_mlx_parse_quantization(parse_or_throw(text), &plan, &error);
    check(ok && plan.source_dtype == "mlx-mxfp4-g32" && plan.quantized_modules() == 218 &&
              plan.modules.front().listed && !plan.modules.front().quantized,
          "uniform mxfp4 with one false high-precision override stays mlx-mxfp4-g32: " + error);
  }
  {
    const std::string text =
        "{\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\","
        "\"language_model.layers.0.self_attn.q_proj\":{\"group_size\":32,\"bits\":4,\"mode\":\"mxfp4\"}}}";
    ghostane::GemmaMlxQuantizationPlan plan;
    std::string error;
    const bool ok = ghostane::gemma_mlx_parse_quantization(parse_or_throw(text), &plan, &error);
    check(ok && plan.source_dtype == "mlx-mxfp-mixed" && plan.quantized_modules() == 219 &&
              plan.modules.front().mode == "affine",
          "affine default with one mxfp4 per-module override yields mlx-mxfp-mixed: " + error);
  }
  {
    const std::string text =
        "{\"quantization\":{\"group_size\":32,\"bits\":8,\"mode\":\"mxfp8\","
        "\"language_model.layers.0.mlp.gate_proj\":{\"group_size\":32,\"bits\":4,\"mode\":\"mxfp4\"}}}";
    ghostane::GemmaMlxQuantizationPlan plan;
    std::string error;
    const bool ok = ghostane::gemma_mlx_parse_quantization(parse_or_throw(text), &plan, &error);
    check(ok && plan.source_dtype == "mlx-mxfp-mixed" && plan.quantized_modules() == 219,
          "mxfp8 default with one mxfp4 per-module override yields mlx-mxfp-mixed: " + error);
  }

  struct BadCase { const char *label; std::string text; std::vector<std::string> needles; };
  const std::vector<BadCase> bad = {
      {"mxfp4 bits=8 rejected naming mode and required bits",
       "{\"quantization\":{\"group_size\":32,\"bits\":8,\"mode\":\"mxfp4\"}}",
       {"mxfp4", "bits=4", "got bits=8"}},
      {"mxfp8 bits=4 rejected naming mode and required bits",
       "{\"quantization\":{\"group_size\":32,\"bits\":4,\"mode\":\"mxfp8\"}}",
       {"mxfp8", "bits=8", "got bits=4"}},
      {"mxfp4 group_size=64 rejected naming mode and required group_size",
       "{\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"mxfp4\"}}",
       {"mxfp4", "group_size=32", "got group_size=64"}},
      {"mxfp8 group_size=16 rejected naming mode and required group_size",
       "{\"quantization\":{\"group_size\":16,\"bits\":8,\"mode\":\"mxfp8\"}}",
       {"mxfp8", "group_size=32", "got group_size=16"}},
      {"missing bits with mxfp4 rejected",
       "{\"quantization\":{\"group_size\":32,\"mode\":\"mxfp4\"}}",
       {"bits", "missing"}},
      {"missing group_size with mxfp8 rejected",
       "{\"quantization\":{\"bits\":8,\"mode\":\"mxfp8\"}}",
       {"group_size", "missing"}},
      {"mxfp4 override with bits=8 rejected naming module",
       "{\"quantization\":{\"group_size\":32,\"bits\":4,\"mode\":\"mxfp4\","
       "\"language_model.layers.0.self_attn.q_proj\":{\"group_size\":32,\"bits\":8,\"mode\":\"mxfp4\"}}}",
       {"layers.0.self_attn.q_proj", "mxfp4", "bits=4", "got bits=8"}},
      {"mxfp8 override with group_size=64 rejected naming module",
       "{\"quantization\":{\"group_size\":32,\"bits\":4,\"mode\":\"mxfp4\","
       "\"language_model.layers.0.self_attn.q_proj\":{\"group_size\":64,\"bits\":8,\"mode\":\"mxfp8\"}}}",
       {"layers.0.self_attn.q_proj", "mxfp8", "group_size=32", "got group_size=64"}},
      {"nvfp4 override with bits=8 rejected naming module",
       "{\"quantization\":{\"group_size\":32,\"bits\":4,\"mode\":\"mxfp4\","
       "\"language_model.layers.0.self_attn.q_proj\":{\"group_size\":16,\"bits\":8,\"mode\":\"nvfp4\"}}}",
       {"layers.0.self_attn.q_proj", "nvfp4", "bits=4", "got bits=8"}},
      {"mxfp override with unknown extra field rejected",
       "{\"quantization\":{\"group_size\":32,\"bits\":4,\"mode\":\"mxfp4\","
       "\"language_model.layers.0.self_attn.q_proj\":{\"group_size\":32,\"bits\":8,\"mode\":\"mxfp8\",\"scale_dtype\":\"F32\"}}}",
       {"layers.0.self_attn.q_proj", "unsupported field 'scale_dtype'"}},
      {"invalid override type under mxfp4 rejected",
       "{\"quantization\":{\"group_size\":32,\"bits\":4,\"mode\":\"mxfp4\","
       "\"language_model.layers.0.self_attn.q_proj\":\"yes\"}}",
       {"layers.0.self_attn.q_proj", "false, true, or an object"}},
  };
  for (const BadCase &item : bad) {
    ghostane::GemmaMlxQuantizationPlan plan;
    std::string error;
    const bool rejected = !ghostane::gemma_mlx_parse_quantization(parse_or_throw(item.text), &plan, &error);
    bool named = rejected;
    for (const std::string &needle : item.needles) named = named && has(error, needle);
    check(named, std::string(item.label) + ": " + error);
  }
  {
    std::string disabled = "{\"quantization\":{\"group_size\":32,\"bits\":4,\"mode\":\"mxfp4\"";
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
          "mxfp4 config disabling all 219 quantizable modules rejected: " + error);
  }
}

void test_mxfp_decode_fixture() {
  std::printf("\n[T18a MLX MXFP4/MXFP8 raw decode vs MLX fixture: E2M1/E4M3 codes, UE8M0 shared scales]\n");
  ghostane::Json fixture;
  try {
    fixture = ghostane::Json::parse(read_file(GHOSTANE_T18A_FIXTURE));
  } catch (const std::exception &e) {
    check(false, std::string("cannot parse MXFP unit fixture: ") + e.what());
    return;
  }
  const ghostane::Json *cases = fixture.find("cases");
  check(cases != nullptr && cases->is_array() && cases->as_array().size() == 10,
        "MXFP fixture contains 10 cases (mxfp4/mxfp8 quantized + raw E2M1 all codes + raw E4M3 all finite codes + E8M0 scale tables)");
  if (cases == nullptr || !cases->is_array()) return;
  int decoded = 0;
  for (const ghostane::Json &item : cases->as_array()) {
    const std::string mode = str(item, "mode");
    const std::string name = str(item, "name");
    const int bits = static_cast<int>(integer(item, "bits"));
    const int group_size = static_cast<int>(integer(item, "group_size"));
    const std::int64_t rows = integer(item, "rows");
    const std::int64_t cols = integer(item, "cols");
    const std::vector<std::uint8_t> packed = hex_decode(str(item, "weight_words_hex"));
    const std::vector<std::uint8_t> scales = hex_decode(str(item, "scales_hex"));
    const ghostane::Json *expected_json = item.find("expected");
    std::vector<float> values;
    std::string error;
    const bool ok = ghostane::gemma_mlx_decode_mxfp("language_model.layers.0.self_attn.q_proj", mode, bits,
                                                    group_size, rows, cols, packed.data(), packed.size(),
                                                    scales.data(), scales.size(), &values, &error);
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
      match = match && max_rel <= 1e-6;
    }
    if (!match) std::printf("  mismatch %s (%s): ok=%d error=%s max_rel=%.3g\n", name.c_str(), mode.c_str(), ok, error.c_str(), max_rel);
    if (match) ++decoded;
  }
  check(decoded == 10, "all 10 MLX MXFP fixture cases decode to the MLX FP32 reference values (tolerance 1e-6)");

  // Rejection behaviour of the MXFP decoder seam.
  const std::string module = "language_model.layers.0.self_attn.q_proj";
  const std::vector<std::uint8_t> good4(16, 0);
  const std::vector<std::uint8_t> scale4(1, 127);
  const std::vector<std::uint8_t> good8(32, 0);
  auto reject = [&](const std::string &label, const std::string &mode, int bits, int group_size, std::int64_t rows,
                    std::int64_t cols, const std::vector<std::uint8_t> &weight,
                    const std::vector<std::uint8_t> &scales, const std::vector<std::string> &needles) {
    std::vector<float> values;
    std::string decode_error;
    const bool ok = ghostane::gemma_mlx_decode_mxfp(module, mode, bits, group_size, rows, cols, weight.data(),
                                                    weight.size(), scales.data(), scales.size(), &values, &decode_error);
    bool matched = !ok;
    for (const std::string &needle : needles) matched = matched && has(decode_error, needle);
    check(matched, label + ": " + decode_error);
  };
  reject("mxfp decoder rejects nvfp4 mode naming supported modes", "nvfp4", 4, 32, 1, 32, good4, scale4,
         {"nvfp4", "supported modes: mxfp4, mxfp8", module});
  reject("mxfp decoder rejects mxfp4 bits=8 naming module and required bits", "mxfp4", 8, 32, 1, 32, good4, scale4,
         {"mxfp4", "bits=4", "got bits=8", module});
  reject("mxfp decoder rejects mxfp4 group_size=64 naming module and required group_size", "mxfp4", 4, 64, 1, 32, good4, scale4,
         {"mxfp4", "group_size=32", "got group_size=64", module});
  reject("mxfp decoder rejects mxfp8 bits=4", "mxfp8", 4, 32, 1, 32, good8, scale4,
         {"mxfp8", "bits=8", "got bits=4", module});
  reject("mxfp decoder rejects mxfp8 group_size=16", "mxfp8", 8, 16, 1, 32, good8, scale4,
         {"mxfp8", "group_size=32", "got group_size=16", module});
  reject("mxfp decoder rejects input dimension not divisible by group_size=32", "mxfp4", 4, 32, 1, 48, good4, scale4,
         {"invalid shape", "48", "not divisible by group_size=32", module});
  reject("mxfp decoder rejects truncated packed U32 weight bytes", "mxfp4", 4, 32, 1, 32,
         std::vector<std::uint8_t>(15, 0), scale4, {"weight", "byte size mismatch", "expected 16", "got 15", module});
  reject("mxfp decoder rejects truncated U8 scales bytes", "mxfp4", 4, 32, 1, 32, good4,
         std::vector<std::uint8_t>(), {"scales", "byte size mismatch", "expected 1", "got 0", module});
  reject("mxfp decoder rejects E8M0 0xFF NaN scale at row/group", "mxfp4", 4, 32, 2, 64,
         std::vector<std::uint8_t>(64, 0), std::vector<std::uint8_t>{127, 127, 127, 0xFF},
         {"scales", "E8M0 NaN scale code 0xFF", "row 1 group 1", module});
  {
    std::vector<std::uint8_t> weight(32, 0);
    weight[5] = 0x7F;
    reject("mxfp8 decoder rejects E4M3 NaN code 0x7F at row/col", "mxfp8", 8, 32, 1, 32, weight, scale4,
           {"weight", "E4M3 NaN code 0x7F", "row 0 col 5", module});
  }
  {
    std::vector<std::uint8_t> weight(32, 0);
    weight[31] = 0xFF;
    reject("mxfp8 decoder rejects E4M3 NaN code 0xFF at row/col", "mxfp8", 8, 32, 1, 32, weight, scale4,
           {"weight", "E4M3 NaN code 0xFF", "row 0 col 31", module});
  }
  reject("mxfp4 decoder rejects non-finite float32 overflow naming module row/col", "mxfp4", 4, 32, 1, 32,
         std::vector<std::uint8_t>(16, 0x77), std::vector<std::uint8_t>{0xFE},
         {"weight", "non-finite", "row 0 col 0", module});
  reject("mxfp8 decoder rejects non-finite float32 overflow naming module row/col", "mxfp8", 8, 32, 1, 32,
         std::vector<std::uint8_t>(32, 0x7E), std::vector<std::uint8_t>{0xFE},
         {"weight", "non-finite", "row 0 col 0", module});
}

void test_nvfp4_quantization_config() {
  std::printf("\n[T18b MLX NVFP4 quantization config parsing: group_size=16/bits=4, optional global_scale, mixed overrides]\n");
  {
    const std::string text = "{\"quantization\":{\"group_size\":16,\"bits\":4,\"mode\":\"nvfp4\"}}";
    ghostane::GemmaMlxQuantizationPlan plan;
    std::string error;
    const bool ok = ghostane::gemma_mlx_parse_quantization(parse_or_throw(text), &plan, &error);
    bool modules_ok = plan.modules.size() == 219 && plan.quantized_modules() == 219;
    for (const auto &entry : plan.modules) {
      modules_ok = modules_ok && entry.quantized && entry.mode == "nvfp4" && entry.bits == 4 &&
                   entry.group_size == 16 && !entry.global_scale;
    }
    check(ok && plan.source_dtype == "mlx-nvfp4-g16" && plan.mode == "nvfp4" && plan.default_bits == 4 &&
              plan.default_group_size == 16 && !plan.default_global_scale && modules_ok,
          "nvfp4 group_size=16 bits=4 accepted: source_dtype=mlx-nvfp4-g16, 219 modules, no global_scale: " + error);
  }
  {
    const std::string text =
        "{\"quantization\":{\"group_size\":16,\"bits\":4,\"mode\":\"nvfp4\",\"global_scale\":true,"
        "\"language_model.embed_tokens\":true,"
        "\"language_model.layers.0.self_attn.q_proj\":{\"group_size\":16,\"bits\":4,\"mode\":\"nvfp4\"}}}";
    ghostane::GemmaMlxQuantizationPlan plan;
    std::string error;
    const bool ok = ghostane::gemma_mlx_parse_quantization(parse_or_throw(text), &plan, &error);
    auto find = [&](const std::string &module) -> const ghostane::GemmaMlxModuleQuantization * {
      for (const auto &entry : plan.modules) if (entry.module == module) return &entry;
      return nullptr;
    };
    const auto *embed = find("language_model.embed_tokens");
    const auto *q = find("language_model.layers.0.self_attn.q_proj");
    const auto *other = find("language_model.layers.1.self_attn.q_proj");
    const bool valid = ok && plan.source_dtype == "mlx-nvfp4-g16" && plan.default_global_scale &&
                       plan.quantized_modules() == 219 && embed && embed->listed && embed->global_scale &&
                       q && q->listed && q->quantized && !q->global_scale && other && !other->listed &&
                       other->global_scale;
    check(valid, "nvfp4 global_scale=true default inherited by true/unlisted modules; object without global_scale opts out: " + error);
  }
  {
    const std::string text =
        "{\"quantization\":{\"group_size\":16,\"bits\":4,\"mode\":\"nvfp4\","
        "\"language_model.embed_tokens\":false,"
        "\"language_model.embedding_projection\":{\"group_size\":32,\"bits\":8,\"mode\":\"mxfp8\"},"
        "\"language_model.ple.per_layer_model_projection\":{\"group_size\":64,\"bits\":6,\"mode\":\"affine\"},"
        "\"language_model.layers.0.self_attn.q_proj\":{\"group_size\":16,\"bits\":4,\"mode\":\"nvfp4\",\"global_scale\":true},"
        "\"language_model.layers.0.self_attn.k_proj\":{\"group_size\":32,\"bits\":4,\"mode\":\"mxfp4\"},"
        "\"language_model.layers.0.self_attn.v_proj\":false,"
        "\"language_model.layers.0.self_attn.o_proj\":{\"group_size\":32,\"bits\":4,\"mode\":\"affine\"},"
        "\"language_model.layers.0.mlp.down_proj\":{\"group_size\":128,\"bits\":8,\"mode\":\"affine\"},"
        "\"language_model.layers.2.mlp.up_proj\":true,"
        "\"language_model.layers.5.self_attn.q_proj\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\"},"
        "\"language_model.layers.5.self_attn.k_proj\":{\"group_size\":32,\"bits\":4,\"mode\":\"mxfp4\"},"
        "\"language_model.layers.7.self_attn.q_proj\":{\"group_size\":32,\"bits\":8,\"mode\":\"mxfp8\"},"
        "\"language_model.layers.23.self_attn.o_proj\":false,"
        "\"language_model.layers.23.mlp.down_proj\":{\"group_size\":128,\"bits\":4,\"mode\":\"affine\"}}}";
    ghostane::GemmaMlxQuantizationPlan plan;
    std::string error;
    const bool ok = ghostane::gemma_mlx_parse_quantization(parse_or_throw(text), &plan, &error);
    auto find = [&](const std::string &module) -> const ghostane::GemmaMlxModuleQuantization * {
      for (const auto &entry : plan.modules) if (entry.module == module) return &entry;
      return nullptr;
    };
    const auto *embed = find("language_model.embed_tokens");
    const auto *proj = find("language_model.embedding_projection");
    const auto *ple = find("language_model.ple.per_layer_model_projection");
    const auto *q = find("language_model.layers.0.self_attn.q_proj");
    const auto *k = find("language_model.layers.0.self_attn.k_proj");
    const auto *v = find("language_model.layers.0.self_attn.v_proj");
    const auto *o = find("language_model.layers.0.self_attn.o_proj");
    const auto *up = find("language_model.layers.2.mlp.up_proj");
    const auto *other = find("language_model.layers.1.mlp.gate_proj");
    const bool valid = ok && plan.source_dtype == "mlx-nvfp4-mixed" && !plan.default_global_scale &&
                       plan.quantized_modules() == 216 &&
                       embed && embed->listed && !embed->quantized &&
                       proj && proj->mode == "mxfp8" && proj->bits == 8 && proj->group_size == 32 &&
                       ple && ple->mode == "affine" && ple->bits == 6 && ple->group_size == 64 &&
                       q && q->listed && q->quantized && q->mode == "nvfp4" && q->bits == 4 &&
                       q->group_size == 16 && q->global_scale &&
                       k && k->mode == "mxfp4" && k->bits == 4 && k->group_size == 32 && !k->global_scale &&
                       v && v->listed && !v->quantized &&
                       o && o->mode == "affine" && o->bits == 4 && o->group_size == 32 &&
                       up && up->listed && up->quantized && up->mode == "nvfp4" && !up->global_scale &&
                       other && !other->listed && other->quantized && other->mode == "nvfp4" &&
                       other->bits == 4 && other->group_size == 16;
    check(valid, "nvfp4 default with false/mxfp4/mxfp8/affine/nvfp4+global_scale/true overrides yields source_dtype=mlx-nvfp4-mixed: " + error);
  }
  {
    const std::string text =
        "{\"quantization\":{\"group_size\":32,\"bits\":4,\"mode\":\"mxfp4\","
        "\"language_model.layers.0.self_attn.q_proj\":{\"group_size\":16,\"bits\":4,\"mode\":\"nvfp4\"}}}";
    ghostane::GemmaMlxQuantizationPlan plan;
    std::string error;
    const bool ok = ghostane::gemma_mlx_parse_quantization(parse_or_throw(text), &plan, &error);
    check(ok && plan.source_dtype == "mlx-nvfp4-mixed" && plan.quantized_modules() == 219,
          "mxfp4 default with one nvfp4 per-module override yields mlx-nvfp4-mixed: " + error);
  }
  {
    const std::string text =
        "{\"quantization\":{\"group_size\":16,\"bits\":4,\"mode\":\"nvfp4\","
        "\"language_model.embed_tokens\":false}}";
    ghostane::GemmaMlxQuantizationPlan plan;
    std::string error;
    const bool ok = ghostane::gemma_mlx_parse_quantization(parse_or_throw(text), &plan, &error);
    check(ok && plan.source_dtype == "mlx-nvfp4-g16" && plan.quantized_modules() == 218,
          "uniform nvfp4 with one false high-precision override stays mlx-nvfp4-g16: " + error);
  }

  struct BadCase { const char *label; std::string text; std::vector<std::string> needles; };
  const std::vector<BadCase> bad = {
      {"nvfp4 override with unknown extra field rejected",
       "{\"quantization\":{\"group_size\":16,\"bits\":4,\"mode\":\"nvfp4\","
       "\"language_model.layers.0.self_attn.q_proj\":{\"group_size\":16,\"bits\":4,\"mode\":\"nvfp4\",\"scale_dtype\":\"F8\"}}}",
       {"layers.0.self_attn.q_proj", "unsupported field 'scale_dtype'"}},
      {"nvfp4 override with bits=8 rejected",
       "{\"quantization\":{\"group_size\":16,\"bits\":4,\"mode\":\"nvfp4\","
       "\"language_model.layers.0.self_attn.q_proj\":{\"group_size\":16,\"bits\":8,\"mode\":\"nvfp4\"}}}",
       {"layers.0.self_attn.q_proj", "nvfp4", "bits=4", "got bits=8"}},
      {"nvfp4 override with group_size=32 rejected",
       "{\"quantization\":{\"group_size\":16,\"bits\":4,\"mode\":\"nvfp4\","
       "\"language_model.layers.0.self_attn.q_proj\":{\"group_size\":32,\"bits\":4,\"mode\":\"nvfp4\"}}}",
       {"layers.0.self_attn.q_proj", "nvfp4", "group_size=16", "got group_size=32"}},
      {"global_scale=true on affine override rejected",
       "{\"quantization\":{\"group_size\":16,\"bits\":4,\"mode\":\"nvfp4\","
       "\"language_model.layers.0.self_attn.q_proj\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\",\"global_scale\":true}}}",
       {"layers.0.self_attn.q_proj.global_scale", "only supported for MLX nvfp4"}},
      {"nvfp4 override missing bits rejected",
       "{\"quantization\":{\"group_size\":16,\"bits\":4,\"mode\":\"nvfp4\","
       "\"language_model.layers.0.self_attn.q_proj\":{\"group_size\":16,\"mode\":\"nvfp4\"}}}",
       {"layers.0.self_attn.q_proj", "bits", "missing"}},
      {"nvfp4 override invalid type rejected",
       "{\"quantization\":{\"group_size\":16,\"bits\":4,\"mode\":\"nvfp4\","
       "\"language_model.layers.0.self_attn.q_proj\":\"yes\"}}",
       {"layers.0.self_attn.q_proj", "false, true, or an object"}},
  };
  for (const BadCase &item : bad) {
    ghostane::GemmaMlxQuantizationPlan plan;
    std::string error;
    const bool rejected = !ghostane::gemma_mlx_parse_quantization(parse_or_throw(item.text), &plan, &error);
    bool named = rejected;
    for (const std::string &needle : item.needles) named = named && has(error, needle);
    check(named, std::string(item.label) + ": " + error);
  }
}

void test_nvfp4_decode_fixture() {
  std::printf("\n[T18b MLX NVFP4 raw decode vs MLX fixture: E2M1 codes, E4M3FN group scales, optional global_scale]\n");
  ghostane::Json fixture;
  try {
    fixture = ghostane::Json::parse(read_file(GHOSTANE_T18B_FIXTURE));
  } catch (const std::exception &e) {
    check(false, std::string("cannot parse NVFP4 unit fixture: ") + e.what());
    return;
  }
  const ghostane::Json *cases = fixture.find("cases");
  check(cases != nullptr && cases->is_array() && cases->as_array().size() == 9,
        "NVFP4 fixture contains 9 cases (plain/global quantized, raw E2M1 all codes, raw E4M3FN all finite scale codes)");
  if (cases == nullptr || !cases->is_array()) return;
  int decoded = 0;
  for (const ghostane::Json &item : cases->as_array()) {
    const std::string name = str(item, "name");
    const int bits = static_cast<int>(integer(item, "bits"));
    const int group_size = static_cast<int>(integer(item, "group_size"));
    const std::int64_t rows = integer(item, "rows");
    const std::int64_t cols = integer(item, "cols");
    const std::vector<std::uint8_t> packed = hex_decode(str(item, "weight_words_hex"));
    const std::vector<std::uint8_t> scales = hex_decode(str(item, "scales_hex"));
    const ghostane::Json *gs_json = item.find("global_scale");
    float global_scale = 0.0f;
    const bool has_global_scale = gs_json != nullptr && gs_json->is_number();
    if (has_global_scale) global_scale = static_cast<float>(gs_json->as_number());
    const ghostane::Json *expected_json = item.find("expected");
    std::vector<float> values;
    std::string error;
    const bool ok = ghostane::gemma_mlx_decode_nvfp4(
        "language_model.layers.0.self_attn.q_proj", bits, group_size, rows, cols, packed.data(), packed.size(),
        scales.data(), scales.size(), has_global_scale ? &global_scale : nullptr, &values, &error);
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
      match = match && max_rel <= 1e-6;
    }
    if (!match) std::printf("  mismatch %s: ok=%d error=%s max_rel=%.3g\n", name.c_str(), ok, error.c_str(), max_rel);
    if (match) ++decoded;
  }
  check(decoded == 9, "all 9 MLX NVFP4 fixture cases decode to the MLX FP32 reference values (tolerance 1e-6)");

  const std::string module = "language_model.layers.0.self_attn.q_proj";
  const std::vector<std::uint8_t> good_weight(8, 0);
  const std::vector<std::uint8_t> good_scale(1, 0x38);
  auto reject = [&](const std::string &label, int bits, int group_size, std::int64_t rows, std::int64_t cols,
                    const std::vector<std::uint8_t> &weight, const std::vector<std::uint8_t> &scales,
                    const float *global_scale, const std::vector<std::string> &needles) {
    std::vector<float> values;
    std::string decode_error;
    const bool ok = ghostane::gemma_mlx_decode_nvfp4(module, bits, group_size, rows, cols, weight.data(),
                                                      weight.size(), scales.data(), scales.size(), global_scale,
                                                      &values, &decode_error);
    bool matched = !ok;
    for (const std::string &needle : needles) matched = matched && has(decode_error, needle);
    check(matched, label + ": " + decode_error);
  };
  reject("nvfp4 decoder rejects bits=8 naming module and required bits", 8, 16, 1, 16, good_weight, good_scale,
         nullptr, {"nvfp4", "bits=4", "got bits=8", module});
  reject("nvfp4 decoder rejects group_size=32 naming module and required group_size", 4, 32, 1, 16, good_weight,
         good_scale, nullptr, {"nvfp4", "group_size=16", "got group_size=32", module});
  reject("nvfp4 decoder rejects input dimension not divisible by group_size=16", 4, 16, 1, 24, good_weight,
         good_scale, nullptr, {"invalid shape", "24", "not divisible by group_size=16", module});
  reject("nvfp4 decoder rejects truncated packed U32 weight bytes", 4, 16, 1, 16, std::vector<std::uint8_t>(7, 0),
         good_scale, nullptr, {"weight", "byte size mismatch", "expected 8", "got 7", module});
  reject("nvfp4 decoder rejects truncated U8 scales bytes", 4, 16, 1, 16, good_weight,
         std::vector<std::uint8_t>(), nullptr, {"scales", "byte size mismatch", "expected 1", "got 0", module});
  reject("nvfp4 decoder rejects E4M3FN NaN scale 0x7F naming row/group", 4, 16, 2, 32,
         std::vector<std::uint8_t>(32, 0), std::vector<std::uint8_t>{0x38, 0x38, 0x38, 0x7F}, nullptr,
         {"scales", "E4M3FN NaN scale code 0x7F", "row 1 group 1", module});
  reject("nvfp4 decoder rejects E4M3FN NaN scale 0xFF naming row/group", 4, 16, 1, 32,
         std::vector<std::uint8_t>(16, 0), std::vector<std::uint8_t>{0xFF, 0x38}, nullptr,
         {"scales", "E4M3FN NaN scale code 0xFF", "row 0 group 0", module});
  const float nan_global = std::numeric_limits<float>::quiet_NaN();
  reject("nvfp4 decoder rejects non-finite NaN global_scale", 4, 16, 1, 16, good_weight, good_scale, &nan_global,
         {"global_scale", "finite positive", "nan", module});
  const float inf_global = std::numeric_limits<float>::infinity();
  reject("nvfp4 decoder rejects infinite global_scale", 4, 16, 1, 16, good_weight, good_scale, &inf_global,
         {"global_scale", "finite positive", "inf", module});
  const float zero_global = 0.0f;
  reject("nvfp4 decoder rejects zero global_scale", 4, 16, 1, 16, good_weight, good_scale, &zero_global,
         {"global_scale", "finite positive", "0", module});
  const float negative_global = -1.0f;
  reject("nvfp4 decoder rejects negative global_scale", 4, 16, 1, 16, good_weight, good_scale, &negative_global,
         {"global_scale", "finite positive", "-1", module});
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
  ghostane::CoreMlCacheConfig mxfp4 = config;
  mxfp4.source_dtype = "mlx-mxfp4-g32";
  ghostane::CoreMlCacheConfig mxfp8 = config;
  mxfp8.source_dtype = "mlx-mxfp8-g32";
  ghostane::CoreMlCacheConfig mxfp_mixed = config;
  mxfp_mixed.source_dtype = "mlx-mxfp-mixed";
  ghostane::CoreMlCacheConfig mxfp8_fp16 = mxfp8;
  mxfp8_fp16.requested_quant = "fp16";
  const std::string km4 = ghostane::compute_coreml_cache_key(source, mxfp4);
  const std::string km8 = ghostane::compute_coreml_cache_key(source, mxfp8);
  const std::string kmmx = ghostane::compute_coreml_cache_key(source, mxfp_mixed);
  const std::string km8f = ghostane::compute_coreml_cache_key(source, mxfp8_fp16);
  check(km4.size() == 64 && km8.size() == 64 && kmmx.size() == 64 && km4 != km8 && km4 != kmmx &&
            km8 != kmmx && km4 != k4 && km4 != km && km8 != k8 && km8 != km && kmmx != k4 && kmmx != km &&
            km4 != km8f && km8 != km8f && km4 != kf && !ghostane::compute_coreml_cache_key(source, mxfp4).empty(),
        "cache keys isolate MLX MXFP source_dtype (mxfp4-g32/mxfp8-g32/mxfp-mixed), affine dtypes and requested_quant");
  ghostane::CoreMlCacheConfig nvfp4 = config;
  nvfp4.source_dtype = "mlx-nvfp4-g16";
  ghostane::CoreMlCacheConfig nvfp4_mixed = config;
  nvfp4_mixed.source_dtype = "mlx-nvfp4-mixed";
  ghostane::CoreMlCacheConfig nvfp4_fp16 = nvfp4;
  nvfp4_fp16.requested_quant = "fp16";
  const std::string knv = ghostane::compute_coreml_cache_key(source, nvfp4);
  const std::string knm = ghostane::compute_coreml_cache_key(source, nvfp4_mixed);
  const std::string knf = ghostane::compute_coreml_cache_key(source, nvfp4_fp16);
  check(knv.size() == 64 && knm.size() == 64 && knf.size() == 64 && knv != knm && knv != knf &&
            knm != knf && knv != km4 && knv != km8 && knv != kmmx && knm != km4 && knv != k4 && knv != k8 &&
            knv != km && knm != k4 && knm != km && !ghostane::compute_coreml_cache_key(source, nvfp4).empty(),
        "cache keys isolate MLX NVFP4 source_dtype (nvfp4-g16/nvfp4-mixed), other MLX dtypes and requested_quant");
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
  test_mxfp_decode_fixture();
  test_mxfp_quantization_config();
  test_nvfp4_quantization_config();
  test_nvfp4_decode_fixture();
  test_detection_fingerprint_cache(temp);
  std::error_code ec;
  fs::remove_all(temp, ec);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
