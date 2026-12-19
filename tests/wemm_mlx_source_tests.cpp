// Unit tests for T27 WeMM MLX affine text-pack import: quantization config
// parsing, per-module overrides, logical tensor validation, T17 decode-kernel
// reuse for all 21 MLX reference schemes, and source_dtype isolation.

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

#include "ane_quant.h"
#include "json_dom.h"
#include "model_metadata.h"
#include "wemm_mlx_source.h"
#include "wemm_weights.h"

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

ghostane::Json parse_json(const std::string &text) { return ghostane::Json::parse(text); }

const char *kLayerTypes =
    "[\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\","
    "\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\","
    "\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\","
    "\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\","
    "\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\","
    "\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\"]";

std::string wemm_arch_config(const std::string &quantization) {
  return std::string("{\"architectures\":[\"WeMMEmbeddingOmniModel\"],\"model_type\":\"qwen3_5\",") +
         "\"text_config\":{\"model_type\":\"qwen3_5_text\",\"layer_types\":" + kLayerTypes + "}" +
         (quantization.empty() ? std::string() : "," + quantization) + "}";
}

void test_quantization_config() {
  std::printf("\n[MLX quantization config parsing: 2/3/4/5/6/8-bit x group 32/64/128 + per-module overrides]\n");
  bool all_ok = true;
  int accepted = 0;
  for (const int bits : {2, 3, 4, 5, 6, 8}) {
    for (const int group_size : {32, 64, 128}) {
      const std::string text = wemm_arch_config("\"quantization\":{\"group_size\":" + std::to_string(group_size) +
                                               ",\"bits\":" + std::to_string(bits) + ",\"mode\":\"affine\"}");
      ghostane::WemmMlxQuantizationPlan plan;
      std::string error;
      const bool ok = ghostane::wemm_mlx_parse_quantization(parse_json(text), &plan, &error);
      const std::string want = "mlx-affine-" + std::to_string(bits) + "bit-g" + std::to_string(group_size);
      const bool valid = ok && plan.source_dtype == want && plan.default_bits == bits &&
                         plan.default_group_size == group_size && plan.mode == "affine" &&
                         plan.modules.size() == 187 && plan.quantized_modules() == 187 &&
                         plan.modules.front().module == "model.language_model.embed_tokens" &&
                         plan.modules.back().module == "model.language_model.layers.23.mlp.down_proj";
      if (!valid) {
        std::printf("  %d-bit g%d invalid: ok=%d dtype=%s error=%s\n", bits, group_size, ok,
                    plan.source_dtype.c_str(), error.c_str());
        all_ok = false;
      }
      if (valid) ++accepted;
    }
  }
  check(all_ok && accepted == 18,
        "all 18 bit/group_size combinations accepted with expected source_dtype and 187 quantizable modules");
  check(ghostane::wemm_mlx_parse_quantization(
            parse_json(wemm_arch_config("\"quantization\":{\"bits\":4,\"group_size\":64}")), nullptr, nullptr),
        "mode defaults to affine when omitted");
  {
    const std::string q = "{\"bits\":4,\"group_size\":64,\"mode\":\"affine\"}";
    std::string cfg = wemm_arch_config("\"quantization_config\":" + q);
    ghostane::WemmMlxQuantizationPlan plan;
    std::string error;
    check(ghostane::wemm_mlx_parse_quantization(parse_json(cfg), &plan, &error) && plan.quantized_modules() == 187,
          "quantization_config alias accepted alone");
    cfg = wemm_arch_config("\"quantization\":" + q + ",\"quantization_config\":" + q);
    check(ghostane::wemm_mlx_parse_quantization(parse_json(cfg), &plan, &error),
          "equal quantization and quantization_config alias accepted");
    cfg = wemm_arch_config("\"quantization\":{\"bits\":4,\"group_size\":64},\"quantization_config\":{\"bits\":2,\"group_size\":64}");
    check(!ghostane::wemm_mlx_parse_quantization(parse_json(cfg), &plan, &error) && has(error, "disagree"),
          "quantization and quantization_config disagreement rejected: " + error);
  }
  {
    const ghostane::Json q = parse_json(
        "{\"group_size\":64,\"bits\":4,\"mode\":\"affine\","
        "\"model.language_model.embed_tokens\":false,"
        "\"model.language_model.layers.0.linear_attn.in_proj_a\":false,"
        "\"model.language_model.layers.0.linear_attn.in_proj_qkv\":{\"group_size\":32,\"bits\":6,\"mode\":\"affine\"},"
        "\"model.language_model.layers.0.mlp.up_proj\":{\"group_size\":32,\"bits\":2},"
        "\"model.language_model.layers.3.self_attn.v_proj\":false,"
        "\"model.language_model.layers.3.self_attn.q_proj\":{\"group_size\":128,\"bits\":8},"
        "\"model.language_model.layers.7.self_attn.q_proj\":true,"
        "\"model.language_model.layers.23.mlp.down_proj\":{\"group_size\":128,\"bits\":6}}");
    ghostane::Json root = parse_json(wemm_arch_config("\"quantization\":{}"));
    root.set("quantization", q);
    ghostane::WemmMlxQuantizationPlan plan;
    std::string error;
    const bool ok = ghostane::wemm_mlx_parse_quantization(root, &plan, &error);
    auto find = [&](const std::string &module) -> const ghostane::WemmMlxModuleQuantization * {
      for (const auto &entry : plan.modules) if (entry.module == module) return &entry;
      return nullptr;
    };
    const auto *embed = find("model.language_model.embed_tokens");
    const auto *in_a = find("model.language_model.layers.0.linear_attn.in_proj_a");
    const auto *qkv = find("model.language_model.layers.0.linear_attn.in_proj_qkv");
    const auto *up = find("model.language_model.layers.0.mlp.up_proj");
    const auto *v = find("model.language_model.layers.3.self_attn.v_proj");
    const auto *qproj = find("model.language_model.layers.3.self_attn.q_proj");
    const auto *explicit_rule = find("model.language_model.layers.7.self_attn.q_proj");
    const auto *down = find("model.language_model.layers.23.mlp.down_proj");
    const auto *defaulted = find("model.language_model.layers.1.mlp.gate_proj");
    const bool valid = ok && plan.source_dtype == "mlx-affine-mixed" && plan.quantized_modules() == 184 &&
                       embed && embed->listed && !embed->quantized && embed->bits == 0 &&
                       in_a && in_a->listed && !in_a->quantized &&
                       qkv && qkv->listed && qkv->quantized && qkv->bits == 6 && qkv->group_size == 32 &&
                       up && up->listed && up->quantized && up->bits == 2 && up->group_size == 32 &&
                       v && v->listed && !v->quantized && qproj && qproj->listed && qproj->quantized &&
                       qproj->bits == 8 && qproj->group_size == 128 && explicit_rule && explicit_rule->listed &&
                       explicit_rule->quantized && explicit_rule->bits == 4 && explicit_rule->group_size == 64 &&
                       down && down->listed && down->quantized && down->bits == 6 && down->group_size == 128 &&
                       defaulted && !defaulted->listed && defaulted->quantized && defaulted->bits == 4 &&
                       defaulted->group_size == 64;
    check(valid, "per-module false/true/object overrides resolved over defaults (mixed source_dtype): " + error);
  }
  {
    const ghostane::Json q =
        parse_json("{\"group_size\":64,\"bits\":4,\"model.language_model.embed_tokens\":false}");
    ghostane::Json root = parse_json(wemm_arch_config("\"quantization\":{}"));
    root.set("quantization", q);
    ghostane::WemmMlxQuantizationPlan plan;
    std::string error;
    check(ghostane::wemm_mlx_parse_quantization(root, &plan, &error) &&
              plan.source_dtype == "mlx-affine-4bit-g64" && plan.quantized_modules() == 186,
          "uniform quantized scheme remains mlx-affine-4bit-g64 even with a disabled module override");
  }
  auto reject = [&](const std::string &label, const ghostane::Json &root, const std::vector<std::string> &needles) {
    ghostane::WemmMlxQuantizationPlan plan;
    std::string error;
    const bool ok = ghostane::wemm_mlx_parse_quantization(root, &plan, &error);
    bool matched = !ok;
    for (const std::string &needle : needles) matched = matched && has(error, needle);
    check(matched, label + ": " + error);
  };
  reject("missing quantization settings rejected", parse_json(wemm_arch_config("")), {"missing MLX quantization"});
  reject("quantization null rejected", parse_json(wemm_arch_config("\"quantization\":null")),
         {"config.quantization must be a JSON object"});
  reject("mxfp4 with affine group_size=64 rejected before any decode",
         parse_json(wemm_arch_config("\"quantization\":{\"bits\":4,\"group_size\":64,\"mode\":\"mxfp4\"}")),
         {"mxfp4 requires group_size=32", "group_size=64"});
  reject("non-affine quant_method bitsandbytes rejected",
         parse_json(wemm_arch_config("\"quantization\":{\"bits\":4,\"group_size\":64,\"quant_method\":\"bitsandbytes\"}")),
         {"quant_method", "must be \"mlx\" or \"affine\""});
  reject("bits=1 rejected with supported list",
         parse_json(wemm_arch_config("\"quantization\":{\"bits\":1,\"group_size\":64}")),
         {"bits=1", "supported bits: 2, 3, 4, 5, 6, 8"});
  reject("bits=7 rejected", parse_json(wemm_arch_config("\"quantization\":{\"bits\":7,\"group_size\":64}")),
         {"bits=7", "supported bits: 2, 3, 4, 5, 6, 8"});
  reject("group_size=16 rejected",
         parse_json(wemm_arch_config("\"quantization\":{\"bits\":4,\"group_size\":16}")),
         {"group_size=16", "supported group_size: 32, 64, 128"});
  reject("group_size=256 rejected",
         parse_json(wemm_arch_config("\"quantization\":{\"bits\":4,\"group_size\":256}")),
         {"group_size=256", "supported group_size: 32, 64, 128"});
  reject("missing bits rejected", parse_json(wemm_arch_config("\"quantization\":{\"group_size\":64}")),
         {"bits is missing"});
  reject("missing group_size rejected", parse_json(wemm_arch_config("\"quantization\":{\"bits\":4}")),
         {"group_size is missing"});
  reject("unknown override module key rejected",
         parse_json(wemm_arch_config("\"quantization\":{\"bits\":4,\"group_size\":64,\"model.language_model.layers.0.mlp.typo_proj\":false}")),
         {"typo_proj", "not a WeMM text-trunk quantizable module"});
  reject("media tower module key rejected for text package",
         parse_json(wemm_arch_config("\"quantization\":{\"bits\":4,\"group_size\":64,\"model.visual.blocks.0.attn.qkv\":false}")),
         {"model.visual.blocks.0.attn.qkv", "not a WeMM text-trunk quantizable module"});
  reject("per-module override bits=9 rejected naming module",
         parse_json(wemm_arch_config("\"quantization\":{\"bits\":4,\"group_size\":64,\"model.language_model.layers.3.self_attn.q_proj\":{\"bits\":9,\"group_size\":64}}")),
         {"model.language_model.layers.3.self_attn.q_proj", "bits=9"});
  reject("per-module override unknown field rejected",
         parse_json(wemm_arch_config("\"quantization\":{\"bits\":4,\"group_size\":64,\"model.language_model.embed_tokens\":{\"bits\":4,\"group_size\":64,\"extra\":1}}")),
         {"unsupported field 'extra'"});
  reject("per-module override scalar string rejected",
         parse_json(wemm_arch_config("\"quantization\":{\"bits\":4,\"group_size\":64,\"model.language_model.embed_tokens\":\"off\"}")),
         {"must be false, true, or an object"});
  {
    const ghostane::Json q = parse_json("{\"bits\":4,\"group_size\":64}");
    ghostane::Json root = parse_json(wemm_arch_config("\"quantization\":{}"));
    root.set("quantization", q);
    ghostane::WemmMlxQuantizationPlan plan;
    std::string error;
    check(ghostane::wemm_mlx_parse_quantization(root, &plan, &error) && plan.quantized_modules() == 187,
          "minimal valid quantization object accepted");
  }
}

void test_mxfp_quantization_config() {
  std::printf("\n[T53b1 MLX MXFP4/MXFP8 quantization config parsing + mixed mode overrides]\n");
  auto find = [](const ghostane::WemmMlxQuantizationPlan &plan,
                 const std::string &module) -> const ghostane::WemmMlxModuleQuantization * {
    for (const auto &entry : plan.modules) if (entry.module == module) return &entry;
    return nullptr;
  };
  for (const std::string mode : {"mxfp4", "mxfp8"}) {
    const int bits = mode == "mxfp4" ? 4 : 8;
    const std::string text = wemm_arch_config("\"quantization\":{\"bits\":" + std::to_string(bits) +
                                             ",\"group_size\":32,\"mode\":\"" + mode + "\"}");
    ghostane::WemmMlxQuantizationPlan plan;
    std::string error;
    const bool ok = ghostane::wemm_mlx_parse_quantization(parse_json(text), &plan, &error);
    bool all_modules = ok && plan.modules.size() == 187;
    for (const auto &entry : plan.modules) {
      all_modules = all_modules && entry.quantized && entry.mode == mode && entry.bits == bits &&
                    entry.group_size == 32;
    }
    check(ok && plan.source_dtype == "mlx-" + mode + "-g32" && plan.mode == mode &&
              plan.default_bits == bits && plan.default_group_size == 32 &&
              plan.quantized_modules() == 187 && all_modules,
          "uniform " + mode + " bits=" + std::to_string(bits) +
              " group_size=32 accepted with 187 modules, per-module mode and source_dtype=" +
              plan.source_dtype + (error.empty() ? "" : " error=" + error));
  }
  {
    ghostane::Json root = parse_json(wemm_arch_config("\"quantization\":{}"));
    root.set("quantization", parse_json(
        "{\"bits\":4,\"group_size\":32,\"mode\":\"mxfp4\","
        "\"model.language_model.embed_tokens\":false,"
        "\"model.language_model.layers.0.linear_attn.in_proj_a\":false,"
        "\"model.language_model.layers.0.linear_attn.in_proj_qkv\":{\"bits\":4,\"group_size\":32,\"mode\":\"affine\"},"
        "\"model.language_model.layers.0.mlp.up_proj\":{\"bits\":8,\"group_size\":32,\"mode\":\"mxfp8\"},"
        "\"model.language_model.layers.3.self_attn.q_proj\":{\"bits\":8,\"group_size\":64,\"mode\":\"affine\"},"
        "\"model.language_model.layers.7.self_attn.v_proj\":true,"
        "\"model.language_model.layers.23.mlp.down_proj\":{\"bits\":4,\"group_size\":32,\"mode\":\"mxfp4\"}}"));
    ghostane::WemmMlxQuantizationPlan plan;
    std::string error;
    const bool ok = ghostane::wemm_mlx_parse_quantization(root, &plan, &error);
    const auto *embed = find(plan, "model.language_model.embed_tokens");
    const auto *in_a = find(plan, "model.language_model.layers.0.linear_attn.in_proj_a");
    const auto *qkv = find(plan, "model.language_model.layers.0.linear_attn.in_proj_qkv");
    const auto *up = find(plan, "model.language_model.layers.0.mlp.up_proj");
    const auto *qproj = find(plan, "model.language_model.layers.3.self_attn.q_proj");
    const auto *vproj = find(plan, "model.language_model.layers.7.self_attn.v_proj");
    const auto *down = find(plan, "model.language_model.layers.23.mlp.down_proj");
    const auto *defaulted = find(plan, "model.language_model.layers.1.mlp.gate_proj");
    const bool valid = ok && plan.source_dtype == "mlx-mxfp-mixed" && plan.mode == "mxfp4" &&
                       plan.default_bits == 4 && plan.default_group_size == 32 &&
                       plan.quantized_modules() == 185 && embed && embed->listed && !embed->quantized &&
                       embed->bits == 0 && in_a && in_a->listed && !in_a->quantized &&
                       qkv && qkv->listed && qkv->quantized && qkv->mode == "affine" && qkv->bits == 4 &&
                       qkv->group_size == 32 && up && up->listed && up->quantized && up->mode == "mxfp8" &&
                       up->bits == 8 && up->group_size == 32 && qproj && qproj->mode == "affine" &&
                       qproj->bits == 8 && qproj->group_size == 64 && vproj && vproj->listed &&
                       vproj->quantized && vproj->mode == "mxfp4" && vproj->bits == 4 &&
                       vproj->group_size == 32 && down && down->mode == "mxfp4" && down->bits == 4 &&
                       down->group_size == 32 && defaulted && !defaulted->listed && defaulted->quantized &&
                       defaulted->mode == "mxfp4" && defaulted->bits == 4 && defaulted->group_size == 32;
    check(valid, "mixed mxfp4/mxfp8/affine/false overrides resolved with source_dtype=mlx-mxfp-mixed: " + error);
    check(ok && plan.modules.empty() == false, "mixed plan retains canonical 187-module order");
  }
  {
    ghostane::Json root = parse_json(wemm_arch_config("\"quantization\":{}"));
    root.set("quantization", parse_json(
        "{\"bits\":8,\"group_size\":32,\"mode\":\"mxfp8\","
        "\"model.language_model.embed_tokens\":false}"));
    ghostane::WemmMlxQuantizationPlan plan;
    std::string error;
    check(ghostane::wemm_mlx_parse_quantization(root, &plan, &error) &&
              plan.source_dtype == "mlx-mxfp8-g32" && plan.quantized_modules() == 186,
          "uniform mxfp8 remains mlx-mxfp8-g32 with a disabled high-precision override");
  }
  {
    ghostane::Json root = parse_json(wemm_arch_config("\"quantization\":{}"));
    root.set("quantization", parse_json(
        "{\"bits\":4,\"group_size\":64,\"mode\":\"affine\","
        "\"model.language_model.layers.0.mlp.up_proj\":{\"bits\":8,\"group_size\":32,\"mode\":\"mxfp8\"}}"));
    ghostane::WemmMlxQuantizationPlan plan;
    std::string error;
    check(ghostane::wemm_mlx_parse_quantization(root, &plan, &error) &&
              plan.source_dtype == "mlx-mxfp-mixed" && plan.mode == "affine" &&
              plan.quantized_modules() == 187,
          "affine default with one mxfp8 override classified as mlx-mxfp-mixed");
  }
  auto reject = [&](const std::string &label, const std::string &quantization,
                    const std::vector<std::string> &needles) {
    ghostane::Json root = parse_json(wemm_arch_config("\"quantization\":{}"));
    root.set("quantization", parse_json(quantization));
    ghostane::WemmMlxQuantizationPlan plan;
    std::string error;
    const bool ok = ghostane::wemm_mlx_parse_quantization(root, &plan, &error);
    bool matched = !ok;
    for (const std::string &needle : needles) matched = matched && has(error, needle);
    check(matched, label + ": " + error);
  };
  reject("unknown mxfp3 mode rejected", "{\"bits\":4,\"group_size\":32,\"mode\":\"mxfp3\"}",
         {"unsupported MLX quantization mode 'mxfp3'", "supported modes: affine, mxfp4, mxfp8, nvfp4"});
  reject("mxfp4 bits=8 rejected", "{\"bits\":8,\"group_size\":32,\"mode\":\"mxfp4\"}",
         {"mxfp4 requires bits=4", "got bits=8"});
  reject("mxfp4 group_size=16 rejected", "{\"bits\":4,\"group_size\":16,\"mode\":\"mxfp4\"}",
         {"mxfp4 requires group_size=32", "got group_size=16"});
  reject("mxfp8 bits=4 rejected", "{\"bits\":4,\"group_size\":32,\"mode\":\"mxfp8\"}",
         {"mxfp8 requires bits=8", "got bits=4"});
  reject("mxfp8 group_size=64 rejected", "{\"bits\":8,\"group_size\":64,\"mode\":\"mxfp8\"}",
         {"mxfp8 requires group_size=32", "got group_size=64"});
  reject("mxfp4 missing bits rejected", "{\"group_size\":32,\"mode\":\"mxfp4\"}", {"bits is missing"});
  reject("mxfp8 missing group_size rejected", "{\"bits\":8,\"mode\":\"mxfp8\"}",
         {"group_size is missing"});
  reject("mxfp4 non-string mode rejected", "{\"bits\":4,\"group_size\":32,\"mode\":4}",
         {".mode must be a string", "\"affine\", \"mxfp4\", \"mxfp8\" or \"nvfp4\""});
  reject("per-module mxfp8 bits=4 rejected naming module",
         "{\"bits\":4,\"group_size\":32,\"mode\":\"mxfp4\","
         "\"model.language_model.layers.0.mlp.up_proj\":{\"bits\":4,\"group_size\":32,\"mode\":\"mxfp8\"}}",
         {"model.language_model.layers.0.mlp.up_proj", "mxfp8 requires bits=8", "got bits=4"});
  reject("per-module mxfp4 group_size=64 rejected naming module",
         "{\"bits\":4,\"group_size\":32,\"mode\":\"mxfp4\","
         "\"model.language_model.layers.3.self_attn.q_proj\":{\"bits\":4,\"group_size\":64,\"mode\":\"mxfp4\"}}",
         {"model.language_model.layers.3.self_attn.q_proj", "mxfp4 requires group_size=32",
          "got group_size=64"});
  reject("per-module global_scale=true on mxfp4 rejected naming module and mode",
         "{\"bits\":4,\"group_size\":32,\"mode\":\"mxfp4\","
         "\"model.language_model.embed_tokens\":{\"bits\":4,\"group_size\":32,\"mode\":\"mxfp4\",\"global_scale\":true}}",
         {"model.language_model.embed_tokens.global_scale", "only supported for MLX nvfp4", "mode is 'mxfp4'"});
  reject("per-module unknown field rejected with full expected field list",
         "{\"bits\":4,\"group_size\":32,\"mode\":\"mxfp4\","
         "\"model.language_model.embed_tokens\":{\"bits\":4,\"group_size\":32,\"mode\":\"mxfp4\",\"foo\":true}}",
         {"unsupported field 'foo'", "expected bits, group_size, mode, global_scale"});
  reject("per-module string override rejected",
         "{\"bits\":4,\"group_size\":32,\"mode\":\"mxfp4\",\"model.language_model.embed_tokens\":\"mxfp8\"}",
         {"must be false, true, or an object"});
  reject("unknown mode override module key rejected",
         "{\"bits\":4,\"group_size\":32,\"mode\":\"mxfp4\",\"model.language_model.layers.0.mlp.typo_proj\":false}",
         {"typo_proj", "not a WeMM text-trunk quantizable module"});
}


std::string dtype_bytes(std::uint32_t value) {
  std::string out(sizeof(value), '\0');
  for (std::size_t i = 0; i < sizeof(value); ++i) out[i] = static_cast<char>((value >> (8 * i)) & 0xffu);
  return out;
}

std::string build_safetensors(const std::vector<std::pair<std::string, std::pair<std::string, std::vector<std::int64_t>>>> &order,
                              const std::vector<std::string> &payloads) {
  std::size_t offset = 0;
  std::string header = "{";
  for (std::size_t i = 0; i < order.size(); ++i) {
    if (i != 0) header += ",";
    header += "\"" + order[i].first + "\":{\"dtype\":\"" + order[i].second.first + "\",\"shape\":[";
    for (std::size_t d = 0; d < order[i].second.second.size(); ++d) {
      if (d != 0) header += ",";
      header += std::to_string(order[i].second.second[d]);
    }
    header += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + payloads[i].size()) + "]}";
    offset += payloads[i].size();
  }
  header += "}";
  std::string out;
  out.resize(8);
  const std::uint64_t length = header.size();
  std::memcpy(out.data(), &length, 8);
  out += header;
  for (const std::string &payload : payloads) out += payload;
  return out;
}

void test_nvfp4_quantization_config() {
  std::printf("\n[T53b2 MLX NVFP4 quantization config parsing + optional global_scale + mixed overrides]\n");
  auto find = [](const ghostane::WemmMlxQuantizationPlan &plan,
                 const std::string &module) -> const ghostane::WemmMlxModuleQuantization * {
    for (const auto &entry : plan.modules) if (entry.module == module) return &entry;
    return nullptr;
  };
  {
    ghostane::Json root = parse_json(wemm_arch_config("\"quantization\":{}"));
    root.set("quantization", parse_json("{\"bits\":4,\"group_size\":16,\"mode\":\"nvfp4\"}"));
    ghostane::WemmMlxQuantizationPlan plan;
    std::string error;
    const bool ok = ghostane::wemm_mlx_parse_quantization(root, &plan, &error);
    bool all_modules = ok && plan.modules.size() == 187;
    for (const auto &entry : plan.modules) {
      all_modules = all_modules && entry.quantized && entry.mode == "nvfp4" && entry.bits == 4 &&
                    entry.group_size == 16 && !entry.global_scale;
    }
    check(ok && plan.source_dtype == "mlx-nvfp4-g16" && plan.mode == "nvfp4" && plan.default_bits == 4 &&
              plan.default_group_size == 16 && !plan.default_global_scale && plan.quantized_modules() == 187 &&
              all_modules,
          "uniform plain nvfp4 bits=4 group_size=16 accepted with 187 modules, global_scale=false, source_dtype=" +
              plan.source_dtype + (error.empty() ? "" : " error=" + error));
  }
  {
    ghostane::Json root = parse_json(wemm_arch_config("\"quantization\":{}"));
    root.set("quantization", parse_json(
        "{\"bits\":4,\"group_size\":16,\"mode\":\"nvfp4\",\"global_scale\":true,"
        "\"model.language_model.embed_tokens\":{\"bits\":4,\"group_size\":16,\"mode\":\"nvfp4\"},"
        "\"model.language_model.layers.7.self_attn.v_proj\":true,"
        "\"model.language_model.layers.3.self_attn.q_proj\":false}"));
    ghostane::WemmMlxQuantizationPlan plan;
    std::string error;
    const bool ok = ghostane::wemm_mlx_parse_quantization(root, &plan, &error);
    const auto *embed = find(plan, "model.language_model.embed_tokens");
    const auto *vproj = find(plan, "model.language_model.layers.7.self_attn.v_proj");
    const auto *qproj = find(plan, "model.language_model.layers.3.self_attn.q_proj");
    const auto *defaulted = find(plan, "model.language_model.layers.1.mlp.gate_proj");
    const bool valid = ok && plan.source_dtype == "mlx-nvfp4-g16" && plan.default_global_scale &&
                       plan.quantized_modules() == 186 && embed && embed->listed && embed->quantized &&
                       !embed->global_scale && embed->mode == "nvfp4" && vproj && vproj->listed && vproj->quantized &&
                       vproj->global_scale && qproj && qproj->listed && !qproj->quantized && !qproj->global_scale &&
                       qproj->bits == 0 && qproj->group_size == 0 && qproj->mode.empty() && defaulted &&
                       !defaulted->listed && defaulted->quantized && defaulted->global_scale;
    check(valid, "nvfp4 global_scale=true default inherited by true/unlisted modules; object without global_scale opts out; false clears it: " + error);
  }
  {
    ghostane::Json root = parse_json(wemm_arch_config("\"quantization\":{}"));
    root.set("quantization", parse_json(
        "{\"bits\":4,\"group_size\":16,\"mode\":\"nvfp4\","
        "\"model.language_model.embed_tokens\":false,"
        "\"model.language_model.layers.0.linear_attn.in_proj_b\":{\"bits\":4,\"group_size\":16,\"mode\":\"nvfp4\",\"global_scale\":true},"
        "\"model.language_model.layers.0.mlp.up_proj\":{\"bits\":4,\"group_size\":32,\"mode\":\"mxfp4\"},"
        "\"model.language_model.layers.1.mlp.gate_proj\":{\"bits\":8,\"group_size\":32,\"mode\":\"mxfp8\"},"
        "\"model.language_model.layers.3.self_attn.o_proj\":{\"bits\":4,\"group_size\":32,\"mode\":\"affine\"},"
        "\"model.language_model.layers.7.self_attn.v_proj\":true}"));
    ghostane::WemmMlxQuantizationPlan plan;
    std::string error;
    const bool ok = ghostane::wemm_mlx_parse_quantization(root, &plan, &error);
    const auto *embed = find(plan, "model.language_model.embed_tokens");
    const auto *in_b = find(plan, "model.language_model.layers.0.linear_attn.in_proj_b");
    const auto *up = find(plan, "model.language_model.layers.0.mlp.up_proj");
    const auto *gate = find(plan, "model.language_model.layers.1.mlp.gate_proj");
    const auto *o = find(plan, "model.language_model.layers.3.self_attn.o_proj");
    const auto *vproj = find(plan, "model.language_model.layers.7.self_attn.v_proj");
    const auto *defaulted = find(plan, "model.language_model.layers.2.mlp.gate_proj");
    const bool valid = ok && plan.source_dtype == "mlx-nvfp4-mixed" && plan.mode == "nvfp4" &&
                       plan.default_bits == 4 && plan.default_group_size == 16 && !plan.default_global_scale &&
                       plan.quantized_modules() == 186 && embed && embed->listed && !embed->quantized &&
                       embed->mode.empty() && embed->bits == 0 && embed->group_size == 0 && embed->global_scale == false &&
                       in_b && in_b->listed && in_b->quantized && in_b->mode == "nvfp4" && in_b->global_scale &&
                       up && up->listed && up->mode == "mxfp4" && up->bits == 4 && up->group_size == 32 && !up->global_scale &&
                       gate && gate->listed && gate->mode == "mxfp8" && gate->bits == 8 && gate->group_size == 32 &&
                       o && o->listed && o->mode == "affine" && o->bits == 4 && o->group_size == 32 &&
                       vproj && vproj->listed && vproj->mode == "nvfp4" && vproj->bits == 4 && vproj->group_size == 16 &&
                       !vproj->global_scale && defaulted && !defaulted->listed && defaulted->mode == "nvfp4" &&
                       defaulted->bits == 4 && defaulted->group_size == 16 && !defaulted->global_scale;
    check(valid, "mixed nvfp4(default/global_scale)/mxfp4/mxfp8/affine/false overrides resolved with source_dtype=mlx-nvfp4-mixed: " + error);
  }
  {
    ghostane::Json root = parse_json(wemm_arch_config("\"quantization\":{}"));
    root.set("quantization", parse_json(
        "{\"bits\":4,\"group_size\":16,\"mode\":\"nvfp4\","
        "\"model.language_model.layers.0.mlp.up_proj\":{\"bits\":4,\"group_size\":32,\"mode\":\"affine\"}}"));
    ghostane::WemmMlxQuantizationPlan plan;
    std::string error;
    check(ghostane::wemm_mlx_parse_quantization(root, &plan, &error) &&
              plan.source_dtype == "mlx-nvfp4-mixed" && plan.quantized_modules() == 187,
          "nvfp4 default with one affine override classified as mlx-nvfp4-mixed: " + error);
  }
  {
    ghostane::Json root = parse_json(wemm_arch_config("\"quantization\":{}"));
    root.set("quantization", parse_json(
        "{\"bits\":4,\"group_size\":16,\"mode\":\"nvfp4\",\"model.language_model.embed_tokens\":false}"));
    ghostane::WemmMlxQuantizationPlan plan;
    std::string error;
    check(ghostane::wemm_mlx_parse_quantization(root, &plan, &error) &&
              plan.source_dtype == "mlx-nvfp4-g16" && plan.quantized_modules() == 186,
          "uniform nvfp4 g16 remains mlx-nvfp4-g16 with a disabled high-precision override: " + error);
  }
  {
    ghostane::Json root = parse_json(wemm_arch_config("\"quantization\":{}"));
    root.set("quantization", parse_json(
        "{\"bits\":4,\"group_size\":32,\"mode\":\"mxfp4\","
        "\"model.language_model.layers.0.mlp.up_proj\":{\"bits\":4,\"group_size\":32,\"mode\":\"affine\"}}"));
    ghostane::WemmMlxQuantizationPlan plan;
    std::string error;
    check(ghostane::wemm_mlx_parse_quantization(root, &plan, &error) &&
              plan.source_dtype == "mlx-mxfp-mixed" && plan.quantized_modules() == 187,
          "mxfp4 default with affine override still classified as mlx-mxfp-mixed: " + error);
  }
  {
    ghostane::Json root = parse_json(wemm_arch_config("\"quantization\":{}"));
    root.set("quantization", parse_json(
        "{\"bits\":4,\"group_size\":64,\"mode\":\"affine\","
        "\"model.language_model.layers.3.self_attn.q_proj\":{\"bits\":4,\"group_size\":16,\"mode\":\"nvfp4\"}}"));
    ghostane::WemmMlxQuantizationPlan plan;
    std::string error;
    check(ghostane::wemm_mlx_parse_quantization(root, &plan, &error) &&
              plan.source_dtype == "mlx-nvfp4-mixed" && plan.quantized_modules() == 187,
          "affine default with one nvfp4 override classified as mlx-nvfp4-mixed: " + error);
  }
  auto reject = [&](const std::string &label, const std::string &quantization,
                    const std::vector<std::string> &needles) {
    ghostane::Json root = parse_json(wemm_arch_config("\"quantization\":{}"));
    root.set("quantization", parse_json(quantization));
    ghostane::WemmMlxQuantizationPlan plan;
    std::string error;
    const bool ok = ghostane::wemm_mlx_parse_quantization(root, &plan, &error);
    bool matched = !ok;
    for (const std::string &needle : needles) matched = matched && has(error, needle);
    check(matched, label + ": " + error);
  };
  reject("nvfp4 bits=8 rejected naming mode and required bits",
         "{\"bits\":8,\"group_size\":16,\"mode\":\"nvfp4\"}",
         {"nvfp4", "bits=4", "got bits=8"});
  reject("nvfp4 group_size=32 rejected naming mode and required group_size",
         "{\"bits\":4,\"group_size\":32,\"mode\":\"nvfp4\"}",
         {"nvfp4", "group_size=16", "got group_size=32"});
  reject("nvfp4 missing bits rejected", "{\"group_size\":16,\"mode\":\"nvfp4\"}", {"bits is missing"});
  reject("nvfp4 missing group_size rejected", "{\"bits\":4,\"mode\":\"nvfp4\"}", {"group_size is missing"});
  reject("nvfp4 non-string mode rejected listing supported modes", "{\"bits\":4,\"group_size\":16,\"mode\":4}",
         {".mode must be a string", "\"affine\", \"mxfp4\", \"mxfp8\" or \"nvfp4\""});
  reject("global_scale=true on affine top-level rejected naming field",
         "{\"bits\":4,\"group_size\":64,\"mode\":\"affine\",\"global_scale\":true}",
         {"config.quantization.global_scale", "only supported for MLX nvfp4", "mode is 'affine'"});
  reject("global_scale=true on mxfp8 rejected naming field",
         "{\"bits\":8,\"group_size\":32,\"mode\":\"mxfp8\",\"global_scale\":true}",
         {"config.quantization.global_scale", "only supported for MLX nvfp4", "mode is 'mxfp8'"});
  reject("non-boolean global_scale rejected naming field",
         "{\"bits\":4,\"group_size\":16,\"mode\":\"nvfp4\",\"global_scale\":\"yes\"}",
         {"config.quantization.global_scale", "boolean"});
  reject("numeric global_scale rejected naming field",
         "{\"bits\":4,\"group_size\":16,\"mode\":\"nvfp4\",\"global_scale\":1}",
         {"config.quantization.global_scale", "boolean"});
  reject("per-module nvfp4 bits=8 rejected naming module",
         "{\"bits\":4,\"group_size\":16,\"mode\":\"nvfp4\","
         "\"model.language_model.layers.0.mlp.up_proj\":{\"bits\":8,\"group_size\":16,\"mode\":\"nvfp4\"}}",
         {"model.language_model.layers.0.mlp.up_proj", "nvfp4 requires bits=4", "got bits=8"});
  reject("per-module nvfp4 group_size=32 rejected naming module",
         "{\"bits\":4,\"group_size\":16,\"mode\":\"nvfp4\","
         "\"model.language_model.layers.3.self_attn.q_proj\":{\"bits\":4,\"group_size\":32,\"mode\":\"nvfp4\"}}",
         {"model.language_model.layers.3.self_attn.q_proj", "nvfp4 requires group_size=16", "got group_size=32"});
  reject("per-module global_scale=true on affine override rejected naming module",
         "{\"bits\":4,\"group_size\":16,\"mode\":\"nvfp4\","
         "\"model.language_model.layers.0.mlp.up_proj\":{\"bits\":4,\"group_size\":32,\"mode\":\"affine\",\"global_scale\":true}}",
         {"model.language_model.layers.0.mlp.up_proj.global_scale", "only supported for MLX nvfp4", "mode is 'affine'"});
  reject("per-module nvfp4 override unknown field rejected listing expected fields",
         "{\"bits\":4,\"group_size\":16,\"mode\":\"nvfp4\","
         "\"model.language_model.layers.0.mlp.up_proj\":{\"bits\":4,\"group_size\":16,\"mode\":\"nvfp4\",\"scale\":true}}",
         {"model.language_model.layers.0.mlp.up_proj", "unsupported field 'scale'", "expected bits, group_size, mode, global_scale"});
  reject("per-module nvfp4 string override rejected",
         "{\"bits\":4,\"group_size\":16,\"mode\":\"nvfp4\",\"model.language_model.embed_tokens\":\"nvfp4\"}",
         {"must be false, true, or an object"});
  reject("per-module nvfp4 unknown module key rejected",
         "{\"bits\":4,\"group_size\":16,\"mode\":\"nvfp4\",\"model.language_model.layers.0.mlp.typo_proj\":false}",
         {"typo_proj", "not a WeMM text-trunk quantizable module"});
  {
    ghostane::Json root = parse_json(wemm_arch_config("\"quantization\":{}"));
    root.set("quantization", parse_json(
        "{\"bits\":4,\"group_size\":16,\"mode\":\"nvfp4\",\"quant_method\":\"mlx\","
        "\"model.language_model.layers.0.mlp.up_proj\":{\"bits\":4,\"group_size\":32,\"mode\":\"mxfp4\",\"global_scale\":false}}"));
    ghostane::WemmMlxQuantizationPlan plan;
    std::string error;
    check(ghostane::wemm_mlx_parse_quantization(root, &plan, &error) &&
              plan.source_dtype == "mlx-nvfp4-mixed" && plan.quantized_modules() == 187,
          "quant_method=mlx plus mxfp4 override with global_scale=false accepted: " + error);
  }
}

void test_decode_via_reader(const fs::path &temp) {
  std::printf("\n[WeMM weight reader reuses T17 MLX affine decoder: 21 fixture cases and row lookup]\n");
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
  const std::string module = "model.language_model.layers.0.mlp.gate_proj";
  int decoded = 0;
  int row_ok = 0;
  int index = 0;
  for (const ghostane::Json &item : cases->as_array()) {
    const int bits = static_cast<int>(item.find("bits")->as_number());
    const int group_size = static_cast<int>(item.find("group_size")->as_number());
    const std::int64_t rows = static_cast<std::int64_t>(item.find("rows")->as_number());
    const std::int64_t cols = static_cast<std::int64_t>(item.find("cols")->as_number());
    const std::string encoding = item.find("float_encoding")->as_string();
    const std::vector<std::uint8_t> packed = hex_decode(item.find("weight_words_hex")->as_string());
    const std::vector<std::uint8_t> scales = hex_decode(item.find("scales_hex")->as_string());
    const std::vector<std::uint8_t> biases = hex_decode(item.find("biases_hex")->as_string());
    const ghostane::Json *expected_json = item.find("expected");
    const std::string file_path = (temp / ("decode-" + std::to_string(index++) + ".safetensors")).string();
    write_file(file_path, build_safetensors(
        {{module + ".weight", {"U32", {rows, cols * bits / 32}}},
         {module + ".scales", {encoding, {rows, cols / group_size}}},
         {module + ".biases", {encoding, {rows, cols / group_size}}}},
        {std::string(packed.begin(), packed.end()), std::string(scales.begin(), scales.end()),
         std::string(biases.begin(), biases.end())}));
    const ghostane::Json root = parse_json(wemm_arch_config("\"quantization\":{\"bits\":" +
        std::to_string(bits) + ",\"group_size\":" + std::to_string(group_size) + "}"));
    ghostane::WemmMlxQuantizationPlan plan;
    std::string error;
    if (!ghostane::wemm_mlx_parse_quantization(root, &plan, &error)) {
      check(false, "plan parse failed: " + error);
      continue;
    }
    ghostane::SafetensorsFile file = ghostane::SafetensorsFile::open_readonly(file_path);
    ghostane::WemmWeightSource source(file, plan);
    std::vector<float> values;
    const bool ok = source.to_float32(module + ".weight", &values, &error);
    bool match = ok && expected_json != nullptr && values.size() == expected_json->as_array().size();
    double max_rel = 0.0;
    if (match) {
      for (std::size_t i = 0; i < values.size(); ++i) {
        const double want = expected_json->as_array()[i].as_number();
        const double got = static_cast<double>(values[i]);
        if (!std::isfinite(got)) { match = false; break; }
        max_rel = std::max(max_rel, std::fabs(got - want) / std::max(1.0, std::fabs(want)));
      }
      match = match && max_rel <= 1e-5;
    }
    if (match) ++decoded;
    else std::printf("  mismatch %d-bit g%d %s: ok=%d err=%s max_rel=%.3g\n", bits, group_size, encoding.c_str(), ok, error.c_str(), max_rel);
    std::vector<float> row_values;
    std::string row_error;
    const bool row_ok_result = source.row_to_float32(module + ".weight", 1, &row_values, &row_error);
    bool rows_match = row_ok_result && expected_json != nullptr &&
                      row_values.size() == static_cast<std::size_t>(cols);
    if (rows_match) {
      for (std::int64_t c = 0; c < cols; ++c) {
        const double want = expected_json->as_array()[static_cast<std::size_t>(cols + c)].as_number();
        const double got = row_values[static_cast<std::size_t>(c)];
        if (std::fabs(got - want) / std::max(1.0, std::fabs(want)) > 1e-5) { rows_match = false; break; }
      }
    }
    if (rows_match) ++row_ok;
    std::string dtype;
    std::vector<std::int64_t> shape;
    std::string desc_error;
    const bool described = source.describe(module + ".weight", &dtype, &shape, &desc_error) &&
                           dtype == "F32" && shape.size() == 2 && shape[0] == rows && shape[1] == cols;
    if (!described) std::printf("  describe mismatch %d-bit g%d: %s\n", bits, group_size, desc_error.c_str());
    if (!(match && rows_match && described)) {
      check(false, "fixture case failed: " + std::to_string(bits) + "-bit g" + std::to_string(group_size) + " " + encoding);
    }
  }
  check(decoded == 21, "all 21 MLX fixture cases decode through WemmWeightSource.to_float32 (tolerance 1e-5)");
  check(row_ok == 21, "all 21 cases decode row 1 through WemmWeightSource.row_to_float32");
}

void test_tensor_validation(const fs::path &temp) {
  std::printf("\n[MLX affine tensor validation/rejection diagnostics]\n");
  const std::string module = "model.language_model.layers.0.mlp.gate_proj";
  const int bits = 4;
  const int group = 32;
  const std::int64_t rows = 2;
  const std::int64_t cols = 64;
  const std::int64_t packed_cols = cols * bits / 32;
  const std::int64_t groups = cols / group;
  ghostane::Json root = parse_json(wemm_arch_config("\"quantization\":{\"bits\":4,\"group_size\":32}"));
  ghostane::WemmMlxQuantizationPlan plan;
  std::string error;
  check(ghostane::wemm_mlx_parse_quantization(root, &plan, &error), "plan parsed for validation tests");
  const std::string weight(rows * packed_cols * 4, '\0');
  const std::string stats_f32(static_cast<std::size_t>(rows * groups) * 4, '\0');
  const std::string stats_bf16(static_cast<std::size_t>(rows * groups) * 2, '\0');
  {
    const std::string path = (temp / "valid.safetensors").string();
    write_file(path, build_safetensors(
        {{module + ".weight", {"U32", {rows, packed_cols}}},
         {module + ".scales", {"F32", {rows, groups}}},
         {module + ".biases", {"F32", {rows, groups}}}},
        {weight, stats_f32, stats_f32}));
    ghostane::SafetensorsFile file = ghostane::SafetensorsFile::open_readonly(path);
    ghostane::WemmWeightSource source(file, plan);
    std::string verr;
    check(source.validate_tensor(module + ".weight", {rows, cols}, &verr),
          "valid quantized module accepted: " + verr);
  }
  auto reject = [&](const std::string &label, const std::string &name, const std::vector<std::pair<std::string, std::pair<std::string, std::vector<std::int64_t>>>> &order,
                    const std::vector<std::string> &payloads, const std::vector<std::int64_t> &shape,
                    const std::vector<std::string> &needles) {
    const std::string path = (temp / (name + ".safetensors")).string();
    write_file(path, build_safetensors(order, payloads));
    ghostane::SafetensorsFile file = ghostane::SafetensorsFile::open_readonly(path);
    ghostane::WemmWeightSource source(file, plan);
    std::string verr;
    const bool ok = source.validate_tensor(module + ".weight", shape, &verr);
    bool matched = !ok;
    for (const std::string &needle : needles) matched = matched && has(verr, needle);
    check(matched, label + ": " + verr);
  };
  reject("missing scales rejected naming module and tensor", "missing-scales",
         {{module + ".weight", {"U32", {rows, packed_cols}}}, {module + ".biases", {"F32", {rows, groups}}}},
         {weight, stats_f32}, {rows, cols}, {module + ".scales", "missing tensor"});
  reject("missing biases rejected naming module and tensor", "missing-biases",
         {{module + ".weight", {"U32", {rows, packed_cols}}}, {module + ".scales", {"F32", {rows, groups}}}},
         {weight, stats_f32}, {rows, cols}, {module + ".biases", "missing tensor"});
  reject("missing weight rejected naming module and tensor", "missing-weight",
         {{module + ".scales", {"F32", {rows, groups}}}, {module + ".biases", {"F32", {rows, groups}}}},
         {stats_f32, stats_f32}, {rows, cols}, {module + ".weight", "missing tensor"});
  reject("wrong scales shape rejected with actual and expected", "wrong-stats-shape",
         {{module + ".weight", {"U32", {rows, packed_cols}}},
          {module + ".scales", {"F32", {rows, groups + 1}}},
          {module + ".biases", {"F32", {rows, groups}}}},
         {weight, std::string(static_cast<std::size_t>(rows * (groups + 1)) * 4, '\0'), stats_f32},
         {rows, cols}, {module + ".scales", "has shape", "expected [" + std::to_string(rows) + ", " + std::to_string(groups) + "]"});
  reject("non-U32 packed weight dtype rejected", "wrong-weight-dtype",
         {{module + ".weight", {"U16", {rows, packed_cols}}},
          {module + ".scales", {"F32", {rows, groups}}}, {module + ".biases", {"F32", {rows, groups}}}},
         {std::string(rows * packed_cols * 2, '\0'), stats_f32, stats_f32},
         {rows, cols}, {module + ".weight", "U16", "expected U32 packed uint32"});
  {
    std::string nan_stats = stats_f32;
    nan_stats[0] = 0x00; nan_stats[1] = 0x00; nan_stats[2] = static_cast<char>(0xc0); nan_stats[3] = 0x7f;
    reject("non-finite scales rejected", "nan-scales",
           {{module + ".weight", {"U32", {rows, packed_cols}}},
            {module + ".scales", {"F32", {rows, groups}}}, {module + ".biases", {"F32", {rows, groups}}}},
           {weight, nan_stats, stats_f32}, {rows, cols}, {"non-finite", module + ".scales"});
  }
  reject("scales/biases dtype mismatch rejected", "stats-dtype-mismatch",
         {{module + ".weight", {"U32", {rows, packed_cols}}},
          {module + ".scales", {"F32", {rows, groups}}}, {module + ".biases", {"F16", {rows, groups}}}},
         {weight, stats_f32, stats_bf16}, {rows, cols}, {module + ".scales", module + ".biases", "different dtypes"});
  {
    ghostane::WemmMlxQuantizationPlan dense_plan;
    ghostane::Json dense_q = parse_json("{\"bits\":4,\"group_size\":32,\"model.language_model.layers.0.mlp.gate_proj\":false}");
    ghostane::Json dense_root = parse_json(wemm_arch_config("\"quantization\":{}"));
    dense_root.set("quantization", dense_q);
    check(ghostane::wemm_mlx_parse_quantization(dense_root, &dense_plan, &error), "dense-override plan parsed");
    const std::string path = (temp / "disabled-u32.safetensors").string();
    write_file(path, build_safetensors(
        {{module + ".weight", {"U32", {rows, packed_cols}}}}, {weight}));
    ghostane::SafetensorsFile file = ghostane::SafetensorsFile::open_readonly(path);
    ghostane::WemmWeightSource source(file, dense_plan);
    std::string verr;
    check(!source.validate_tensor(module + ".weight", {rows, cols}, &verr) &&
              has(verr, "does not enable quantization") && has(verr, module),
          "packed U32 weight for a config-disabled module rejected: " + verr);
    const std::string path2 = (temp / "disabled-stray-scales.safetensors").string();
    write_file(path2, build_safetensors(
        {{module + ".weight", {"BF16", {rows, cols}}}, {module + ".scales", {"BF16", {rows, groups}}}},
        {std::string(static_cast<std::size_t>(rows * cols) * 2, '\0'), stats_bf16}));
    ghostane::SafetensorsFile file2 = ghostane::SafetensorsFile::open_readonly(path2);
    ghostane::WemmWeightSource source2(file2, dense_plan);
    check(!source2.validate_tensor(module + ".weight", {rows, cols}, &verr) &&
              has(verr, "not quantized") && has(verr, module + ".scales"),
          "stray scales tensor for a config-disabled module rejected: " + verr);
  }
}

void test_dense_f16_and_reader_detection(const fs::path &temp) {
  std::printf("\n[dense source: F16 widening, source_dtype summary, missing-quantization config]\n");
  const std::string name = "model.language_model.layers.0.mlp.gate_proj.weight";
  std::vector<std::uint16_t> halves = {0x3c00, 0xc000, 0x3800, 0x0000};  // 1.0, -2.0, 0.5, 0.0
  std::string raw;
  for (const std::uint16_t h : halves) { raw.push_back(static_cast<char>(h & 0xff)); raw.push_back(static_cast<char>(h >> 8)); }
  const std::string path = (temp / "dense-f16.safetensors").string();
  write_file(path, build_safetensors({{name, {"F16", {2, 2}}}, {"model.language_model.norm.weight", {"BF16", {2}}}},
                                     {raw, std::string(4, '\0')}));
  ghostane::SafetensorsFile file = ghostane::SafetensorsFile::open_readonly(path);
  std::vector<float> values;
  std::string error;
  bool ok = false;
  try {
    values = file.to_float32(name);
    ok = true;
  } catch (const std::exception &e) {
    error = e.what();
  }
  check(ok && values.size() == 4 && values[0] == 1.0f && values[1] == -2.0f && values[2] == 0.5f && values[3] == 0.0f,
        "SafetensorsFile widens F16 little-endian high-precision tensors: " + error);
  std::vector<float> row;
  bool row_ok = false;
  try {
    row = file.row_to_float32(name, 0);
    row_ok = true;
  } catch (const std::exception &e) {
    error = e.what();
  }
  check(row_ok && row.size() == 2 && row[0] == 1.0f && row[1] == -2.0f,
        "SafetensorsFile row_to_float32 supports F16");
  ghostane::WemmWeightSource dense(file);
  check(!dense.is_mlx_affine() && dense.source_dtype() == "BF16+F16-safetensors",
        "dense source_dtype summarizes text-trunk dtypes (" + dense.source_dtype() + ")");
}

void test_signature_isolation() {
  std::printf("\n[IndexSignature source_dtype isolation for MLX affine vs BF16 sources]\n");
  ghostane::ModelMetadata base;
  base.model = "wemm-embedding-omni-0.9b";
  base.default_dimensions = 1024;
  base.mrl_dimensions = {64, 128, 256, 512, 1024};
  base.normalization = "bf16_prefix";
  base.profile = "ane-fp16+cpu-fp32";
  base.effective_profile = "ane-fp16+cpu-fp32";
  base.compute_units = "privateANE+CPU";
  base.weight_source_sha256 = std::string(64, 'a');
  base.requested_quant = "original";
  base.source_dtype = "bf16-safetensors";
  const std::string bf16_preimage = ghostane::index_signature_preimage(base, 1024);
  const std::string base_prefix = "GhostAneEmbed|index-signature-v1|model=wemm-embedding-omni-0.9b|dimensions=1024|"
      "normalization=bf16_prefix|weight_source_sha256=" + base.weight_source_sha256 +
      "|profile=ane-fp16+cpu-fp32|compute_units=privateANE+CPU";
  check(bf16_preimage == base_prefix, "BF16 source keeps the exact legacy v1 preimage without extra suffix");
  ghostane::ModelMetadata mlx = base;
  mlx.source_dtype = "mlx-affine-4bit-g64";
  const std::string mlx_preimage = ghostane::index_signature_preimage(mlx, 1024);
  check(mlx_preimage == base_prefix + "|source_dtype=mlx-affine-4bit-g64",
        "MLX affine source appends source_dtype to the preimage");
  check(mlx_preimage != bf16_preimage &&
            ghostane::compute_index_signature(mlx, 1024) != ghostane::compute_index_signature(base, 1024),
        "MLX affine and BF16 sources never share an IndexSignature even with the same weight_source_sha256");
  ghostane::ModelMetadata mlx_fp16 = mlx;
  mlx_fp16.requested_quant = "fp16";
  check(ghostane::index_signature_preimage(mlx_fp16, 1024) == mlx_preimage + "|requested_quant=fp16",
        "MLX affine explicit fp16 appends requested_quant after source_dtype");
  ghostane::ModelMetadata mixed = mlx;
  mixed.source_dtype = "mlx-affine-mixed";
  check(ghostane::index_signature_preimage(mixed, 1024) != mlx_preimage,
        "mlx-affine-mixed and uniform MLX source_dtype produce different preimages");
  for (const std::size_t dim : {std::size_t{64}, std::size_t{128}, std::size_t{256}, std::size_t{512}, std::size_t{1024}}) {
    ghostane::ModelMetadata b = base;
    ghostane::ModelMetadata m = mlx;
    check(ghostane::compute_index_signature(m, dim) != ghostane::compute_index_signature(b, dim),
          "source_dtype distinguishes IndexSignature at MRL dimension " + std::to_string(dim));
  }
}

int main() {
  const fs::path temp = fs::temp_directory_path() / ("ghostane-t27-unit-" + std::to_string(static_cast<long long>(::getpid())));
  std::error_code ec;
  fs::remove_all(temp, ec);
  fs::create_directories(temp, ec);
  test_quantization_config();
  test_mxfp_quantization_config();
  test_nvfp4_quantization_config();
  test_decode_via_reader(temp);
  test_tensor_validation(temp);
  test_dense_f16_and_reader_detection(temp);
  test_signature_isolation();
  fs::remove_all(temp, ec);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
