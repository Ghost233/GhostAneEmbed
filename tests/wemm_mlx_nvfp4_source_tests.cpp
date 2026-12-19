// T53b2 unit tests for WeMM MLX NVFP4 import: T18b shared FP4/FP8/global_scale
// decoder reuse through WemmWeightSource, mixed nvfp4/mxfp/affine/false plans,
// structural/payload rejection diagnostics, source_dtype IndexSignature and
// private-ANE cache key/index isolation. Synthetic safetensors only; no ANE.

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

#include "ane_quant.h"
#include "json_dom.h"
#include "model_metadata.h"
#include "wemm_ane_cache.h"
#include "wemm_mlx_source.h"
#include "wemm_weights.h"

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

std::string f32_bytes(float value) {
  std::string out(sizeof(value), '\0');
  std::memcpy(out.data(), &value, sizeof(value));
  return out;
}

std::string repeat_bytes(std::size_t count, unsigned char value) {
  return std::string(count, static_cast<char>(value));
}

void test_nvfp4_decode_and_validation(const fs::path &temp) {
  std::printf("\n[T53b2 MLX NVFP4 decoder reuse, row lookup, mixed nvfp4/mxfp/affine/false decode and structural rejections]\n");
  const std::string module = "model.language_model.layers.0.mlp.gate_proj";
  auto parse_plan = [&](const std::string &quant_json, ghostane::WemmMlxQuantizationPlan *plan,
                        std::string *error) -> bool {
    ghostane::Json root = parse_json(wemm_arch_config("\"quantization\":{}"));
    root.set("quantization", parse_json(quant_json));
    return ghostane::wemm_mlx_parse_quantization(root, plan, error);
  };
  ghostane::Json fixture;
  try {
    fixture = parse_json(read_file(GHOSTANE_T18B_FIXTURE));
  } catch (const std::exception &e) {
    check(false, std::string("cannot parse T18b NVFP4 unit fixture: ") + e.what());
    return;
  }
  const ghostane::Json *cases = fixture.find("cases");
  check(cases != nullptr && cases->is_array() && cases->as_array().size() == 9,
        "T18b NVFP4 fixture contains 9 MLX CPU dequantize/raw OCP E2M1/E4M3FN cases");
  if (cases == nullptr || !cases->is_array()) return;
  int decoded = 0, row_ok = 0, validated = 0, described = 0, index = 0, global_cases = 0;
  for (const ghostane::Json &item : cases->as_array()) {
    const std::string mode = item.find("mode")->as_string();
    const int bits = static_cast<int>(item.find("bits")->as_number());
    const int group_size = static_cast<int>(item.find("group_size")->as_number());
    const std::int64_t rows = static_cast<std::int64_t>(item.find("rows")->as_number());
    const std::int64_t cols = static_cast<std::int64_t>(item.find("cols")->as_number());
    const std::vector<std::uint8_t> packed = hex_decode(item.find("weight_words_hex")->as_string());
    const std::vector<std::uint8_t> scales = hex_decode(item.find("scales_hex")->as_string());
    const ghostane::Json *expected = item.find("expected");
    const ghostane::Json *global_json = item.find("global_scale");
    const bool has_global = global_json != nullptr;
    std::string quant_json = "{\"bits\":" + std::to_string(bits) + ",\"group_size\":" +
                             std::to_string(group_size) + ",\"mode\":\"" + mode + "\"" +
                             (has_global ? ",\"global_scale\":true" : std::string()) + "}";
    ghostane::WemmMlxQuantizationPlan plan;
    std::string error;
    if (!parse_plan(quant_json, &plan, &error)) {
      check(false, "NVFP4 plan parse failed for case " + std::to_string(index) + ": " + error);
      continue;
    }
    const std::string path = (temp / ("nvfp4-decode-" + std::to_string(index++) + ".safetensors")).string();
    std::vector<std::pair<std::string, std::pair<std::string, std::vector<std::int64_t>>>> order = {
        {module + ".weight", {"U32", {rows, cols * bits / 32}}},
        {module + ".scales", {"U8", {rows, cols / group_size}}}};
    std::vector<std::string> payloads = {std::string(packed.begin(), packed.end()),
                                         std::string(scales.begin(), scales.end())};
    if (has_global) {
      order.push_back({module + ".global_scale", {"F32", {}}});
      payloads.push_back(f32_bytes(static_cast<float>(global_json->as_number())));
      ++global_cases;
    }
    write_file(path, build_safetensors(order, payloads));
    ghostane::SafetensorsFile file = ghostane::SafetensorsFile::open_readonly(path);
    ghostane::WemmWeightSource source(file, plan);
    std::vector<float> values;
    const bool ok = source.to_float32(module + ".weight", &values, &error);
    bool match = ok && expected != nullptr && expected->is_array() &&
                 values.size() == expected->as_array().size() &&
                 values.size() == static_cast<std::size_t>(rows * cols);
    double max_rel = 0.0;
    if (match) {
      for (std::size_t i = 0; i < values.size(); ++i) {
        const double want = expected->as_array()[i].as_number();
        const double got = static_cast<double>(values[i]);
        if (!std::isfinite(got)) { match = false; break; }
        max_rel = std::max(max_rel, std::fabs(got - want) / std::max(1.0, std::fabs(want)));
      }
      match = match && max_rel <= 1e-6;
    }
    if (match) ++decoded;
    else std::printf("  mismatch idx %d (global=%d): ok=%d err=%s max_rel=%.3g\n", index - 1, has_global, ok,
                     error.c_str(), max_rel);
    bool rows_match = true;
    for (const std::int64_t probe_row : {std::int64_t{0}, rows - 1}) {
      std::vector<float> row_values;
      std::string row_error;
      if (!source.row_to_float32(module + ".weight", probe_row, &row_values, &row_error) ||
          row_values.size() != static_cast<std::size_t>(cols) || expected == nullptr) {
        rows_match = false;
        break;
      }
      for (std::int64_t c = 0; c < cols; ++c) {
        const double want = expected->as_array()[static_cast<std::size_t>(probe_row * cols + c)].as_number();
        const double got = row_values[static_cast<std::size_t>(c)];
        if (std::fabs(got - want) / std::max(1.0, std::fabs(want)) > 1e-6) { rows_match = false; break; }
      }
    }
    if (rows_match) ++row_ok;
    std::string verr;
    if (source.validate_tensor(module + ".weight", {rows, cols}, &verr)) ++validated;
    std::string dtype;
    std::vector<std::int64_t> shape;
    std::string derr;
    if (source.describe(module + ".weight", &dtype, &shape, &derr) && dtype == "F32" &&
        shape == std::vector<std::int64_t>({rows, cols})) ++described;
  }
  check(decoded == 9, "all 9 NVFP4 fixture cases decode through WemmWeightSource.to_float32 via shared T18b kernel (1e-6)");
  check(global_cases == 3, "NVFP4 fixture covers three global_scale cases (F32/BF16 gaussian + raw all-codes)");
  check(row_ok == 9, "all 9 NVFP4 fixture cases decode first/last rows through WemmWeightSource.row_to_float32");
  check(validated == 9, "all 9 valid NVFP4 fixture tensors pass validate_tensor");
  check(described == 9, "all 9 NVFP4 quantized tensors describe as logical F32 [rows, cols]");

  // Uniform plan classification and weight conversion routes.
  {
    ghostane::WemmMlxQuantizationPlan plain;
    std::string err;
    const bool parsed = parse_plan("{\"bits\":4,\"group_size\":16,\"mode\":\"nvfp4\"}", &plain, &err);
    check(parsed && plain.source_dtype == "mlx-nvfp4-g16" && plain.mode == "nvfp4" && plain.default_bits == 4 &&
              plain.default_group_size == 16 && !plain.default_global_scale && plain.modules.size() == 187 &&
              plain.quantized_modules() == 187,
          "uniform plain nvfp4 g16 bits=4 accepted: source_dtype=mlx-nvfp4-g16, 187 modules: " + err);
    const std::string path = (temp / "nvfp4-uniform-route.safetensors").string();
    write_file(path, build_safetensors({{module + ".weight", {"U32", {1, 1}}}, {module + ".scales", {"U8", {1, 1}}}},
                                       {repeat_bytes(4, 0x11), repeat_bytes(1, 0x38)}));
    ghostane::SafetensorsFile file = ghostane::SafetensorsFile::open_readonly(path);
    ghostane::WemmWeightSource source(file, plain);
    check(source.is_mlx_affine() && source.uses_nvfp4() && !source.uses_mxfp() && source.source_dtype() == "mlx-nvfp4-g16" &&
              source.weight_conversion(false) == "mlx-nvfp4-g16-dequant-to-cpu-fp32-then-ane-fp16" &&
              source.weight_conversion(true) == "mlx-nvfp4-g16-dequant-to-cpu-fp32-then-ane-w8a16",
          "uniform NVFP4 source reports nvfp4 family and actual source_dtype weight_conversion routes");
  }

  // Mixed plan: default nvfp4, mxfp4, mxfp8, affine, nvfp4+global_scale and false BF16.
  const std::string embed = "model.language_model.embed_tokens";
  const std::string up = "model.language_model.layers.0.mlp.up_proj";
  const std::string qkv = "model.language_model.layers.0.linear_attn.in_proj_qkv";
  const std::string mxfp8_mod = "model.language_model.layers.3.self_attn.q_proj";
  const std::string down = "model.language_model.layers.0.mlp.down_proj";
  ghostane::WemmMlxQuantizationPlan mixed_plan;
  std::string mixed_error;
  const bool mixed_ok = parse_plan(
      "{\"bits\":4,\"group_size\":16,\"mode\":\"nvfp4\","
      "\"" + embed + "\":false,"
      "\"" + up + "\":{\"bits\":4,\"group_size\":16,\"mode\":\"nvfp4\",\"global_scale\":true},"
      "\"" + qkv + "\":{\"bits\":4,\"group_size\":32,\"mode\":\"mxfp4\"},"
      "\"" + mxfp8_mod + "\":{\"bits\":8,\"group_size\":32,\"mode\":\"mxfp8\"},"
      "\"" + down + "\":{\"bits\":4,\"group_size\":32,\"mode\":\"affine\"}}",
      &mixed_plan, &mixed_error);
  check(mixed_ok && mixed_plan.source_dtype == "mlx-nvfp4-mixed", "mixed NVFP4 decode plan parsed with source_dtype=mlx-nvfp4-mixed: " + mixed_error);
  const std::int64_t mrows = 2, mcols = 32;
  const std::string gate_w = repeat_bytes(mrows * mcols / 2, 0x11);  // E2M1 code 1 => 0.5
  const std::string gate_s = repeat_bytes(mrows * (mcols / 16), 0x38);  // E4M3FN 1.0
  const std::string up_w = repeat_bytes(mrows * mcols / 2, 0x22);  // E2M1 code 2 => 1.0
  const std::string up_s = repeat_bytes(mrows * (mcols / 16), 0x40);  // E4M3FN 2.0
  const std::string qkv_w = repeat_bytes(mrows * mcols / 2, 0x21);  // 0.5,1.0 alternating
  const std::string mxfp4_s = repeat_bytes(mrows * (mcols / 32), 127);
  const std::string mxfp8_w = repeat_bytes(mrows * mcols, 0x38);  // E4M3FN 1.0
  const std::string mxfp8_s = repeat_bytes(mrows * (mcols / 32), 127);
  const std::string affine_w = repeat_bytes(mrows * mcols / 2, 0x11);  // 4-bit q=1
  std::string embed_w;
  for (int i = 0; i < mrows * mcols; ++i) { embed_w.push_back(static_cast<char>(0x80)); embed_w.push_back(static_cast<char>(0x3F)); }
  const std::string mixed_path = (temp / "nvfp4-mixed-decode.safetensors").string();
  write_file(mixed_path, build_safetensors(
      {{module + ".weight", {"U32", {mrows, mcols * 4 / 32}}},
       {module + ".scales", {"U8", {mrows, mcols / 16}}},
       {up + ".weight", {"U32", {mrows, mcols * 4 / 32}}},
       {up + ".scales", {"U8", {mrows, mcols / 16}}},
       {up + ".global_scale", {"F32", {}}},
       {qkv + ".weight", {"U32", {mrows, mcols * 4 / 32}}},
       {qkv + ".scales", {"U8", {mrows, mcols / 32}}},
       {mxfp8_mod + ".weight", {"U32", {mrows, mcols * 8 / 32}}},
       {mxfp8_mod + ".scales", {"U8", {mrows, mcols / 32}}},
       {down + ".weight", {"U32", {mrows, mcols * 4 / 32}}},
       {down + ".scales", {"F32", {mrows, mcols / 32}}},
       {down + ".biases", {"F32", {mrows, mcols / 32}}},
       {embed + ".weight", {"BF16", {mrows, mcols}}}},
      {gate_w, gate_s, up_w, up_s, f32_bytes(5376.0f), qkv_w, mxfp4_s, mxfp8_w, mxfp8_s, affine_w,
       f32_bytes(0.5f) + f32_bytes(0.5f), f32_bytes(0.25f) + f32_bytes(0.25f), embed_w}));
  ghostane::SafetensorsFile mixed_file = ghostane::SafetensorsFile::open_readonly(mixed_path);
  ghostane::WemmWeightSource mixed_source(mixed_file, mixed_plan);
  check(mixed_source.uses_nvfp4() && mixed_source.uses_mxfp() && mixed_source.is_mlx_affine() &&
            mixed_source.weight_conversion(false) == "mlx-nvfp4-mixed-dequant-to-cpu-fp32-then-ane-fp16" &&
            mixed_source.weight_conversion(true) == "mlx-nvfp4-mixed-dequant-to-cpu-fp32-then-ane-w8a16",
        "mixed NVFP4 source reports actual source_dtype and weight_conversion route");
  auto all_close = [](const std::vector<float> &values, float want) {
    for (const float v : values) if (!std::isfinite(v) || std::fabs(v - want) > 1e-5f) return false;
    return !values.empty();
  };
  {
    std::vector<float> values;
    std::string err, verr;
    bool ok = mixed_source.to_float32(module + ".weight", &values, &err) &&
              mixed_source.validate_tensor(module + ".weight", {mrows, mcols}, &verr) &&
              values.size() == static_cast<std::size_t>(mrows * mcols) && all_close(values, 0.5f);
    std::vector<float> row;
    ok = ok && mixed_source.row_to_float32(module + ".weight", 1, &row, &err) && row.size() == static_cast<std::size_t>(mcols) &&
         all_close(row, 0.5f);
    check(ok, "mixed default nvfp4 gate_proj decodes full matrix and row via shared T18b decoder: " + err + verr);
  }
  {
    std::vector<float> values;
    std::string err, verr;
    const bool ok = mixed_source.to_float32(up + ".weight", &values, &err) &&
                    mixed_source.validate_tensor(up + ".weight", {mrows, mcols}, &verr) &&
                    values.size() == static_cast<std::size_t>(mrows * mcols) && all_close(values, 4.0f);
    std::vector<float> row0, row1;
    const bool rows = mixed_source.row_to_float32(up + ".weight", 0, &row0, &err) &&
                      mixed_source.row_to_float32(up + ".weight", 1, &row1, &err) && all_close(row0, 4.0f) && all_close(row1, 4.0f);
    check(ok && rows, "mixed nvfp4 global_scale override up_proj decodes 1.0*2.0*global_scale/(448*6)=4.0: " + err + verr);
  }
  {
    std::vector<float> values;
    std::string err, verr;
    bool ok = mixed_source.to_float32(qkv + ".weight", &values, &err) &&
              mixed_source.validate_tensor(qkv + ".weight", {mrows, mcols}, &verr) && values.size() == static_cast<std::size_t>(mrows * mcols);
    for (std::size_t i = 0; ok && i < values.size(); ++i) ok = std::fabs(values[i] - ((i % 2 == 0) ? 0.5f : 1.0f)) <= 1e-5f;
    check(ok, "mixed mxfp4 override in_proj_qkv still decodes through shared T18a kernel: " + err + verr);
  }
  {
    std::vector<float> values;
    std::string err, verr;
    const bool ok = mixed_source.to_float32(mxfp8_mod + ".weight", &values, &err) &&
                    mixed_source.validate_tensor(mxfp8_mod + ".weight", {mrows, mcols}, &verr) && all_close(values, 1.0f);
    check(ok, "mixed mxfp8 override q_proj still decodes through shared T18a kernel: " + err + verr);
  }
  {
    std::vector<float> values;
    std::string err, verr;
    const bool ok = mixed_source.to_float32(down + ".weight", &values, &err) &&
                    mixed_source.validate_tensor(down + ".weight", {mrows, mcols}, &verr) && all_close(values, 0.75f);
    check(ok, "mixed affine override down_proj still decodes q*scale+bias: " + err + verr);
  }
  {
    std::vector<float> values;
    std::string err, verr, dtype;
    std::vector<std::int64_t> shape;
    const bool ok = mixed_source.to_float32(embed + ".weight", &values, &err) &&
                    mixed_source.validate_tensor(embed + ".weight", {mrows, mcols}, &verr) && all_close(values, 1.0f) &&
                    mixed_source.describe(embed + ".weight", &dtype, &shape, &err) && dtype == "BF16" &&
                    shape == std::vector<std::int64_t>({mrows, mcols});
    check(ok, "mixed false override embed_tokens stays high-precision BF16 and passes validation: " + err + verr);
  }

  // Structural and payload rejections shared by decode and validation.
  const std::int64_t rows = 2, cols = 32;
  const std::string a_path = (temp / "nvfp4-reject.safetensors").string();
  auto run_reject = [&](const std::string &label, const std::string &quant_json,
                        const std::vector<std::pair<std::string, std::pair<std::string, std::vector<std::int64_t>>>> &order,
                        const std::vector<std::string> &payloads, const std::vector<std::string> &needles) {
    ghostane::WemmMlxQuantizationPlan plan;
    std::string plan_error;
    if (!parse_plan(quant_json, &plan, &plan_error)) {
      check(false, label + ": plan parse failed: " + plan_error);
      return;
    }
    write_file(a_path, build_safetensors(order, payloads));
    ghostane::SafetensorsFile file = ghostane::SafetensorsFile::open_readonly(a_path);
    ghostane::WemmWeightSource source(file, plan);
    std::vector<float> values;
    std::string derr, verr;
    const bool decoded_ok = source.to_float32(module + ".weight", &values, &derr);
    const bool validated_ok = source.validate_tensor(module + ".weight", {rows, cols}, &verr);
    bool matched = !decoded_ok && !validated_ok;
    for (const std::string &needle : needles) matched = matched && has(derr, needle) && has(verr, needle);
    if (!matched) std::printf("  %s\n    decode: %s\n    validate: %s\n", label.c_str(), derr.c_str(), verr.c_str());
    check(matched, label + " [decode: " + derr + "] [validate: " + verr + "]");
  };
  const std::string q4 = "{\"bits\":4,\"group_size\":16,\"mode\":\"nvfp4\"}";
  const std::string q4gs = "{\"bits\":4,\"group_size\":16,\"mode\":\"nvfp4\",\"global_scale\":true}";
  const std::string w_payload = repeat_bytes(rows * cols / 2, 0);
  const std::string s_payload = repeat_bytes(rows * (cols / 16), 0x38);
  auto nv_tensors = [&]() {
    return std::vector<std::pair<std::string, std::pair<std::string, std::vector<std::int64_t>>>>{
        {module + ".weight", {"U32", {rows, cols * 4 / 32}}},
        {module + ".scales", {"U8", {rows, cols / 16}}}};
  };
  run_reject("nvfp4 missing scales rejected naming tensor", q4,
             {{module + ".weight", {"U32", {rows, cols * 4 / 32}}}}, {w_payload},
             {module + ".scales", "missing tensor"});
  run_reject("nvfp4 unexpected biases rejected explicitly", q4,
             {{module + ".weight", {"U32", {rows, cols * 4 / 32}}},
              {module + ".scales", {"U8", {rows, cols / 16}}},
              {module + ".biases", {"F32", {rows, cols / 16}}}},
             {w_payload, s_payload, repeat_bytes(rows * (cols / 16) * 4, 0)},
             {module + ".biases", "unexpected", "nvfp4 mode carries no biases"});
  run_reject("nvfp4 unexpected global_scale rejected when rule disables it", q4,
             {{module + ".weight", {"U32", {rows, cols * 4 / 32}}},
              {module + ".scales", {"U8", {rows, cols / 16}}},
              {module + ".global_scale", {"F32", {}}}},
             {w_payload, s_payload, f32_bytes(1.0f)},
             {module + ".global_scale", "unexpected tensor", "does not enable global_scale"});
  run_reject("nvfp4 missing global_scale rejected when rule enables it", q4gs, nv_tensors(), {w_payload, s_payload},
             {module + ".global_scale", "missing tensor", "F32 scalar global_scale required"});
  run_reject("nvfp4 global_scale F16 dtype rejected naming expected F32", q4gs,
             {{module + ".weight", {"U32", {rows, cols * 4 / 32}}},
              {module + ".scales", {"U8", {rows, cols / 16}}},
              {module + ".global_scale", {"F16", {}}}},
             {w_payload, s_payload, repeat_bytes(2, 0x3C)},
             {module + ".global_scale", "has dtype 'F16'", "expected F32 scalar global_scale"});
  run_reject("nvfp4 global_scale non-scalar shape rejected naming expected scalar", q4gs,
             {{module + ".weight", {"U32", {rows, cols * 4 / 32}}},
              {module + ".scales", {"U8", {rows, cols / 16}}},
              {module + ".global_scale", {"F32", {1}}}},
             {w_payload, s_payload, f32_bytes(1.0f)},
             {module + ".global_scale", "has shape [1]", "expected [] scalar F32 (4 bytes)"});
  for (const float bad_gs : {0.0f, -1.0f, std::numeric_limits<float>::quiet_NaN(),
                             std::numeric_limits<float>::infinity()}) {
    char label[96];
    std::snprintf(label, sizeof(label), "nvfp4 global_scale invalid value %.3g rejected by decode and validation", static_cast<double>(bad_gs));
    run_reject(label, q4gs,
               {{module + ".weight", {"U32", {rows, cols * 4 / 32}}},
                {module + ".scales", {"U8", {rows, cols / 16}}},
                {module + ".global_scale", {"F32", {}}}},
               {w_payload, s_payload, f32_bytes(bad_gs)},
               {module + ".global_scale", "must be a finite positive float32 scalar"});
  }
  run_reject("nvfp4 F32 scales dtype rejected naming expected U8", q4,
             {{module + ".weight", {"U32", {rows, cols * 4 / 32}}},
              {module + ".scales", {"F32", {rows, cols / 16}}}},
             {w_payload, repeat_bytes(rows * (cols / 16) * 4, 0)},
             {module + ".scales", "has dtype 'F32'", "expected U8 FP8 E4M3FN group scale bytes"});
  run_reject("nvfp4 scales built for group_size=32 rejected with actual/expected shape", q4,
             {{module + ".weight", {"U32", {rows, cols * 4 / 32}}},
              {module + ".scales", {"U8", {rows, cols / 32}}}},
             {w_payload, repeat_bytes(rows, 0x38)},
             {module + ".scales", "has shape [2, 1]", "expected [2, 2]"});
  run_reject("nvfp4 U16 packed weight dtype rejected", q4,
             {{module + ".weight", {"U16", {rows, cols * 4 / 32}}},
              {module + ".scales", {"U8", {rows, cols / 16}}}},
             {repeat_bytes(rows * (cols * 4 / 32) * 2, 0), s_payload},
             {module + ".weight", "has dtype 'U16'", "expected U32 packed uint32"});
  run_reject("nvfp4 truncated weight bytes rejected with expected byte count", q4, nv_tensors(),
             {repeat_bytes(rows * cols / 4, 0), s_payload},
             {module + ".weight", "byte size 16", "expected 32"});
  run_reject("nvfp4 packed width yielding non-grouped cols rejected", q4,
             {{module + ".weight", {"U32", {rows, 7}}},
              {module + ".scales", {"U8", {rows, 1}}}},
             {repeat_bytes(rows * 7 * 4, 0), repeat_bytes(rows, 0x38)},
             {"input dimension 56", "not divisible by group_size=16"});
  for (const unsigned char nan_code : {static_cast<unsigned char>(0x7F), static_cast<unsigned char>(0xFF)}) {
    std::string scales = s_payload;
    scales[1] = static_cast<char>(nan_code);
    char hex[8];
    std::snprintf(hex, sizeof(hex), "0x%02X", static_cast<unsigned>(nan_code));
    run_reject(std::string("nvfp4 E4M3FN NaN scale code ") + hex + " rejected locating row/group", q4, nv_tensors(),
               {w_payload, scales},
               {"invalid E4M3FN NaN scale code " + std::string(hex), "row 0 group 1", module + ".scales"});
  }
  {
    ghostane::WemmMlxQuantizationPlan bad = mixed_plan;
    for (auto &entry : bad.modules) {
      if (entry.module == module) entry.bits = 8;
    }
    ghostane::WemmWeightSource s(mixed_file, bad);
    std::vector<float> values;
    std::string derr, verr;
    const bool d = s.to_float32(module + ".weight", &values, &derr);
    const bool v = s.validate_tensor(module + ".weight", {mrows, mcols}, &verr);
    check(!d && !v && has(derr, "nvfp4 module") && has(derr, "requires bits=4") && has(derr, "got bits=8") &&
              has(verr, "requires bits=4"),
          "nvfp4 plan with bits=8 rejected by decoder/validator guard: " + derr);
  }
  {
    ghostane::WemmMlxQuantizationPlan bad = mixed_plan;
    for (auto &entry : bad.modules) {
      if (entry.module == module) entry.group_size = 32;
    }
    ghostane::WemmWeightSource s(mixed_file, bad);
    std::vector<float> values;
    std::string derr, verr;
    const bool d = s.to_float32(module + ".weight", &values, &derr);
    const bool v = s.validate_tensor(module + ".weight", {mrows, mcols}, &verr);
    check(!d && !v && has(derr, "requires group_size=16") && has(derr, "got group_size=32") && has(verr, "requires group_size=16"),
          "nvfp4 plan with group_size=32 rejected by decoder/validator guard: " + derr);
  }
  {
    ghostane::WemmMlxQuantizationPlan bad = mixed_plan;
    for (auto &entry : bad.modules) {
      if (entry.module == module) entry.global_scale = true;
    }
    ghostane::WemmWeightSource s(mixed_file, bad);
    std::vector<float> values;
    std::string derr, verr;
    const bool d = s.to_float32(module + ".weight", &values, &derr);
    const bool v = s.validate_tensor(module + ".weight", {mrows, mcols}, &verr);
    check(!d && !v && has(derr, module + ".global_scale") && has(derr, "missing tensor") && has(verr, "missing tensor"),
          "nvfp4 rule with global_scale=true but no scalar tensor rejected by decoder/validator: " + derr);
  }
}

void test_signature_isolation() {
  std::printf("\n[T53b2 IndexSignature isolation for NVFP4 source_dtype across 5 bf16_prefix MRL dimensions]\n");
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
  const std::string prefix = "GhostAneEmbed|index-signature-v1|model=wemm-embedding-omni-0.9b|dimensions=1024|"
      "normalization=bf16_prefix|weight_source_sha256=" + base.weight_source_sha256 +
      "|profile=ane-fp16+cpu-fp32|compute_units=privateANE+CPU";
  check(ghostane::index_signature_preimage(base, 1024) == prefix,
        "BF16 source keeps the exact legacy v1 preimage without source_dtype suffix");
  const std::vector<std::string> dtypes = {"mlx-affine-4bit-g64", "mlx-affine-mixed", "mlx-mxfp4-g32",
                                           "mlx-mxfp8-g32", "mlx-mxfp-mixed", "mlx-nvfp4-g16", "mlx-nvfp4-mixed"};
  for (const std::string &dtype : dtypes) {
    ghostane::ModelMetadata metadata = base;
    metadata.source_dtype = dtype;
    const std::string preimage = ghostane::index_signature_preimage(metadata, 1024);
    check(preimage == prefix + "|source_dtype=" + dtype,
          dtype + " appends source_dtype to the v1 IndexSignature preimage");
    ghostane::ModelMetadata fp16 = metadata;
    fp16.requested_quant = "fp16";
    check(ghostane::index_signature_preimage(fp16, 1024) == preimage + "|requested_quant=fp16",
          dtype + " explicit fp16 appends requested_quant after source_dtype");
    bool all_dims_distinct = true;
    for (const std::size_t dim : {std::size_t{64}, std::size_t{128}, std::size_t{256}, std::size_t{512},
                                  std::size_t{1024}}) {
      ghostane::ModelMetadata bf16 = base;
      ghostane::ModelMetadata other = metadata;
      other.source_dtype = dtype == "mlx-mxfp4-g32" ? "mlx-mxfp8-g32" : "mlx-mxfp4-g32";
      all_dims_distinct = all_dims_distinct &&
                          ghostane::compute_index_signature(metadata, dim) !=
                              ghostane::compute_index_signature(bf16, dim) &&
                          ghostane::compute_index_signature(metadata, dim) !=
                              ghostane::compute_index_signature(other, dim);
    }
    check(all_dims_distinct, dtype + " IndexSignature differs from BF16 and another MLX source_dtype at 64/128/256/512/1024");
  }
  for (const std::string &nv_dtype : {"mlx-nvfp4-g16", "mlx-nvfp4-mixed"}) {
    bool distinct = true;
    for (const std::string &other : dtypes) {
      if (other == nv_dtype) continue;
      for (const std::size_t dim : {std::size_t{64}, std::size_t{128}, std::size_t{256}, std::size_t{512}, std::size_t{1024}}) {
        ghostane::ModelMetadata a = base;
        ghostane::ModelMetadata b = base;
        a.source_dtype = nv_dtype;
        b.source_dtype = other;
        if (ghostane::compute_index_signature(a, dim) == ghostane::compute_index_signature(b, dim)) distinct = false;
      }
    }
    check(distinct, nv_dtype + " IndexSignature is distinct from every affine/MXFP source_dtype at all five MRL dimensions");
  }
  std::vector<std::string> signatures;
  for (const std::string &dtype : dtypes) {
    ghostane::ModelMetadata metadata = base;
    metadata.source_dtype = dtype;
    signatures.push_back(ghostane::compute_index_signature(metadata, 1024));
  }
  std::sort(signatures.begin(), signatures.end());
  check(std::adjacent_find(signatures.begin(), signatures.end()) == signatures.end(),
        "all seven MLX source_dtype values produce pairwise distinct 1024-d signatures");
}

void test_cache_isolation() {
  std::printf("\n[T53b2 private ANE FP16 cache key/index isolation by NVFP4 source_dtype]\n");
  const ghostane::WemmAnECacheSpec spec = ghostane::wemm_ane_cache_spec(ghostane::AneQuantMode::kOriginal);
  check(spec.cache_root_name == "wemm-ane-fp16" && spec.format_version == "wemm-ane-fp16-repack-v3" &&
            spec.manifest_profile == "ane-fp16" && spec.requested_quant == "original" &&
            spec.blob_extension == ".fp16",
        "original/fp16 keep shared wemm-ane-fp16-repack-v3 FP16 cache namespace");
  const std::string config_sha(64, '1');
  const std::string weights_sha(64, '2');
  const std::vector<std::string> dtypes = {"", "bf16-safetensors", "mlx-affine-4bit-g64", "mlx-affine-mixed",
                                           "mlx-mxfp4-g32", "mlx-mxfp8-g32", "mlx-mxfp-mixed",
                                           "mlx-nvfp4-g16", "mlx-nvfp4-mixed"};
  std::vector<std::string> keys;
  std::vector<std::string> index_paths;
  const std::string model_dir = "/readonly/wemm-nvfp4-source";
  for (const std::string &dtype : dtypes) {
    const std::string key = ghostane::wemm_ane_cache_key(spec, config_sha, weights_sha, 64, dtype);
    keys.push_back(key);
    check(key.size() == 64, "cache key for source_dtype='" + dtype + "' is a 64-char SHA-256");
    const std::string path = ghostane::wemm_ane_index_path("/cache", model_dir, ghostane::AneQuantMode::kOriginal, dtype);
    index_paths.push_back(path);
    check(has(path, "/cache/wemm-ane-fp16/index-") && has(path, ".json"),
          "index path for source_dtype='" + dtype + "' stays under wemm-ane-fp16");
    if (!dtype.empty()) {
      const std::string identity = ghostane::wemm_ane_index_identity(model_dir, ghostane::AneQuantMode::kOriginal, dtype);
      check(has(identity, "requested_quant=original\nsource_dtype=" + dtype),
            "index identity for " + dtype + " includes source_dtype");
    }
  }
  std::vector<std::string> sorted_keys = keys;
  std::sort(sorted_keys.begin(), sorted_keys.end());
  check(std::adjacent_find(sorted_keys.begin(), sorted_keys.end()) == sorted_keys.end(),
        "default/BF16/affine/MXFP/NVFP4/mixed cache keys are pairwise distinct at identical config/weights/bucket");
  std::vector<std::string> sorted_paths = index_paths;
  std::sort(sorted_paths.begin(), sorted_paths.end());
  check(std::adjacent_find(sorted_paths.begin(), sorted_paths.end()) == sorted_paths.end(),
        "index file paths for all nine source_dtype values are pairwise distinct");
  for (const std::string &dtype : {"mlx-nvfp4-g16", "mlx-nvfp4-mixed"}) {
    const std::string original_key = ghostane::wemm_ane_cache_key(spec, config_sha, weights_sha, 64, dtype);
    const ghostane::WemmAnECacheSpec fp16_spec = ghostane::wemm_ane_cache_spec(ghostane::AneQuantMode::kFp16);
    const std::string fp16_key = ghostane::wemm_ane_cache_key(fp16_spec, config_sha, weights_sha, 64, dtype);
    const std::string fp16_path = ghostane::wemm_ane_index_path("/cache", model_dir, ghostane::AneQuantMode::kFp16, dtype);
    const std::string original_path = ghostane::wemm_ane_index_path("/cache", model_dir, ghostane::AneQuantMode::kOriginal, dtype);
    check(fp16_key != original_key && fp16_path != original_path && !has(original_key, "requested_quant=fp16"),
          dtype + " explicit fp16 request keeps an independent key/index from original");
  }
  check(ghostane::wemm_ane_cache_root("/cache", ghostane::AneQuantMode::kOriginal) == "/cache/wemm-ane-fp16" &&
            ghostane::wemm_ane_cached_weight_bytes(ghostane::AneQuantMode::kFp16, 1024, 3584) ==
                1024u * 3584u * 2u,
        "NVFP4 packages prepare the same per-kernel FP16 blob bytes in the 96-kernel private ANE cache");
}

int main() {
  const fs::path temp = fs::temp_directory_path() /
                        ("ghostane-t53b2-unit-" + std::to_string(static_cast<long long>(::getpid())));
  std::error_code ec;
  fs::remove_all(temp, ec);
  fs::create_directories(temp, ec);
  test_nvfp4_decode_and_validation(temp);
  test_signature_isolation();
  test_cache_isolation();
  fs::remove_all(temp, ec);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
