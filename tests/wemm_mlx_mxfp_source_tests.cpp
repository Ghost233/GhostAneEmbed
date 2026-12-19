// T53b1 unit tests for WeMM MLX MXFP4/MXFP8 import: T18a shared decoder
// reuse through WemmWeightSource, mixed mxfp/mxfp8/affine/false plans,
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
#include <string>
#include <vector>

#include "ane_quant.h"
#include "json_dom.h"
#include "model_metadata.h"
#include "wemm_ane_cache.h"
#include "wemm_mlx_source.h"
#include "wemm_weights.h"

#ifndef GHOSTANE_T18A_FIXTURE
#define GHOSTANE_T18A_FIXTURE "tests/fixtures/gemma_mlx_mxfp_reference.json"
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

void test_mxfp_decode_and_validation(const fs::path &temp) {
  std::printf("\n[T53b1 MLX MXFP4/MXFP8 decoder reuse, row lookup, mixed affine/false decode and structural rejections]\n");
  const std::string module = "model.language_model.layers.0.mlp.gate_proj";
  auto parse_plan = [&](const std::string &quant_json, ghostane::WemmMlxQuantizationPlan *plan,
                        std::string *error) -> bool {
    ghostane::Json root = parse_json(wemm_arch_config("\"quantization\":{}"));
    root.set("quantization", parse_json(quant_json));
    return ghostane::wemm_mlx_parse_quantization(root, plan, error);
  };
  ghostane::Json fixture;
  try {
    fixture = parse_json(read_file(GHOSTANE_T18A_FIXTURE));
  } catch (const std::exception &e) {
    check(false, std::string("cannot parse T18a MXFP unit fixture: ") + e.what());
    return;
  }
  const ghostane::Json *cases = fixture.find("cases");
  check(cases != nullptr && cases->is_array() && cases->as_array().size() == 10,
        "T18a MXFP fixture contains 10 MLX CPU dequantize/raw OCP cases");
  if (cases == nullptr || !cases->is_array()) return;
  int decoded = 0, row_ok = 0, validated = 0, described = 0, index = 0;
  for (const ghostane::Json &item : cases->as_array()) {
    const std::string mode = item.find("mode")->as_string();
    const int bits = static_cast<int>(item.find("bits")->as_number());
    const int group_size = static_cast<int>(item.find("group_size")->as_number());
    const std::int64_t rows = static_cast<std::int64_t>(item.find("rows")->as_number());
    const std::int64_t cols = static_cast<std::int64_t>(item.find("cols")->as_number());
    const std::vector<std::uint8_t> packed = hex_decode(item.find("weight_words_hex")->as_string());
    const std::vector<std::uint8_t> scales = hex_decode(item.find("scales_hex")->as_string());
    const ghostane::Json *expected = item.find("expected");
    ghostane::WemmMlxQuantizationPlan plan;
    std::string error;
    if (!parse_plan("{\"bits\":" + std::to_string(bits) + ",\"group_size\":" + std::to_string(group_size) +
                        ",\"mode\":\"" + mode + "\"}",
                    &plan, &error)) {
      check(false, "MXFP plan parse failed for " + mode + ": " + error);
      continue;
    }
    const std::string path = (temp / ("mxfp-decode-" + std::to_string(index++) + ".safetensors")).string();
    write_file(path, build_safetensors(
        {{module + ".weight", {"U32", {rows, cols * bits / 32}}},
         {module + ".scales", {"U8", {rows, cols / 32}}}},
        {std::string(packed.begin(), packed.end()), std::string(scales.begin(), scales.end())}));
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
    else std::printf("  mismatch %s idx %d: ok=%d err=%s max_rel=%.3g\n", mode.c_str(), index - 1, ok,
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
  check(decoded == 10, "all 10 MXFP fixture cases decode through WemmWeightSource.to_float32 via shared T18a kernel (1e-6)");
  check(row_ok == 10, "all 10 MXFP fixture cases decode first/last rows through WemmWeightSource.row_to_float32");
  check(validated == 10, "all 10 valid MXFP fixture tensors pass validate_tensor");
  check(described == 10, "all 10 MXFP quantized tensors describe as logical F32 [rows, cols]");

  // Mixed plan: default mxfp4, mxfp8 override, affine override and false BF16.
  const std::string embed = "model.language_model.embed_tokens";
  const std::string up = "model.language_model.layers.0.mlp.up_proj";
  const std::string down = "model.language_model.layers.0.mlp.down_proj";
  ghostane::WemmMlxQuantizationPlan mixed_plan;
  std::string mixed_error;
  const bool mixed_ok = parse_plan(
      "{\"bits\":4,\"group_size\":32,\"mode\":\"mxfp4\","
      "\"" + embed + "\":false,"
      "\"" + up + "\":{\"bits\":8,\"group_size\":32,\"mode\":\"mxfp8\"},"
      "\"" + down + "\":{\"bits\":4,\"group_size\":32,\"mode\":\"affine\"}}",
      &mixed_plan, &mixed_error);
  check(mixed_ok && mixed_plan.source_dtype == "mlx-mxfp-mixed", "mixed decode plan parsed: " + mixed_error);
  const std::int64_t mrows = 2, mcols = 32;
  const std::string gate_w = repeat_bytes(32, 0x21);  // 16 bytes/row: 0.5,1.0 alternating
  const std::string up_w = repeat_bytes(32, 0x38) + repeat_bytes(32, 0x40);  // row0 1.0, row1 2.0
  const std::string down_w = repeat_bytes(32, 0x11);  // 16 bytes/row: 4-bit q=1
  std::string embed_w;
  for (int i = 0; i < 64; ++i) { embed_w.push_back(static_cast<char>(0x80)); embed_w.push_back(static_cast<char>(0x3F)); }
  const std::string mixed_path = (temp / "mxfp-mixed-decode.safetensors").string();
  write_file(mixed_path, build_safetensors(
      {{module + ".weight", {"U32", {mrows, mcols * 4 / 32}}},
       {module + ".scales", {"U8", {mrows, mcols / 32}}},
       {up + ".weight", {"U32", {mrows, mcols * 8 / 32}}},
       {up + ".scales", {"U8", {mrows, mcols / 32}}},
       {down + ".weight", {"U32", {mrows, mcols * 4 / 32}}},
       {down + ".scales", {"F32", {mrows, mcols / 32}}},
       {down + ".biases", {"F32", {mrows, mcols / 32}}},
       {embed + ".weight", {"BF16", {mrows, mcols}}}},
      {gate_w, std::string("\x7f\x7f", 2), up_w, std::string("\x80\x80", 2), down_w,
       f32_bytes(0.5f) + f32_bytes(0.5f), f32_bytes(0.25f) + f32_bytes(0.25f), embed_w}));
  ghostane::SafetensorsFile mixed_file = ghostane::SafetensorsFile::open_readonly(mixed_path);
  ghostane::WemmWeightSource mixed_source(mixed_file, mixed_plan);
  check(mixed_source.uses_mxfp() && mixed_source.is_mlx_affine() &&
            mixed_source.weight_conversion(false) == "mlx-mxfp-mixed-dequant-to-cpu-fp32-then-ane-fp16" &&
            mixed_source.weight_conversion(true) == "mlx-mxfp-mixed-dequant-to-cpu-fp32-then-ane-w8a16",
        "mixed MXFP source reports actual family and weight_conversion route");
  auto all_close = [](const std::vector<float> &values, float want) {
    for (const float v : values) if (!std::isfinite(v) || std::fabs(v - want) > 1e-6f) return false;
    return !values.empty();
  };
  {
    std::vector<float> values;
    std::string err, verr;
    bool ok = mixed_source.to_float32(module + ".weight", &values, &err) &&
              mixed_source.validate_tensor(module + ".weight", {mrows, mcols}, &verr) &&
              values.size() == 64;
    for (std::size_t i = 0; ok && i < values.size(); ++i) {
      const float want = (i % 2 == 0) ? 0.5f : 1.0f;
      ok = std::fabs(values[i] - want) <= 1e-6f;
    }
    std::vector<float> row;
    ok = ok && mixed_source.row_to_float32(module + ".weight", 1, &row, &err) && row.size() == 32 &&
         std::fabs(row[0] - 0.5f) <= 1e-6f && std::fabs(row[1] - 1.0f) <= 1e-6f;
    check(ok, "mixed default mxfp4 gate_proj decodes full matrix and row via shared decoder: " + err + verr);
  }
  {
    std::vector<float> values;
    std::string err, verr;
    const bool ok = mixed_source.to_float32(up + ".weight", &values, &err) &&
                    mixed_source.validate_tensor(up + ".weight", {mrows, mcols}, &verr) &&
                    values.size() == 64 && all_close(std::vector<float>(values.begin(), values.begin() + 32), 2.0f) &&
                    all_close(std::vector<float>(values.begin() + 32, values.end()), 4.0f);
    std::vector<float> row0, row1;
    const bool rows = mixed_source.row_to_float32(up + ".weight", 0, &row0, &err) &&
                      mixed_source.row_to_float32(up + ".weight", 1, &row1, &err) && all_close(row0, 2.0f) &&
                      all_close(row1, 4.0f);
    check(ok && rows, "mixed mxfp8 override up_proj decodes through shared kernel, row lookup agrees: " + err + verr);
  }
  {
    std::vector<float> values;
    std::string err, verr;
    const bool ok = mixed_source.to_float32(down + ".weight", &values, &err) &&
                    mixed_source.validate_tensor(down + ".weight", {mrows, mcols}, &verr) &&
                    all_close(values, 0.75f) && values.size() == 64;
    std::vector<float> row;
    const bool rows = mixed_source.row_to_float32(down + ".weight", 1, &row, &err) && all_close(row, 0.75f);
    check(ok && rows, "mixed affine override down_proj decodes with T17 affine q*scale+bias: " + err + verr);
  }
  {
    std::vector<float> values;
    std::string err, verr, dtype;
    std::vector<std::int64_t> shape;
    const bool ok = mixed_source.to_float32(embed + ".weight", &values, &err) &&
                    mixed_source.validate_tensor(embed + ".weight", {mrows, mcols}, &verr) &&
                    all_close(values, 1.0f) && mixed_source.describe(embed + ".weight", &dtype, &shape, &err) &&
                    dtype == "BF16" && shape == std::vector<std::int64_t>({mrows, mcols});
    check(ok, "mixed false override embed_tokens stays high-precision BF16 and passes validation: " + err + verr);
  }
  {
    ghostane::WemmMlxQuantizationPlan affine_plan;
    std::string err;
    const bool parsed = parse_plan("{\"bits\":4,\"group_size\":32}", &affine_plan, &err);
    ghostane::WemmWeightSource affine_source(mixed_file, affine_plan);
    check(parsed && !affine_source.uses_mxfp() &&
              affine_source.weight_conversion(false) == "mlx-affine-dequant-to-cpu-fp32-then-ane-fp16" &&
              affine_source.weight_conversion(true) == "mlx-affine-dequant-to-cpu-fp32-then-ane-w8a16",
          "pure affine plan keeps exact T27 weight_conversion route strings");
  }

  // Structural and payload rejections shared by decode and validation.
  const std::int64_t rows = 2, cols = 64;
  const std::string a_path = (temp / "mxfp-reject.safetensors").string();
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
    check(matched, label + " [decode: " + derr + "] [validate: " + verr + "]");
  };
  const std::string q4 = "{\"bits\":4,\"group_size\":32,\"mode\":\"mxfp4\"}";
  const std::string q8 = "{\"bits\":8,\"group_size\":32,\"mode\":\"mxfp8\"}";
  const std::string w4_payload = repeat_bytes(rows * cols / 2, 0);
  const std::string s4_payload = repeat_bytes(rows * (cols / 32), 127);
  run_reject("mxfp4 missing scales rejected naming tensor", q4,
             {{module + ".weight", {"U32", {rows, cols * 4 / 32}}}}, {w4_payload},
             {module + ".scales", "missing tensor"});
  run_reject("mxfp4 unexpected biases rejected explicitly", q4,
             {{module + ".weight", {"U32", {rows, cols * 4 / 32}}},
              {module + ".scales", {"U8", {rows, cols / 32}}},
              {module + ".biases", {"F32", {rows, cols / 32}}}},
             {w4_payload, s4_payload, repeat_bytes(rows * (cols / 32) * 4, 0)},
             {module + ".biases", "unexpected", "MXFP modes carry no biases"});
  run_reject("mxfp4 unexpected global_scale rejected explicitly", q4,
             {{module + ".weight", {"U32", {rows, cols * 4 / 32}}},
              {module + ".scales", {"U8", {rows, cols / 32}}},
              {module + ".global_scale", {"F32", {}}}},
             {w4_payload, s4_payload, f32_bytes(1.0f)},
             {module + ".global_scale", "unexpected tensor", "MXFP modes carry no biases or global_scale"});
  run_reject("mxfp4 F32 scales dtype rejected naming expected U8", q4,
             {{module + ".weight", {"U32", {rows, cols * 4 / 32}}},
              {module + ".scales", {"F32", {rows, cols / 32}}}},
             {w4_payload, repeat_bytes(rows * (cols / 32) * 4, 0)},
             {module + ".scales", "has dtype 'F32'", "expected U8 UE8M0 shared scale"});
  run_reject("mxfp4 scales built for group_size=64 rejected with actual/expected shape", q4,
             {{module + ".weight", {"U32", {rows, cols * 4 / 32}}},
              {module + ".scales", {"U8", {rows, cols / 64}}}},
             {w4_payload, repeat_bytes(rows, 127)},
             {module + ".scales", "has shape [2, 1]", "expected [2, 2]"});
  run_reject("mxfp4 U16 packed weight dtype rejected", q4,
             {{module + ".weight", {"U16", {rows, cols * 4 / 32}}},
              {module + ".scales", {"U8", {rows, cols / 32}}}},
             {repeat_bytes(rows * (cols * 4 / 32) * 2, 0), s4_payload},
             {module + ".weight", "has dtype 'U16'", "expected U32 packed uint32"});
  run_reject("mxfp4 truncated weight bytes rejected with expected byte count", q4,
             {{module + ".weight", {"U32", {rows, cols * 4 / 32}}},
              {module + ".scales", {"U8", {rows, cols / 32}}}},
             {repeat_bytes(rows * cols / 4, 0), s4_payload},
             {module + ".weight", "byte size 32", "expected 64"});
  run_reject("mxfp4 packed width yielding non-grouped cols rejected", q4,
             {{module + ".weight", {"U32", {rows, 7}}},
              {module + ".scales", {"U8", {rows, 1}}}},
             {repeat_bytes(rows * 7 * 4, 0), repeat_bytes(rows, 127)},
             {"input dimension 56", "not divisible by group_size=32"});
  run_reject("mxfp4 E8M0 0xFF scale rejected locating row/group", q4,
             {{module + ".weight", {"U32", {rows, cols * 4 / 32}}},
              {module + ".scales", {"U8", {rows, cols / 32}}}},
             {w4_payload, std::string("\x7f\xff\x7f\x7f", 4)},
             {"invalid E8M0 NaN scale code 0xFF", "row 0 group 1", module + ".scales"});
  for (const unsigned char nan_code : {static_cast<unsigned char>(0x7F), static_cast<unsigned char>(0xFF)}) {
    std::string payload = repeat_bytes(rows * cols, 0);
    payload[static_cast<std::size_t>(rows - 1) * cols + 3] = static_cast<char>(nan_code);
    char hex[8];
    std::snprintf(hex, sizeof(hex), "0x%02X", static_cast<unsigned>(nan_code));
    run_reject(std::string("mxfp8 E4M3 NaN code ") + hex + " rejected locating row/col", q8,
               {{module + ".weight", {"U32", {rows, cols * 8 / 32}}},
                {module + ".scales", {"U8", {rows, cols / 32}}}},
               {payload, repeat_bytes(rows * (cols / 32), 127)},
               {"invalid E4M3 NaN code " + std::string(hex), "row 1 col 3", module + ".weight"});
  }
  {
    ghostane::WemmMlxQuantizationPlan plan4, plan8;
    std::string err;
    check(parse_plan(q4, &plan4, &err) && parse_plan(q8, &plan8, &err), "overflow plans parsed");
    std::string w4_overflow = repeat_bytes(16, 0);
    w4_overflow[0] = static_cast<char>(0x0F);  // first E2M1 code -6
    write_file(a_path, build_safetensors(
        {{module + ".weight", {"U32", {1, 4}}}, {module + ".scales", {"U8", {1, 1}}}},
        {w4_overflow, std::string(1, static_cast<char>(254))}));
    ghostane::SafetensorsFile f4 = ghostane::SafetensorsFile::open_readonly(a_path);
    ghostane::WemmWeightSource s4(f4, plan4);
    std::vector<float> v4;
    std::string derr4, verr4;
    const bool d4 = s4.to_float32(module + ".weight", &v4, &derr4);
    const bool v4ok = s4.validate_tensor(module + ".weight", {1, 32}, &verr4);
    check(!d4 && !v4ok && has(derr4, "decodes to non-finite float32") && has(derr4, "row 0 col 0") &&
              has(derr4, "element code 0x0F") && has(derr4, "E8M0 scale 0xFE") && has(verr4, "decodes to non-finite float32"),
          "mxfp4 overflow (-6 * 2^127) rejected by decode and validation: " + derr4 + " | " + verr4);
    std::string w8_overflow = repeat_bytes(32, 0);
    w8_overflow[0] = static_cast<char>(0x7E);  // E4M3FN 448
    write_file(a_path, build_safetensors(
        {{module + ".weight", {"U32", {1, 8}}}, {module + ".scales", {"U8", {1, 1}}}},
        {w8_overflow, std::string(1, static_cast<char>(247))}));
    ghostane::SafetensorsFile f8 = ghostane::SafetensorsFile::open_readonly(a_path);
    ghostane::WemmWeightSource s8(f8, plan8);
    std::vector<float> v8;
    std::string derr8, verr8;
    const bool d8 = s8.to_float32(module + ".weight", &v8, &derr8);
    const bool v8ok = s8.validate_tensor(module + ".weight", {1, 32}, &verr8);
    check(!d8 && !v8ok && has(derr8, "decodes to non-finite float32") && has(derr8, "row 0 col 0") &&
              has(derr8, "element code 0x7E") && has(derr8, "E8M0 scale 0xF7") && has(verr8, "decodes to non-finite float32"),
          "mxfp8 overflow (448 * 2^120) rejected by decode and validation: " + derr8 + " | " + verr8);
  }
  {
    ghostane::WemmMlxQuantizationPlan plan4;
    std::string err;
    check(parse_plan(q4, &plan4, &err), "shape-check plan parsed");
    write_file(a_path, build_safetensors(
        {{module + ".weight", {"U32", {rows, cols * 4 / 32}}}, {module + ".scales", {"U8", {rows, cols / 32}}}},
        {w4_payload, s4_payload}));
    ghostane::SafetensorsFile f = ghostane::SafetensorsFile::open_readonly(a_path);
    ghostane::WemmWeightSource s(f, plan4);
    std::string verr;
    check(!s.validate_tensor(module + ".weight", {rows, 32}, &verr) && has(verr, "has shape [2, 8]") &&
              has(verr, "expected logical [2, 32]"),
          "mxfp4 canonical shape mismatch rejected with actual/expected: " + verr);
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
    check(!d && !v && has(derr, "mxfp4 module") && has(derr, "requires bits=4") && has(derr, "got bits=8") &&
              has(verr, "requires bits=4"),
          "mxfp4 plan with bits=8 rejected by decoder/validator guard: " + derr);
  }
}

void test_signature_isolation() {
  std::printf("\n[T53b1 IndexSignature isolation for MXFP source_dtype across 5 bf16_prefix MRL dimensions]\n");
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
                                           "mlx-mxfp8-g32", "mlx-mxfp-mixed"};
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
    check(all_dims_distinct, dtype + " IndexSignature differs from BF16 and other MXFP source_dtype at 64/128/256/512/1024");
  }
  std::vector<std::string> signatures;
  for (const std::string &dtype : dtypes) {
    ghostane::ModelMetadata metadata = base;
    metadata.source_dtype = dtype;
    signatures.push_back(ghostane::compute_index_signature(metadata, 1024));
  }
  std::sort(signatures.begin(), signatures.end());
  check(std::adjacent_find(signatures.begin(), signatures.end()) == signatures.end(),
        "all five affine/MXFP source_dtype values produce pairwise distinct 1024-d signatures");
}

void test_cache_isolation() {
  std::printf("\n[T53b1 private ANE FP16 cache key/index isolation by MXFP source_dtype]\n");
  const ghostane::WemmAnECacheSpec spec = ghostane::wemm_ane_cache_spec(ghostane::AneQuantMode::kOriginal);
  check(spec.cache_root_name == "wemm-ane-fp16" && spec.format_version == "wemm-ane-fp16-repack-v3" &&
            spec.manifest_profile == "ane-fp16" && spec.requested_quant == "original" &&
            spec.blob_extension == ".fp16",
        "original/fp16 keep shared wemm-ane-fp16-repack-v3 FP16 cache namespace");
  const std::string config_sha(64, '1');
  const std::string weights_sha(64, '2');
  const std::vector<std::string> dtypes = {"", "bf16-safetensors", "mlx-affine-4bit-g64", "mlx-mxfp4-g32",
                                           "mlx-mxfp8-g32", "mlx-mxfp-mixed"};
  std::vector<std::string> keys;
  std::vector<std::string> index_paths;
  const std::string model_dir = "/readonly/wemm-mxfp-source";
  for (const std::string &dtype : dtypes) {
    const std::string key = ghostane::wemm_ane_cache_key(spec, config_sha, weights_sha, 64, dtype);
    keys.push_back(key);
    check(key.size() == 64, "cache key for source_dtype='" + dtype + "' is a 64-char SHA-256");
    const std::string path = ghostane::wemm_ane_index_path("/cache", model_dir, ghostane::AneQuantMode::kOriginal, dtype);
    index_paths.push_back(path);
    check(has(path, "/cache/wemm-ane-fp16/index-") && has(path, ".json"),
          "index path for source_dtype='" + dtype + "' stays under wemm-ane-fp16");
    if (!dtype.empty()) {
      const std::string identity =
          ghostane::wemm_ane_index_identity(model_dir, ghostane::AneQuantMode::kOriginal, dtype);
      check(has(identity, "requested_quant=original\nsource_dtype=" + dtype),
            "index identity for " + dtype + " includes source_dtype");
    }
  }
  std::vector<std::string> sorted_keys = keys;
  std::sort(sorted_keys.begin(), sorted_keys.end());
  check(std::adjacent_find(sorted_keys.begin(), sorted_keys.end()) == sorted_keys.end(),
        "default/BF16/affine/mxfp4/mxfp8/mxfp-mixed cache keys are pairwise distinct at identical config/weights/bucket");
  std::vector<std::string> sorted_paths = index_paths;
  std::sort(sorted_paths.begin(), sorted_paths.end());
  check(std::adjacent_find(sorted_paths.begin(), sorted_paths.end()) == sorted_paths.end(),
        "index file paths for all six source_dtype values are pairwise distinct");
  for (const std::string &dtype : {"mlx-mxfp4-g32", "mlx-mxfp8-g32", "mlx-mxfp-mixed"}) {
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
        "MXFP packages prepare the same per-kernel FP16 blob bytes in the 96-kernel private ANE cache");
}

int main() {
  const fs::path temp = fs::temp_directory_path() /
                        ("ghostane-t53b1-unit-" + std::to_string(static_cast<long long>(::getpid())));
  std::error_code ec;
  fs::remove_all(temp, ec);
  fs::create_directories(temp, ec);
  test_mxfp_decode_and_validation(temp);
  test_signature_isolation();
  test_cache_isolation();
  fs::remove_all(temp, ec);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}

