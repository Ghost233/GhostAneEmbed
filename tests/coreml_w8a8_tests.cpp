// Unit tests for T30a native Core ML W8A8 activation quantization and MIL
// quantize/dequantize serialization. Pure C++ with no model weights or Core ML
// runtime required.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "ane_quant.h"
#include "gemma_w8a8_calibration.h"
#include "mlprogram_writer.h"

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

bool contains(const std::string &text, const std::string &needle) {
  return text.find(needle) != std::string::npos;
}

bool fp16_positive_finite_finite_range(std::uint16_t bits) {
  const std::uint16_t exp = static_cast<std::uint16_t>(bits & 0x7c00u);
  return exp != 0x7c00u && (bits & 0x8000u) == 0 && bits != 0;
}

void test_mil_activation_quantize_dequantize() {
  std::printf("\n[MIL quantize/dequantize INT8 activation serialization]\n");
  ghostane::mlprogram::MilProgram program;
  const std::vector<std::uint16_t> scales = {0x2e66, 0x2f00, 0x3000, 0x3100};  // positive finite fp16 scales
  const ghostane::mlprogram::Value x{"x", ghostane::mlprogram::kDataTypeFloat16, {1, 4}};
  const auto q = program.quantize_fp16_to_int8(x, scales, -1, "actq");
  check(q.data_type == ghostane::mlprogram::kDataTypeInt8 && q.shape == ghostane::mlprogram::Shape({1, 4}),
        "quantize emits a signed INT8 tensor with the activation shape");
  const auto dq = program.dequantize_int8_to_fp16(q, scales, -1, "actdq");
  check(dq.data_type == ghostane::mlprogram::kDataTypeFloat16 && dq.shape == ghostane::mlprogram::Shape({1, 4}),
        "dequantize emits a float16 tensor with the same activation shape");
  check(program.operation_count() == 5,
        "per-channel quantize+dequantize uses three deduplicated constants (scale fp16 vector, axis i32, output_dtype string) plus two ops");
  ghostane::mlprogram::ModelSpec spec;
  spec.function_name = "main";
  spec.opset = "CoreML8";
  spec.inputs = {{"x", 65552, {1, 4}}};
  spec.outputs = {{"y", 65552, {1, 4}}};
  // Add a sink that consumes dq so the serializer includes all ops.
  const auto y = program.op("relu", {{"x", {dq}}}, ghostane::mlprogram::kDataTypeFloat16, {1, 4}, "y");
  (void)y;
  const std::string model = program.serialize_model(spec);
  check(contains(model, "quantize") && contains(model, "dequantize") && contains(model, "output_dtype") &&
            contains(model, "int8") && contains(model, "axis") && contains(model, "scale"),
        "serialized ML Program has real MIL quantize/dequantize ops with scale, axis and output_dtype=int8");
  check(contains(model, "INT8") || contains(model, "\x15"),
        "serialized MIL type system records INT8 quantized activation type");
  check(!contains(model, "constexpr_affine_dequantize"),
        "activation quantize/dequantize is distinct from the weight constexpr_affine_dequantize op");

  std::string error;
  bool rejected = false;
  try {
    (void)program.quantize_fp16_to_int8({"", ghostane::mlprogram::kDataTypeInt32, {1, 4}}, scales, -1);
  } catch (const std::exception &e) {
    rejected = true;
    error = e.what();
  }
  check(rejected && contains(error, "float16"), "quantize rejects non-float16 activation input with a dtype diagnostic");
  rejected = false;
  error.clear();
  try {
    (void)program.quantize_fp16_to_int8(x, {0x2e66, 0x2f00}, -1);
  } catch (const std::exception &e) {
    rejected = true;
    error = e.what();
  }
  check(rejected && contains(error, "scale") && contains(error, "channel"),
        "quantize validates one fp16 scale per input channel on the chosen axis");
  rejected = false;
  error.clear();
  try {
    (void)program.dequantize_int8_to_fp16(x, scales, -1);
  } catch (const std::exception &e) {
    rejected = true;
    error = e.what();
  }
  check(rejected && contains(error, "int8"), "dequantize rejects non-int8 input with a dtype diagnostic");
}

std::size_t skip_varint(const std::string &bytes, std::size_t pos) {
  while (pos < bytes.size() && (static_cast<unsigned char>(bytes[pos]) & 0x80u) != 0) ++pos;
  return pos + 1;
}

std::pair<std::uint64_t, std::size_t> read_varint(const std::string &bytes, std::size_t pos) {
  std::uint64_t value = 0;
  int shift = 0;
  while (pos < bytes.size()) {
    const unsigned char b = static_cast<unsigned char>(bytes[pos++]);
    value |= static_cast<std::uint64_t>(b & 0x7fu) << shift;
    if ((b & 0x80u) == 0) break;
    shift += 7;
  }
  return {value, pos};
}

void test_mil_scalar_activation_quantize_dequantize() {
  std::printf("\n[MIL scalar quantize/dequantize ANE-compatible activation ops]\n");
  ghostane::mlprogram::MilProgram program;
  const ghostane::mlprogram::Value x{"x", ghostane::mlprogram::kDataTypeFloat16, {1, 64, 512}};
  const auto q = program.quantize_fp16_to_int8_scalar(x, 0x2e66, "aq");
  const auto dq = program.dequantize_int8_to_fp16_scalar(q, 0x2e66, "adq");
  check(q.data_type == ghostane::mlprogram::kDataTypeInt8 && dq.data_type == ghostane::mlprogram::kDataTypeFloat16 &&
            q.shape == ghostane::mlprogram::Shape({1, 64, 512}) && dq.shape == q.shape,
        "scalar quantize/dequantize preserve shape and expose int8 then fp16 activation types");
  check(program.operation_count() == 4,
        "scalar quantize/dequantize uses cached scalar fp16 scale + output_dtype consts and no axis const");
  ghostane::mlprogram::ModelSpec spec;
  spec.function_name = "embed_64";
  spec.opset = "CoreML7";
  spec.specification_version = 8;
  spec.classic_single_function = true;
  spec.inputs = {{"x", 65552, {1, 64, 512}}};
  spec.outputs = {{"y", 65552, {1, 64, 512}}};
  (void)program.op("relu", {{"x", {dq}}}, ghostane::mlprogram::kDataTypeFloat16, {1, 64, 512}, "y");
  const std::string model = program.serialize_model(spec);
  check(contains(model, "quantize") && contains(model, "dequantize") && contains(model, "output_dtype") &&
            contains(model, "int8"),
        "scalar activation quantize/dequantize serializes native MIL ops without axis");
  std::string error;
  bool rejected = false;
  try {
    (void)program.quantize_fp16_to_int8_scalar(x, 0x7c00);
  } catch (const std::exception &e) {
    rejected = true;
    error = e.what();
  }
  check(rejected && contains(error, "scalar scale"), "scalar quantize rejects non-finite fp16 scale");
}

void test_mlprogram_classic_single_function_description() {
  std::printf("\n[Core ML single-function ML Program description]\n");
  ghostane::mlprogram::MilProgram program;
  const ghostane::mlprogram::Value x{"x", ghostane::mlprogram::kDataTypeFloat16, {1, 4}};
  const auto y = program.op("relu", {{"x", {x}}}, ghostane::mlprogram::kDataTypeFloat16, {1, 4}, "y");
  (void)y;
  ghostane::mlprogram::ModelSpec spec;
  spec.function_name = "embed_64";
  spec.opset = "CoreML8";
  spec.inputs = {{"x", 65552, {1, 4}}};
  spec.outputs = {{"y", 65552, {1, 4}}};
  spec.classic_single_function = true;
  const std::string model = program.serialize_model(spec);
  // Walk top-level Model fields: specificationVersion=1 varint, description=2 length-delimited,
  // mlProgram=502 length-delimited. Description for single-function ML Program must use
  // repeated input=1 and output=10 FeatureDescriptions, not functions=20/defaultFunctionName=21.
  bool saw_version = false, saw_description = false, saw_program = false;
  bool classic_ok = true;
  std::vector<int> description_fields;
  std::size_t pos = 0;
  while (pos < model.size()) {
    const auto [tag, after_tag] = read_varint(model, pos);
    pos = after_tag;
    const int field = static_cast<int>(tag >> 3);
    const int wire = static_cast<int>(tag & 7);
    if (wire == 0) {
      const auto [value, next] = read_varint(model, pos);
      pos = next;
      if (field == 1 && value == 9) saw_version = true;
    } else if (wire == 2) {
      const auto [length, after_len] = read_varint(model, pos);
      const std::size_t end = after_len + static_cast<std::size_t>(length);
      if (end > model.size()) { classic_ok = false; break; }
      if (field == 2) {
        saw_description = true;
        std::size_t inner = after_len;
        while (inner < end) {
          const auto [itag, iafter] = read_varint(model, inner);
          inner = iafter;
          const int ifield = static_cast<int>(itag >> 3);
          const int iwire = static_cast<int>(itag & 7);
          description_fields.push_back(ifield);
          if (iwire == 0) inner = skip_varint(model, inner);
          else if (iwire == 2) {
            const auto [ilen, idata] = read_varint(model, inner);
            inner = idata + static_cast<std::size_t>(ilen);
          } else { classic_ok = false; break; }
        }
      } else if (field == 502) {
        saw_program = true;
      }
      pos = end;
    } else if (wire == 5) {
      pos += 4;
    } else if (wire == 1) {
      pos += 8;
    } else {
      classic_ok = false;
      break;
    }
  }
  check(saw_version && saw_description && saw_program && classic_ok,
        "serialized Model has specificationVersion=9, description field2 and mlProgram field502");
  bool only_classic = !description_fields.empty();
  int inputs = 0, outputs = 0;
  for (const int field : description_fields) {
    if (field == 1) ++inputs;
    else if (field == 10) ++outputs;
    else only_classic = false;
  }
  check(only_classic && inputs == 1 && outputs == 1,
        "ModelDescription uses classic single-function input=1/output=10 fields only (no functions=20/defaultFunctionName=21)");
  check(contains(model, "main") && contains(model, "CoreML8"),
        "classic single-function ML Program names its sole MLProgram.functions entry main with opset CoreML8");
}

void test_w8a8_calibration_metadata() {
  std::printf("\n[W8A8 static per-input-channel calibration table]\n");
  using namespace ghostane;
  check(std::string(kGemmaW8A8CalibrationId) == "t30a-w8a8-calibration-v1" && kGemmaW8A8CalibrationSampleCount == 57 &&
            kGemmaW8A8CalibrationMargin == 1.0 && kGemmaW8A8PooledMargin == 1.25,
        "calibration header records corpus id, 57 samples, default margin 1.0 and pooled margin 1.25");
  check(std::string(kGemmaW8A8CalibrationCorpusSha256).size() == 64 && std::string(kGemmaW8A8CalibrationScaleSha256).size() == 64,
        "calibration header records corpus and concatenated fp16 scale SHA-256 digests");
  check(kGemmaW8A8CalibrationChannelCount == 128000,
        "calibration covers 128000 channels: 24 layers x (512 h + 1024/2048 att + 512 h2 + 2048 gated + 512 x2 + 512 gte) + 512 x0 + 512 pooled");
  bool widths_ok = kGemmaW8A8X0Scales.width == 512 && kGemmaW8A8PooledScales.width == 512;
  bool finite_ok = true;
  std::size_t counted = kGemmaW8A8X0Scales.width + kGemmaW8A8PooledScales.width;
  for (int i = 0; i < 24; ++i) {
    const auto &s = kGemmaW8A8LayerScales[i];
    const std::size_t att_width = (i == 5 || i == 11 || i == 17 || i == 23) ? 2048 : 1024;
    widths_ok = widths_ok && s.h.width == 512 && s.att.width == att_width && s.h2.width == 512 &&
                s.gated.width == 2048 && s.x2.width == 512 && s.gte.width == 512;
    for (const GemmaW8A8ScaleVector *v : {&s.h, &s.att, &s.h2, &s.gated, &s.x2, &s.gte}) {
      counted += v->width;
      for (std::size_t j = 0; j < v->width; ++j) finite_ok = finite_ok && fp16_positive_finite_finite_range(v->bits[j]);
    }
  }
  for (std::size_t j = 0; j < 512; ++j) {
    finite_ok = finite_ok && fp16_positive_finite_finite_range(kGemmaW8A8X0Scales.bits[j]) &&
                fp16_positive_finite_finite_range(kGemmaW8A8PooledScales.bits[j]);
  }
  check(widths_ok && counted == kGemmaW8A8CalibrationChannelCount,
        "every layer and global activation scale vector has the exact input-channel width");
  check(finite_ok, "all 128000 fp16 activation scales are positive finite normal/subnormal values (no overflow/NaN/negative)");
  check(kGemmaW8A8X0Scales.bits[0] == 0x2681u && kGemmaW8A8LayerScales[0].att.width == 1024 &&
            kGemmaW8A8LayerScales[5].att.width == 2048 && kGemmaW8A8PooledScales.bits[0] != 0,
        "calibration table preserves generated scale bits and full-attention layer widths");
}

void test_w8a8_policy_and_signature() {
  std::printf("\n[W8A8 mode, policy and isolation contract]\n");
  using namespace ghostane;
  const auto parsed = parse_ane_quant_mode("w8a8");
  check(parsed.ok() && parsed.mode == AneQuantMode::kW8A8 && parsed.error.empty(),
        "--ane-quant w8a8 parses to implemented kW8A8");
  check(std::string(ane_quant_implemented_values()) == "original, fp16, auto, w8a16, w8a8, w4a16",
        "implemented values list includes w8a8 alongside original/fp16/auto/w8a16");
  check(ane_quant_supported_for_backend(AneQuantBackend::kGemmaCoreMl, AneQuantMode::kW8A8) &&
            !ane_quant_supported_for_backend(AneQuantBackend::kWemmAnE, AneQuantMode::kW8A8),
        "w8a8 supported for Gemma Core ML and explicitly unsupported for WeMM ANE");
  check(std::string(ane_quant_mode_name(AneQuantMode::kW8A8)) == "w8a8" &&
            ane_quant_is_implemented(AneQuantMode::kW8A8),
        "w8a8 is implemented and named canonically");
  const auto policy = ane_quant_policy(AneQuantBackend::kGemmaCoreMl, AneQuantMode::kW8A8);
  check(policy.requested_quant == "w8a8" && policy.effective_profile == "w8a8" &&
            policy.source_dtype == kGemmaSourceDtype,
        "w8a8 policy reports requested_quant=w8a8 and actual effective_profile=w8a8 from official safetensors");
  check(policy.weight_precision == "int8-per-output-channel-affine" &&
            policy.activation_precision == "int8-per-input-channel-affine" &&
            policy.weight_quantization == "constexpr_affine_dequantize-int8-symmetric-per-output-channel" &&
            policy.activation_quantization == "quantize-dequantize-int8-symmetric-per-input-channel" &&
            contains(policy.activation_scale_decomposition, "scalar_mil_quantize_dequantize") &&
            contains(policy.activation_scale_decomposition, "fp16_pre_scale_mul"),
        "w8a8 reports int8 weight and int8 activation precision separately with native scalar MIL op lowering");
  check(contains(policy.weight_conversion, "w8a8") && contains(policy.weight_conversion, "quantize-dequantize"),
        "w8a8 weight_conversion names both int8 weight dequantization and int8 activation quantize/dequantize");
  const auto w8a16 = ane_quant_policy(AneQuantBackend::kGemmaCoreMl, AneQuantMode::kW8A16);
  check(w8a16.activation_precision == "fp16" && w8a16.activation_quantization == "none" &&
            w8a16.effective_profile != policy.effective_profile,
        "w8a16 remains fp16-activation policy and is distinct from w8a8");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_mil_activation_quantize_dequantize();
  test_mil_scalar_activation_quantize_dequantize();
  test_mlprogram_classic_single_function_description();
  test_w8a8_calibration_metadata();
  test_w8a8_policy_and_signature();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
