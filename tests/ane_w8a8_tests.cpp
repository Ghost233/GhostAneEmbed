// T30b pure unit tests: W8A8 per-input-channel activation int8 calibration
// reference, shared unit-scale MIL activation kernel + affine conv MIL,
// per-channel .w8a8 v2 cache blob binding, embedded calibration table
// invariants and WeMM cache root/key/index/format isolation. No model weights
// or private ANE runtime required.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include "ane_quant.h"
#include "ane_w8a8.h"
#include "ane_w8a16.h"
#include "wemm_ane_cache.h"
#include "wemm_w8a8_calibration.h"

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

bool throws_invalid(const std::function<void()> &fn) {
  try {
    fn();
  } catch (const std::invalid_argument &) {
    return true;
  } catch (...) {
    return false;
  }
  return false;
}

void test_constants_and_table() {
  std::printf("\n[W8A8 constants and per-channel calibration table]\n");
  using namespace ghostane::ane_w8a8;
  check(std::string(kEffectiveProfile) == "ane-w8a8+cpu-fp32" &&
            std::string(ghostane::kWemmW8A8EffectiveProfile) == "ane-w8a8+cpu-fp32",
        "effective profile constant is ane-w8a8+cpu-fp32");
  check(std::string(kWeightPrecision) == "int8-per-output-channel-symmetric" &&
            std::string(kWeightPrecision) == ghostane::kWemmW8A8WeightPrecision,
        "weight precision is per-output-channel symmetric int8");
  check(std::string(kActivationPrecision) == ghostane::kWemmW8A8ActivationPrecision &&
            std::string(kActivationPrecision).find("int8") != std::string::npos &&
            std::string(kActivationPrecision).find("per-input-channel") != std::string::npos &&
            std::string(kActivationPrecision).find("shared-unit-qdq") != std::string::npos &&
            std::string(kActivationPrecision).find("dequantized-to-fp16") != std::string::npos,
        "activation precision names calibrated per-input-channel int8 + shared unit-scale ANE qdq dequantized to fp16");
  check(std::string(kWeightQuantization) == ghostane::kWemmW8A8WeightQuantization &&
            std::string(kWeightQuantization).find("constexpr_affine_dequantize") != std::string::npos &&
            std::string(kWeightQuantization).find("mil-quantize-dequantize") != std::string::npos &&
            std::string(kWeightQuantization).find("per-output-channel") != std::string::npos &&
            std::string(kActivationScaleMode) == "per-input-channel-static-symmetric-fp16-calibrated" &&
            std::string(kActivationScaleFolding).find("host-prescale") != std::string::npos &&
            std::string(kActivationScaleFolding).find("post-dequant") != std::string::npos,
        "precision/quantization/folding strings truthfully describe per-input-channel host prescale + shared unit ANE qdq + host post-dequant");
  check(std::string(kWeightStorage) == ghostane::kWemmW8A8WeightStorage &&
            std::string(kWeightStorage).find("int8-qweight") != std::string::npos &&
            std::string(kWeightStorage).find("constexpr-affine-dequantize") != std::string::npos,
        "weight storage names int8 qweight + fp16 scale + int8 zero point ANE weight file");
  check(std::string(kCacheFormatVersion) == "wemm-ane-w8a8-repack-v2" &&
            std::string(kWemmCalibrationVersion) == "wemm-w8a8-cal-v2" &&
            std::string(kWemmCalibrationId).rfind("wemm-w8a8-cal-v2-", 0) == 0 &&
            std::string(kWemmCalibrationId).size() == 17 + 16,
        "embedded calibration id is per-channel v2 content tag: " + std::string(kWemmCalibrationId));
  check(kWemmOfficialActivationCalibrationCount == 96,
        "embedded official WeMM calibration table has 96 entries (24 layers x 4 kernels)");
  check(kWemmOfficialActivationScalePoolCount == 184320,
        "embedded activation scale pool has 184320 per-input-channel fp16 scales");
  bool entry_ok = true;
  bool unique_ok = true;
  bool scale_ok = true;
  bool hash_ok = true;
  std::size_t expected_offset = 0;
  std::size_t summed_channels = 0;
  std::vector<std::string> seen;
  for (std::size_t i = 0; i < kWemmOfficialActivationCalibrationCount; ++i) {
    const CalibrationEntry &e = kWemmOfficialActivationCalibrationTable[i];
    const std::string tag(e.tag);
    if (std::find(seen.begin(), seen.end(), tag) != seen.end()) unique_ok = false;
    seen.push_back(tag);
    const std::uint16_t *scales = calibration_scales(e);
    std::vector<std::uint16_t> vector_scales(scales, scales + e.input_features);
    std::string scale_error;
    if (e.input_features <= 0 || e.output_features <= 0 || e.scale_offset != expected_offset ||
        !valid_channel_activation_scales(vector_scales, e.input_features, &scale_error) ||
        !std::isfinite(e.calibrated_max_abs) || e.calibrated_max_abs <= 0.0f || e.zero_max_channels != 0) {
      scale_ok = false;
    }
    if (activation_scale_hash_fnv1a64(vector_scales) != e.scale_hash_fnv1a64) hash_ok = false;
    expected_offset += static_cast<std::size_t>(e.input_features);
    summed_channels += static_cast<std::size_t>(e.input_features);
    if (i == 0 && tag != "layer00.gdn_in_proj") entry_ok = false;
    if (i == 1 && tag != "layer00.gdn_out_proj") entry_ok = false;
    if (i == 2 && tag != "layer00.mlp_gate_up") entry_ok = false;
    if (i == 3 && tag != "layer00.mlp_down") entry_ok = false;
    if (i == 12 && tag != "layer03.attn_qkv_proj") entry_ok = false;
    if (i == 13 && tag != "layer03.attn_o_proj") entry_ok = false;
    if (i == 95 && tag != "layer23.mlp_down") entry_ok = false;
  }
  check(entry_ok && unique_ok && scale_ok && hash_ok && summed_channels == kWemmOfficialActivationScalePoolCount &&
            expected_offset == kWemmOfficialActivationScalePoolCount,
        "calibration entries have unique tags in 24x4 kernel order, contiguous per-channel scale offsets, positive dimensions/max_abs and finite positive fp16 scales; embedded hashes match FNV-1a of every scale vector");
  check(kWemmOfficialActivationCalibrationTable[0].input_features == 1024 &&
            kWemmOfficialActivationCalibrationTable[0].output_features == 8224 &&
            kWemmOfficialActivationCalibrationTable[2].input_features == 1024 &&
            kWemmOfficialActivationCalibrationTable[2].output_features == 7168 &&
            kWemmOfficialActivationCalibrationTable[3].input_features == 3584 &&
            kWemmOfficialActivationCalibrationTable[3].output_features == 1024 &&
            kWemmOfficialActivationCalibrationTable[12].output_features == 5120,
        "calibration dimensions match WeMM-0.9B fused projections (1024->8224, 1024->7168, 3584->1024, 1024->5120)");
  check(activation_scale_hash_hex({0x3c00, 0x3800}).rfind("0x", 0) == 0 &&
            activation_scale_hash_hex({0x3c00, 0x3800}).size() == 18 &&
            activation_scale_hash_fnv1a64({0x3c00, 0x3800}) != activation_scale_hash_fnv1a64({0x3800, 0x3c00}),
        "activation scale FNV-1a 64-bit hash is deterministic, channel-order sensitive and formatted as 0x + 16 hex digits");
}

void test_activation_reference() {
  std::printf("\n[W8A8 scalar swing/unit activation int8 reference]\n");
  using namespace ghostane::ane_w8a8;
  ActivationQuantParams scale_one;
  scale_one.scale_fp16 = 0x3c00;
  scale_one.zero_point = 0;
  std::string error;
  check(valid_activation_quant_params(scale_one, &error), "scale=1.0 zero_point=0 is valid: " + error);
  const std::vector<float> input = {0.0f, 1.4f, 2.5f, 3.5f, -2.5f, -128.0f, 200.0f, -200.0f, 127.0f, -0.0f};
  const std::vector<std::int8_t> q = quantize_activations(input.data(), input.size(), scale_one);
  const std::vector<int> expected = {0, 1, 2, 4, -2, -128, 127, -128, 127, 0};
  bool q_ok = q.size() == expected.size();
  for (std::size_t i = 0; q_ok && i < expected.size(); ++i) q_ok = static_cast<int>(q[i]) == expected[i];
  check(q_ok, "scalar quantize uses round-half-to-even and clips to int8 [-128,127]");
  const std::vector<float> deq = dequantize_activations(q.data(), q.size(), scale_one);
  bool dq_ok = deq.size() == expected.size();
  for (std::size_t i = 0; dq_ok && i < expected.size(); ++i) dq_ok = deq[i] == static_cast<float>(expected[i]);
  check(dq_ok, "scalar dequantize returns fp16(q) * fp16(scale) exactly for power-of-two scale");
  ActivationQuantParams bad;
  bad.scale_fp16 = 0x0000;
  check(!valid_activation_quant_params(bad, &error), "zero activation scale rejected");
  bad.scale_fp16 = 0x7c00;
  check(!valid_activation_quant_params(bad, &error), "non-finite activation scale rejected");
  bad.scale_fp16 = 0x3c00;
  bad.zero_point = 1;
  check(!valid_activation_quant_params(bad, &error) && error.find("zero_point") != std::string::npos,
        "non-zero activation zero_point rejected");
}

void test_per_channel_reference() {
  std::printf("\n[W8A8 per-input-channel activation reference and hash]\n");
  using namespace ghostane::ane_w8a8;
  const std::vector<std::uint16_t> scales = {0x3c00, 0x3800, 0x4000};  // 1.0, 0.5, 2.0
  std::string error;
  check(valid_channel_activation_scales(scales, 3, &error),
        "per-channel scale vector length 3, finite positive fp16 values is valid: " + error);
  const std::vector<float> input = {2.5f, 1.0f, -5.0f, 3.5f, 0.25f, -3.0f};  // tokens=2, channels=3
  const std::vector<std::int8_t> q = quantize_activations_per_input_channel(input.data(), 2, 3, scales);
  const std::vector<int> expected_q = {2, 2, -2, 4, 0, -2};
  bool q_ok = q.size() == expected_q.size();
  for (std::size_t i = 0; q_ok && i < expected_q.size(); ++i) q_ok = static_cast<int>(q[i]) == expected_q[i];
  check(q_ok, "per-channel quantize divides each channel by its own fp16 scale, round-half-to-even (2.5->2, 1/0.5=2, -5/2=-2.5->-2, 3.5->4, 0.25/0.5=0.5->0, -3/2=-1.5->-2)");
  const std::vector<float> dq = dequantize_activations_per_input_channel(q.data(), 2, 3, scales);
  const std::vector<float> expected_dq = {2.0f, 1.0f, -4.0f, 4.0f, 0.0f, -4.0f};
  bool dq_ok = dq == expected_dq;
  check(dq_ok, "per-channel dequantize multiplies each q by its own fp16 scale");
  check(throws_invalid([&] { quantize_activations_per_input_channel(input.data(), 2, 3, {0x3c00, 0x3800}); }),
        "per-channel quantize rejects wrong scale count");
  check(throws_invalid([&] { quantize_activations_per_input_channel(input.data(), 2, 3, {0x3c00, 0x0000, 0x4000}); }) &&
            throws_invalid([&] { quantize_activations_per_input_channel(input.data(), 2, 3, {0x3c00, 0x7c00, 0x4000}); }) &&
            throws_invalid([&] { quantize_activations_per_input_channel(input.data(), 2, 3, {0x3c00, 0xbc00, 0x4000}); }),
        "per-channel quantize rejects zero, non-finite and negative channel scales");
  const std::vector<float> nan_input = {std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f};
  check(throws_invalid([&] { quantize_activations_per_input_channel(nan_input.data(), 1, 3, scales); }),
        "per-channel quantize rejects non-finite input activations");
  check(throws_invalid([&] { quantize_activations_per_input_channel(nullptr, 2, 3, scales); }),
        "per-channel quantize rejects null input with non-zero tokens");
  check(!valid_channel_activation_scales(scales, 4, &error) &&
            !valid_channel_activation_scales({}, 0, &error),
        "per-channel validation rejects mismatched/non-positive channel counts");
}

void test_mil_program() {
  std::printf("\n[W8A8 split MIL: shared unit-scale activation qdq kernel + affine conv kernel]\n");
  using namespace ghostane::ane_w8a8;
  const int in = 32;
  const int out = 8;
  const std::size_t count = static_cast<std::size_t>(in) * out;
  std::vector<float> weight(count, 0.0f);
  for (int o = 0; o < out; ++o) {
    for (int i = 0; i < in; ++i) {
      weight[static_cast<std::size_t>(o) * in + i] = static_cast<float>((o + 1) * (i % 5) - (i % 3)) / 128.0f;
    }
  }
  const ghostane::ane_w8a16::QuantizedWeight q = ghostane::ane_w8a16::quantize_per_output_channel(weight, in, out);
  const ghostane::ane_w8a16::AneWeightFile file = ghostane::ane_w8a16::build_ane_weight_file(q);
  ActivationQuantParams unit;
  unit.scale_fp16 = 0x3c00;  // fp16 1.0 for shared activation kernel
  unit.zero_point = 0;
  const std::string act_mil = make_activation_mil_program(in, 64, unit, "shared_unit_qdq_in32");
  check(act_mil.find("func main<ios18>(tensor<fp32, [1, 32, 1, 64]> x)") != std::string::npos &&
            act_mil.find("tensor<fp16, [1, 32, 1, 64]> x16 = cast(dtype=to16, x=x)[name=string(\"cast_in_shared_unit_qdq_in32\")];") != std::string::npos,
        "activation kernel keeps FP32 IOSurface input and casts activations to fp16 with tagged op name");
  check(act_mil.find("tensor<fp16, []> aqs = const()[name=string(\"aqs\"), val=tensor<fp16, []>(1)];") != std::string::npos &&
            act_mil.find("tensor<int8, []> azp = const()[name=string(\"azp\"), val=tensor<int8, []>(0)];") != std::string::npos,
        "shared activation kernel embeds unit fp16 scale 1.0 and int8 zero_point=0 constants");
  check(act_mil.find("string qdt = const()[name=string(\"qdt\"), val=string(\"int8\")];") != std::string::npos &&
            act_mil.find("tensor<int8, [1, 32, 1, 64]> xq = quantize(input=x16, zero_point=azp, scale=aqs, output_dtype=qdt)[name=string(\"quant_act_shared_unit_qdq_in32\")];") != std::string::npos &&
            act_mil.find("tensor<fp16, [1, 32, 1, 64]> xdq = dequantize(input=xq, zero_point=azp, scale=aqs)[name=string(\"dequant_act_shared_unit_qdq_in32\")];") != std::string::npos &&
            act_mil.find("tensor<fp32, [1, 32, 1, 64]> y = cast(dtype=to32, x=xdq)[name=string(\"cast_out_shared_unit_qdq_in32\")];") != std::string::npos,
        "activation kernel performs native MIL quantize int8 + dequantize fp16 and outputs fp32 integer values");
  check(act_mil.find("BLOBFILE") == std::string::npos && act_mil.find("conv(") == std::string::npos,
        "shared activation kernel is weightless and conv-free (private compiler rejects qdq+conv in one graph)");
  const std::string conv_mil = ghostane::ane_w8a16::make_mil_program(in, out, 64, file.offsets);
  check(make_conv_mil_program(in, out, 64, file.offsets) == conv_mil,
        "W8A8 conv MIL reuses the T29b native constexpr_affine_dequantize MIL unchanged");
  check(conv_mil.find("constexpr_affine_dequantize()") != std::string::npos &&
            conv_mil.find("conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=W, x=x16)") != std::string::npos &&
            conv_mil.find(" quantize(") == std::string::npos &&
            conv_mil.find("tensor<fp16, [8, 32, 1, 1]> W = const()[") == std::string::npos,
        "conv kernel natively dequantizes int8 qweight+fp16 scale+int8 zero point and never embeds uncompressed weights");
  check(make_activation_mil_program(in, 64, unit, "shared_unit_qdq_in32") == act_mil,
        "activation MIL generation is deterministic");
  check(make_activation_mil_program(in, 64, unit, "shared_unit_qdq_in32") !=
            make_activation_mil_program(in, 64, unit, "shared_unit_qdq_in64"),
        "instance tag yields distinct activation MIL/identifier per shared input shape");
  check(throws_invalid([&] { make_activation_mil_program(0, 64, unit); }) &&
            throws_invalid([&] { make_activation_mil_program(in, 0, unit); }) &&
            throws_invalid([&] { make_activation_mil_program(in, 64, ActivationQuantParams{}); }) &&
            throws_invalid([&] { make_conv_mil_program(in, out, 0, file.offsets); }),
        "split MIL generation rejects non-positive dimensions and invalid activation params");
}

void test_cache_blob() {
  std::printf("\n[W8A8 v2 cache blob with per-channel calibration binding]\n");
  using namespace ghostane::ane_w8a8;
  std::vector<float> weight = {1.0f, -0.5f, 0.25f, 0.0f, 0.0f, 0.125f, -0.0625f, 0.0f};
  const ghostane::ane_w8a16::QuantizedWeight q = ghostane::ane_w8a16::quantize_per_output_channel(weight, 4, 2);
  const std::vector<std::uint16_t> scales = {0x3c00, 0x3800, 0x3400, 0x3a00};
  const std::vector<std::uint8_t> bytes = encode_cache_blob(q, scales);
  check(bytes.size() == cache_blob_bytes(4, 2) && bytes.size() == kCacheHeaderBytes + 8 + 4 && kCacheHeaderBytes == 32,
        "W8A8 v2 cache blob size is 32-byte header + out*in int8 qweight + out fp16 weight scales");
  check(std::string(reinterpret_cast<const char *>(bytes.data()), 8) == "W8A8Q002",
        "W8A8 v2 cache blob magic is W8A8Q002 (distinct from W8A16Q01 and v1)");
  auto u32 = [&](std::size_t off) {
    return static_cast<std::uint32_t>(bytes[off]) | (static_cast<std::uint32_t>(bytes[off + 1]) << 8) |
           (static_cast<std::uint32_t>(bytes[off + 2]) << 16) | (static_cast<std::uint32_t>(bytes[off + 3]) << 24);
  };
  auto u16 = [&](std::size_t off) {
    return static_cast<std::uint16_t>(bytes[off]) | (static_cast<std::uint16_t>(bytes[off + 1]) << 8);
  };
  auto u64 = [&](std::size_t off) {
    std::uint64_t value = 0;
    for (int i = 0; i < 8; ++i) value |= static_cast<std::uint64_t>(bytes[off + i]) << (8 * i);
    return value;
  };
  check(u32(8) == 4 && u32(12) == 2 && bytes[16] == 0 && bytes[17] == 0 && u16(18) == 4 &&
            u64(20) == activation_scale_hash_fnv1a64(scales) && u32(28) == kActivationCalibrationFormatVersion &&
            kActivationCalibrationFormatVersion == 2,
        "v2 cache header records dims, zero_point 0, reserved 0, scale count 4, channel-ordered scale hash and calibration format version 2");
  bool payload_ok = true;
  for (std::size_t i = 0; i < q.qweight.size(); ++i) {
    if (static_cast<std::int8_t>(bytes[kCacheHeaderBytes + i]) != q.qweight[i]) payload_ok = false;
  }
  bool scale_ok = true;
  for (int o = 0; o < 2; ++o) {
    const std::size_t off = kCacheHeaderBytes + q.qweight.size() + static_cast<std::size_t>(o) * 2;
    if (u16(off) != q.scales_fp16[static_cast<std::size_t>(o)]) scale_ok = false;
  }
  check(payload_ok && scale_ok, "v2 cache blob stores qweight [out,in] and fp16 per-output-channel weight scales exactly");
  ghostane::ane_w8a16::QuantizedWeight decoded;
  std::string error;
  check(decode_cache_blob(bytes, scales, &decoded, &error) && decoded.input_features == 4 &&
            decoded.output_features == 2 && decoded.qweight == q.qweight && decoded.scales_fp16 == q.scales_fp16,
        "v2 cache decode with matching expected per-channel scales round-trips dims/qweight/weight scales: " + error);
  std::vector<std::uint16_t> wrong_scales = scales;
  wrong_scales[2] = 0x3500;
  error.clear();
  check(!decode_cache_blob(bytes, wrong_scales, &decoded, &error) && error.find("hash") != std::string::npos,
        "v2 cache decode rejects a calibration scale vector with a different FNV-1a hash");
  std::vector<std::uint16_t> short_scales = {0x3c00, 0x3800, 0x3400};
  error.clear();
  check(!decode_cache_blob(bytes, short_scales, &decoded, &error) && error.find("invalid") != std::string::npos,
        "v2 cache decode rejects mismatched expected calibration channel count");
  auto bad_with = [&](auto mutate) {
    std::vector<std::uint8_t> b = bytes;
    mutate(b);
    error.clear();
    return !decode_cache_blob(b, scales, &decoded, &error);
  };
  check(bad_with([](std::vector<std::uint8_t> &b) { b[0] = 'X'; }), "v2 cache decode rejects wrong magic");
  check(bad_with([](std::vector<std::uint8_t> &b) { b.pop_back(); }), "v2 cache decode rejects truncated payload");
  check(bad_with([](std::vector<std::uint8_t> &b) { b.push_back(0); }), "v2 cache decode rejects trailing bytes");
  check(bad_with([](std::vector<std::uint8_t> &b) { b[16] = 1; }), "v2 cache decode rejects non-zero activation zero_point");
  check(bad_with([](std::vector<std::uint8_t> &b) { b[17] = 1; }), "v2 cache decode rejects non-zero reserved byte");
  check(bad_with([](std::vector<std::uint8_t> &b) { b[18] = 3; b[19] = 0; }), "v2 cache decode rejects scale count mismatch");
  check(bad_with([](std::vector<std::uint8_t> &b) { b[28] = 1; }), "v2 cache decode rejects unknown calibration format version");
  check(bad_with([](std::vector<std::uint8_t> &b) { b[20] ^= 1; }), "v2 cache decode rejects corrupted scale hash");
  check(bad_with([](std::vector<std::uint8_t> &b) { b[8] = b[9] = b[10] = b[11] = 0; }),
        "v2 cache decode rejects zero declared dimensions");
  check(bad_with([&](std::vector<std::uint8_t> &b) { b[kCacheHeaderBytes + q.qweight.size()] = 0x00; b[kCacheHeaderBytes + q.qweight.size() + 1] = 0x7c; }),
        "v2 cache decode rejects non-finite weight scale bits");
  check(bad_with([&](std::vector<std::uint8_t> &b) { b[kCacheHeaderBytes + q.qweight.size()] = 0x00; b[kCacheHeaderBytes + q.qweight.size() + 1] = 0xbc; }),
        "v2 cache decode rejects negative weight scale bits");
  ghostane::ane_w8a16::QuantizedWeight broken = q;
  broken.qweight.pop_back();
  check(throws_invalid([&] { encode_cache_blob(broken, scales); }), "v2 cache encode rejects inconsistent quantized weights");
  check(throws_invalid([&] { encode_cache_blob(q, {0x3c00, 0x3800}); }) &&
            throws_invalid([&] { encode_cache_blob(q, {0x3c00, 0x0000, 0x3400, 0x3a00}); }) &&
            throws_invalid([&] { encode_cache_blob(q, {0x3c00, 0x7c00, 0x3400, 0x3a00}); }),
        "v2 cache encode rejects wrong scale count/zero/non-finite channel scales");
  std::vector<std::uint8_t> short_bytes(kCacheHeaderBytes - 1, 0);
  check(!decode_cache_blob(short_bytes, scales, &decoded, &error) && error.find("header") != std::string::npos,
        "v2 cache decode rejects blob shorter than header");
}

void test_cache_isolation_w8a8() {
  std::printf("\n[WeMM W8A8 cache root/key/index/format isolation]\n");
  using namespace ghostane;
  using namespace ghostane::ane_w8a8;
  const WemmAnECacheSpec orig = wemm_ane_cache_spec(AneQuantMode::kOriginal);
  const WemmAnECacheSpec fp16 = wemm_ane_cache_spec(AneQuantMode::kFp16);
  const WemmAnECacheSpec w816 = wemm_ane_cache_spec(AneQuantMode::kW8A16);
  const WemmAnECacheSpec w88 = wemm_ane_cache_spec(AneQuantMode::kW8A8);
  check(w88.requested_quant == "w8a8" && w88.mode == AneQuantMode::kW8A8,
        "W8A8 cache spec records requested_quant=w8a8");
  check(w88.cache_root_name == "wemm-ane-w8a8" && w88.cache_root_name != orig.cache_root_name &&
            w88.cache_root_name != w816.cache_root_name &&
            orig.cache_root_name == "wemm-ane-fp16" && w816.cache_root_name == "wemm-ane-w8a16",
        "W8A8 uses its own wemm-ane-w8a8 cache root, distinct from wemm-ane-fp16 and wemm-ane-w8a16");
  check(w88.format_version == "wemm-ane-w8a8-repack-v2" && w88.format_version != orig.format_version &&
            w88.format_version != w816.format_version &&
            w88.manifest_profile == "ane-w8a8" && w88.manifest_profile != w816.manifest_profile &&
            w88.blob_extension == ".w8a8" && w88.blob_extension != w816.blob_extension,
        "W8A8 has distinct v2 format version, manifest profile and .w8a8 blob extension");
  check(w88.weight_precision == kWeightPrecision && w88.weight_precision == w816.weight_precision &&
            w88.activation_precision == kActivationPrecision && w88.activation_precision != w816.activation_precision &&
            w88.weight_quantization == kWeightQuantization && w88.weight_storage == kWeightStorage &&
            w88.activation_calibration_id == kWemmCalibrationId &&
            (orig.weight_quantization.empty() || orig.weight_quantization == "none") && orig.activation_calibration_id.empty() &&
            w816.activation_calibration_id.empty(),
        "W8A8 cache spec carries per-input-channel int8 activation precision, quantization routes, storage and calibration id; older modes unchanged");
  const std::string model = "/models/weMM";
  const std::string cache = "/cache/root";
  check(wemm_ane_cache_root(cache, AneQuantMode::kW8A8) == "/cache/root/wemm-ane-w8a8",
        "cache root helper places W8A8 entries only under wemm-ane-w8a8");
  const std::string id_orig = wemm_ane_index_identity(model, AneQuantMode::kOriginal);
  const std::string id_w816 = wemm_ane_index_identity(model, AneQuantMode::kW8A16);
  const std::string id_w88 = wemm_ane_index_identity(model, AneQuantMode::kW8A8);
  check(id_w88 == model + "\nrequested_quant=w8a8\ncache_format=wemm-ane-w8a8-repack-v2\nactivation_calibration=" +
                          std::string(kWemmCalibrationId) + "\nactivation_precision=" + kActivationPrecision &&
            id_w88 != id_orig && id_w88 != id_w816 &&
            id_orig == model + "\nrequested_quant=original" &&
            id_w816 == model + "\nrequested_quant=w8a16\ncache_format=wemm-ane-w8a16-repack-v1",
        "index identities keep original/fp16/w8a16 legacy strings; W8A8 binds mode, v2 format, calibration id and per-channel activation precision");
  check(wemm_ane_index_path(cache, model, AneQuantMode::kW8A8) ==
            "/cache/root/wemm-ane-w8a8/index-e027408045dc75121534a8a72ecf3385f283663163f6559047660a0edd2fa2bf.json",
        "W8A8 index path matches an independently computed SHA-256 fixture");
  const std::string config(64, 'a');
  const std::string weights(64, 'b');
  const std::string key_w88 = wemm_ane_cache_key(w88, config, weights, 64);
  const std::string key_orig = wemm_ane_cache_key(orig, config, weights, 64);
  const std::string key_w816 = wemm_ane_cache_key(w816, config, weights, 64);
  check(key_w88 == "00493528d528e3a924a955a72d40c6e3df0301c0ec9b98ea06d535dde5244dd6",
        "W8A8 cache key matches independently computed SHA-256 fixture");
  check(key_w88 != key_orig && key_w88 != key_w816 &&
            wemm_ane_cache_key(w88, config, weights, 32) != key_w88 &&
            wemm_ane_cache_key(w88, config, weights, 64, "mlx-affine-4bit") != key_w88,
        "W8A8 cache key differs from original/w8a16 and varies with bucket and actual source dtype");
  WemmAnECacheSpec tweaked = w88;
  tweaked.activation_calibration_id = "wemm-w8a8-cal-v2-0000000000000000";
  check(wemm_ane_cache_key(tweaked, config, weights, 64) != key_w88 &&
            wemm_ane_index_identity(model, AneQuantMode::kW8A8) !=
                model + "\nrequested_quant=w8a8\ncache_format=wemm-ane-w8a8-repack-v2\nactivation_calibration=" +
                    tweaked.activation_calibration_id + "\nactivation_precision=" + kActivationPrecision,
        "changing activation calibration identity changes the W8A8 cache key and index identity");
  check(wemm_ane_cached_weight_bytes(AneQuantMode::kW8A8, 1024, 8) == 32 + 8192 + 16 &&
            wemm_ane_cached_weight_bytes(AneQuantMode::kW8A8, 1024, 8) !=
                wemm_ane_cached_weight_bytes(AneQuantMode::kW8A16, 1024, 8),
        "prepared W8A8 per-kernel cache blob size is 32-byte v2 header + out*in int8 + out fp16 scales (8240 for 1024x8)");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_constants_and_table();
  test_activation_reference();
  test_per_channel_reference();
  test_mil_program();
  test_cache_blob();
  test_cache_isolation_w8a8();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
