// T31b pure unit tests: W4A16 grouped int4 quantization/dequantization,
// blockwise-shift-scale MIL + ANE weight file layout, .w4a16 cache blob
// round-trip, compression accounting and WeMM cache isolation. No model
// weights or private ANE runtime required.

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
#include "ane_w4a16.h"
#include "wemm_ane_cache.h"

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

void test_quantize_exact() {
  std::printf("\n[W4A16 symmetric int4 quantization exact cases]\n");
  using namespace ghostane::ane_w4a16;
  // group_size=2: each row has two independent groups of 2 inputs.
  const int in = 4;
  const int out = 2;
  std::vector<float> weight = {
      3.5f, -1.0f, 0.4375f, -0.0625f,
      0.0f, 0.0f, 0.0f, 0.0f,
  };
  const GroupedWeight q = quantize_group_symmetric(weight, in, out, 2);
  check(q.input_features == in && q.output_features == out && q.group_size == 2 &&
            q.qweight_packed.size() == 4 && q.scales_fp16.size() == 4,
        "quantized weight records shape, packed int4 qweight and fp16 per-group scales");
  check(q.scales_fp16[0] == 0x3800 && q.scales_fp16[1] == 0x2C00 && q.scales_fp16[2] == 0 &&
            q.scales_fp16[3] == 0,
        "scales are fp16(max_abs/7): 0.5 for group0, 0.0625 for group1, zero row stays 0");
  check(q.qweight_packed[0] == 0xE7 && q.qweight_packed[1] == 0xF7 && q.qweight_packed[2] == 0 &&
            q.qweight_packed[3] == 0,
        "signed int4 q values are packed row-major with the even input in the low nibble");
  const std::vector<std::int8_t> unpacked = unpack_qweight(q);
  const std::vector<int> expected_q = {7, -2, 7, -1, 0, 0, 0, 0};
  bool q_ok = unpacked.size() == expected_q.size();
  for (std::size_t i = 0; q_ok && i < expected_q.size(); ++i) q_ok = static_cast<int>(unpacked[i]) == expected_q[i];
  check(q_ok, "unpacked int4 qweight is [7,-2,7,-1] for row0 and zeros for row1");
  const std::vector<float> deq32 = dequantize_to_fp32(q);
  check(deq32.size() == 8 && deq32[0] == 3.5f && deq32[1] == -1.0f && deq32[2] == 0.4375f &&
            deq32[3] == -0.0625f && deq32[4] == 0.0f,
        "dequantize_to_fp32 is exact fp32 q*scale for the reference groups");
  const std::vector<std::uint16_t> deq16 = dequantize_to_fp16_bits(q);
  check(deq16.size() == 8 && deq16[0] == ghostane::ane_w8a16::float_to_fp16_bits(3.5f) &&
            deq16[1] == ghostane::ane_w8a16::float_to_fp16_bits(-1.0f) &&
            deq16[2] == ghostane::ane_w8a16::float_to_fp16_bits(0.4375f) &&
            deq16[3] == ghostane::ane_w8a16::float_to_fp16_bits(-0.0625f),
        "dequantize_to_fp16_bits matches fp16 q*scale for the reference groups");
  // Round-to-nearest-even: ratios against scale=1/16 are 7, 0.5, 0.75, -1.
  const GroupedWeight tie = quantize_group_symmetric(
      std::vector<float>{0.4375f, 0.03125f, 0.046875f, -0.0625f}, 4, 1, 4);
  const std::vector<int> tie_q = {7, 0, 1, -1};
  const std::vector<std::int8_t> tie_unpacked = unpack_qweight(tie);
  bool tie_ok = tie.scales_fp16.size() == 1 && tie.scales_fp16[0] == 0x2C00 && tie_unpacked.size() == 4;
  for (std::size_t i = 0; tie_ok && i < 4; ++i) tie_ok = static_cast<int>(tie_unpacked[i]) == tie_q[i];
  check(tie_ok, "ties round to even (0.5 -> 0, 0.75 -> 1) with fp16 scale 0.0625");
  const std::vector<std::int8_t> neg8 = unpack_qweight(GroupedWeight{4, 1, 2, {0xF8, 0x76}, {0x2000, 0x2000}});
  check(neg8.size() == 4 && neg8[0] == -8 && neg8[1] == -1 && neg8[2] == 6 && neg8[3] == 7,
        "unpack sign-extends all signed int4 codes [-8,7], including -8");
  check(ghostane::ane_w4a16::kQuantBits == 4 && ghostane::ane_w4a16::kQuantMin == -8 &&
            ghostane::ane_w4a16::kQuantMax == 7 &&
            std::string(ghostane::ane_w4a16::kWeightPrecision) == "int4-per-output-channel-symmetric",
        "W4A16 constants pin 4-bit signed range [-8,7] and honest per-output-channel production precision");
}

void test_quantize_general() {
  std::printf("\n[W4A16 bounds, errors and error quantification]\n");
  using namespace ghostane::ane_w4a16;
  const int in = 64;
  const int out = 8;
  const int group = 32;
  std::vector<float> weight(static_cast<std::size_t>(in) * out);
  std::uint32_t state = 0x12345678u;
  for (int o = 0; o < out; ++o) {
    const float row_scale = 0.01f * static_cast<float>(o + 1);
    for (int i = 0; i < in; ++i) {
      state = state * 1664525u + 1013904223u;
      const float u = static_cast<float>((state >> 8) & 0xffffu) / 32768.0f - 1.0f;
      float value = u * row_scale * 4.0f;
      if (o == 3 && i == 0) value = 7.0f;
      if (o == 5 && i == 0) value = -0.0f;
      weight[static_cast<std::size_t>(o) * in + i] = value;
    }
  }
  const GroupedWeight q = quantize_group_symmetric(weight, in, out, group);
  const std::vector<std::int8_t> unpacked = unpack_qweight(q);
  const std::vector<float> deq = dequantize_to_fp32(q);
  bool finite_ok = true;
  bool range_ok = unpacked.size() == weight.size();
  double max_rel_rmse = 0.0;
  for (int o = 0; o < out; ++o) {
    for (int g = 0; g < in / group; ++g) {
      const std::size_t group_idx = static_cast<std::size_t>(o) * (in / group) + g;
      const float scale = ghostane::ane_w8a16::fp16_bits_to_float(q.scales_fp16[group_idx]);
      finite_ok = finite_ok && std::isfinite(scale) && scale >= 0.0f;
      double sq_err = 0.0, sq_ref = 0.0;
      for (int j = 0; j < group; ++j) {
        const int i = g * group + j;
        const std::size_t idx = static_cast<std::size_t>(o) * in + i;
        const int qi = static_cast<int>(unpacked[idx]);
        range_ok = range_ok && qi >= kQuantMin && qi <= kQuantMax;
        const double err = std::fabs(static_cast<double>(deq[idx]) - static_cast<double>(weight[idx]));
        if (scale > 0.0f) range_ok = range_ok && err <= 0.51 * scale + 1e-5;
        sq_err += err * err;
        sq_ref += static_cast<double>(weight[idx]) * weight[idx];
      }
      if (sq_ref > 0.0) max_rel_rmse = std::max(max_rel_rmse, std::sqrt(sq_err / sq_ref));
    }
  }
  check(finite_ok && range_ok, "all fp16 scales finite non-negative and every q in [-8,7]");
  check(max_rel_rmse < 0.12, "grouped int4 relative RMSE stays below 12% (got " + std::to_string(max_rel_rmse) + ")");
  check(q.qweight_packed.size() == weight.size() / 2 && q.scales_fp16.size() == static_cast<std::size_t>(out) * 2,
        "grouped int4 stores 0.5 byte per weight plus one fp16 scale per 32-input group in the study layout");
  const std::vector<float> sat = {0.9f, -0.9f, 0.0f, 0.45f, 0.1f, -0.2f, 0.03f, -0.04f};
  const GroupedWeight qs = quantize_group_symmetric(sat, 4, 2, 4);
  const std::vector<std::int8_t> sat_unpacked = unpack_qweight(qs);
  check(std::abs(static_cast<int>(sat_unpacked[0])) <= 7 && std::abs(static_cast<int>(sat_unpacked[1])) <= 7 &&
            static_cast<int>(sat_unpacked[0]) >= 6 && static_cast<int>(sat_unpacked[1]) <= -6,
        "max-abs elements saturate near symmetric int4 extremes without wrap");
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  std::vector<float> bad_nan(8, 0.0f);
  bad_nan[3] = nan;
  std::vector<float> bad_inf(8, 0.0f);
  bad_inf[5] = inf;
  check(throws_invalid([&] { quantize_group_symmetric(bad_nan, 4, 2, 2); }), "NaN source weight is rejected");
  check(throws_invalid([&] { quantize_group_symmetric(bad_inf, 4, 2, 2); }), "Inf source weight is rejected");
  check(throws_invalid([&] { quantize_group_symmetric(weight, 0, out, group); }), "non-positive input_features is rejected");
  check(throws_invalid([&] { quantize_group_symmetric(weight, in, -1, group); }), "negative output_features is rejected");
  check(throws_invalid([&] { quantize_group_symmetric(weight, in, out + 1, group); }), "element count mismatch is rejected");
  check(throws_invalid([&] { quantize_group_symmetric(weight, in, out, 0); }), "group_size 0 is rejected");
  check(throws_invalid([&] { quantize_group_symmetric(weight, in, out, 33); }), "non-divisible group size is rejected");
  check(throws_invalid([&] { quantize_group_symmetric(std::vector<float>(6, 0.0f), 3, 2, 1); }),
        "odd input_features cannot be packed into int4 pairs and is rejected");
  const GroupedWeight empty = quantize_group_symmetric(std::vector<float>(8, 0.0f), 4, 2, 2);
  check(empty.qweight_packed == std::vector<std::uint8_t>(4, 0) &&
            empty.scales_fp16 == std::vector<std::uint16_t>(4, 0),
        "all-zero matrix quantizes to zero packed qweight and zero scales");
}

void test_ane_weight_file_and_mil() {
  std::printf("\n[ANE W4A16 weight file + constexpr blockwise shift scale MIL]\n");
  using namespace ghostane::ane_w4a16;
  const int in = 64;
  const int out = 8;
  const int group = in;  // production private-ANE kernel: one scale per output channel
  std::vector<float> weight(static_cast<std::size_t>(in) * out, 0.0f);
  for (int o = 0; o < out; ++o) {
    for (int i = 0; i < in; ++i) {
      weight[static_cast<std::size_t>(o) * in + i] = static_cast<float>((o + 1) * (i % 5) - (i % 3)) / 128.0f;
    }
  }
  const GroupedWeight q = quantize_group_symmetric(weight, in, out, group);
  const AneWeightFile file = build_ane_weight_file(q);
  auto u32 = [](const std::vector<std::uint8_t> &b, std::size_t off) {
    return static_cast<std::uint32_t>(b[off]) | (static_cast<std::uint32_t>(b[off + 1]) << 8) |
           (static_cast<std::uint32_t>(b[off + 2]) << 16) | (static_cast<std::uint32_t>(b[off + 3]) << 24);
  };
  auto u64 = [&](const std::vector<std::uint8_t> &b, std::size_t off) {
    return static_cast<std::uint64_t>(u32(b, off)) | (static_cast<std::uint64_t>(u32(b, off + 4)) << 32);
  };
  check(file.weight_bin.size() >= 128 && u32(file.weight_bin, 0) == 2 && u32(file.weight_bin, 4) == 2,
        "ANE weight file starts with the 64-byte two-blob outer header matching Core ML iOS18 output");
  const std::size_t doff = file.offsets.data_blob_offset;
  const std::size_t soff = file.offsets.scale_blob_offset;
  const std::size_t packed_bytes = static_cast<std::size_t>(in) * out / 2;
  const std::size_t scale_bytes = static_cast<std::size_t>(out) * (in / group) * 2;
  check(doff == 64 && soff == ((128 + packed_bytes + 63) / 64) * 64 &&
            file.weight_bin.size() == soff + 64 + scale_bytes,
        "BLOBFILE offsets point at 64-byte aligned blob headers (int4 data at 64, fp16 scales next)");
  auto header_ok = [&](std::size_t off, std::uint32_t type, std::size_t payload_bytes, std::uint64_t data_start) {
    return off + 64 <= file.weight_bin.size() && file.weight_bin[off] == 0xEF && file.weight_bin[off + 1] == 0xBE &&
           file.weight_bin[off + 2] == 0xAD && file.weight_bin[off + 3] == 0xDE &&
           u32(file.weight_bin, off + 4) == type && u32(file.weight_bin, off + 8) == payload_bytes &&
           u64(file.weight_bin, off + 16) == data_start;
  };
  check(header_ok(doff, 8, packed_bytes, 128), "int4 data header has magic/type=8/packed payload size/data_start=128");
  check(header_ok(soff, 1, scale_bytes, soff + 64),
        "scale header has magic/type=1(fp16)/payload size=out*2/data_start=header+64");
  bool payload_ok = true;
  for (std::size_t i = 0; i < packed_bytes; ++i) {
    if (file.weight_bin[128 + i] != q.qweight_packed[i]) payload_ok = false;
  }
  check(payload_ok, "packed int4 qweight payload is stored row-major directly after the data header");
  bool scales_ok = true;
  for (std::size_t i = 0; i < q.scales_fp16.size(); ++i) {
    const std::uint16_t got = static_cast<std::uint16_t>(file.weight_bin[soff + 64 + i * 2]) |
                              (static_cast<std::uint16_t>(file.weight_bin[soff + 64 + i * 2 + 1]) << 8);
    if (got != q.scales_fp16[i]) scales_ok = false;
  }
  check(scales_ok, "fp16 scales are stored little-endian row-major [out, in/group] after the scale header");
  check(scale_bytes == static_cast<std::size_t>(out) * 2, "per-output-channel scales are 2 bytes per output row");
  const std::string mil = make_mil_program(in, out, group, 64, file.offsets);
  check(mil.find("func main<ios18>(tensor<fp32, [1, 64, 1, 64]> x)") != std::string::npos &&
            mil.find("tensor<fp16, [1, 64, 1, 64]> x16 = cast(dtype=to16, x=x)") != std::string::npos,
        "MIL keeps FP32 IOSurface input and casts activations to FP16 (A16)");
  check(mil.find("constexpr_blockwise_shift_scale(") != std::string::npos &&
            mil.find("data = tensor<int4, [8, 64, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(64)))") != std::string::npos,
        "MIL compressed data is signed int4 [out,in,1,1] BLOBFILE at the qweight header offset using iOS18 string/uint64 syntax");
  check(mil.find("scale = tensor<fp16, [8, 1, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(soff) + ")))") != std::string::npos,
        "MIL scale is fp16 [out,1,1,1] BLOBFILE at the scale header offset (single block per output channel)");
  check(mil.find("tensor<fp16, [8, 64, 1, 1]> W = constexpr_blockwise_shift_scale(") != std::string::npos &&
            mil.find("conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=W, x=x16)") != std::string::npos,
        "MIL dequantizes to an fp16 [out,in,1,1] conv weight and runs the fp16 convolution");
  check(mil.find("tensor<int8,") == std::string::npos && mil.find("constexpr_affine_dequantize") == std::string::npos &&
            mil.find("tensor<fp16, [8, 64, 1, 1]> W = const()[") == std::string::npos,
        "MIL never substitutes int8 affine dequantize or an uncompressed fp16 weight constant");
  std::size_t blob_count = 0;
  for (std::size_t pos = 0; (pos = mil.find("BLOBFILE(", pos)) != std::string::npos; ++pos) ++blob_count;
  check(blob_count == 2, "MIL references exactly two weight.bin blobs (int4 qweight, fp16 scales)");
  check(make_mil_program(in, out, group, 64, file.offsets) == mil, "MIL generation is deterministic");
  check(throws_invalid([&] { make_mil_program(0, out, group, 64, file.offsets); }) &&
            throws_invalid([&] { make_mil_program(in, -1, group, 64, file.offsets); }) &&
            throws_invalid([&] { make_mil_program(in, out, 0, 64, file.offsets); }) &&
            throws_invalid([&] { make_mil_program(in, out, group, 0, file.offsets); }) &&
            throws_invalid([&] { make_mil_program(in, out, 33, 64, file.offsets); }),  // 33 does not divide input_features
        "MIL generation rejects non-positive dimensions and non-divisible group sizes");
  GroupedWeight broken = q;
  broken.qweight_packed.pop_back();
  check(throws_invalid([&] { build_ane_weight_file(broken); }), "ANE weight file builder rejects inconsistent packed qweight counts");
  GroupedWeight bad_scale = q;
  bad_scale.scales_fp16[0] = 0x7C00;
  check(throws_invalid([&] { build_ane_weight_file(bad_scale); }), "ANE weight file builder rejects non-finite fp16 scales");
  const AneWeightFile small = build_ane_weight_file(
      quantize_group_symmetric(std::vector<float>{3.5f, -1.0f, 0.4375f, -0.0625f, 0, 0, 0, 0}, 4, 2, 2));
  check(small.weight_bin.size() >= 128 + 4 &&
            std::vector<std::uint8_t>(small.weight_bin.begin() + 128, small.weight_bin.begin() + 128 + 4) ==
                std::vector<std::uint8_t>({0xE7, 0xF7, 0x00, 0x00}),
        "small exact case payload bytes are literally E7 F7 00 00 (low nibble first)");
}

void test_cache_blob() {
  std::printf("\n[W4A16 cache blob serialization]\n");
  using namespace ghostane::ane_w4a16;
  const std::vector<float> weight = {3.5f, -1.0f, 0.4375f, -0.0625f, 0, 0, 0, 0};
  const GroupedWeight q = quantize_group_symmetric(weight, 4, 2, 2);
  const std::vector<std::uint8_t> bytes = encode_cache_blob(q);
  check(bytes.size() == cache_blob_bytes(4, 2, 2) && bytes.size() == 24 + 4 + 8,
        "cache blob size is 24-byte header + out*in/2 packed int4 + out*(in/group) fp16 scales");
  check(std::string(reinterpret_cast<const char *>(bytes.data()), 8) == "W4A16Q01",
        "cache blob magic is W4A16Q01, distinct from W8A16Q01");
  auto u32 = [&](std::size_t off) {
    return static_cast<std::uint32_t>(bytes[off]) | (static_cast<std::uint32_t>(bytes[off + 1]) << 8) |
           (static_cast<std::uint32_t>(bytes[off + 2]) << 16) | (static_cast<std::uint32_t>(bytes[off + 3]) << 24);
  };
  check(u32(8) == 4 && u32(12) == 2 && u32(16) == 2 && u32(20) == 0,
        "cache blob header records input_features, output_features, group_size and reserved=0");
  bool payload_ok = bytes[24] == 0xE7 && bytes[25] == 0xF7 && bytes[26] == 0 && bytes[27] == 0;
  bool scale_ok = bytes.size() == 36;
  for (std::size_t i = 0; scale_ok && i < q.scales_fp16.size(); ++i) {
    const std::uint16_t got = static_cast<std::uint16_t>(bytes[28 + i * 2]) |
                              (static_cast<std::uint16_t>(bytes[28 + i * 2 + 1]) << 8);
    if (got != q.scales_fp16[i]) scale_ok = false;
  }
  check(payload_ok && scale_ok, "cache blob stores packed qweight and fp16 scale bits exactly");
  GroupedWeight decoded;
  std::string error;
  check(decode_cache_blob(bytes, &decoded, &error) && decoded.input_features == 4 && decoded.output_features == 2 &&
            decoded.group_size == 2 && decoded.qweight_packed == q.qweight_packed &&
            decoded.scales_fp16 == q.scales_fp16,
        "cache blob decode round-trips dims/group/packed qweight/scales: " + error);
  std::vector<std::uint8_t> bad_magic = bytes;
  bad_magic[0] = 'X';
  error.clear();
  check(!decode_cache_blob(bad_magic, &decoded, &error) && error.find("magic") != std::string::npos,
        "cache blob decode rejects wrong magic (including W8A16 magic)");
  std::vector<std::uint8_t> w8magic = bytes;
  w8magic[2] = '8';
  error.clear();
  check(!decode_cache_blob(w8magic, &decoded, &error), "cache blob decode rejects W8A16Q01 magic");
  std::vector<std::uint8_t> truncated(bytes.begin(), bytes.end() - 1);
  error.clear();
  check(!decode_cache_blob(truncated, &decoded, &error) && error.find("size") != std::string::npos,
        "cache blob decode rejects truncated payload");
  std::vector<std::uint8_t> extended = bytes;
  extended.push_back(0);
  error.clear();
  check(!decode_cache_blob(extended, &decoded, &error), "cache blob decode rejects trailing bytes");
  std::vector<std::uint8_t> nan_scale = bytes;
  nan_scale[28] = 0x00;
  nan_scale[29] = 0x7c;
  error.clear();
  check(!decode_cache_blob(nan_scale, &decoded, &error) && error.find("non-finite") != std::string::npos,
        "cache blob decode rejects non-finite fp16 scales");
  std::vector<std::uint8_t> neg_scale = bytes;
  neg_scale[28] = 0x00;
  neg_scale[29] = 0xbc;
  error.clear();
  check(!decode_cache_blob(neg_scale, &decoded, &error), "cache blob decode rejects negative fp16 scales");
  std::vector<std::uint8_t> bad_group = bytes;
  bad_group[16] = 3;  // 3 does not divide input_features=4 / odd group
  error.clear();
  check(!decode_cache_blob(bad_group, &decoded, &error), "cache blob decode rejects a group size that does not divide inputs");
  std::vector<std::uint8_t> zero_dims(24, 0);
  const char magic[8] = {'W', '4', 'A', '1', '6', 'Q', '0', '1'};
  std::copy(magic, magic + 8, zero_dims.begin());
  error.clear();
  check(!decode_cache_blob(zero_dims, &decoded, &error), "cache blob decode rejects zero dimensions");
  GroupedWeight broken = q;
  broken.qweight_packed.pop_back();
  check(throws_invalid([&] { encode_cache_blob(broken); }), "cache blob encode rejects inconsistent packed weight buffers");
}

void test_compression_stats() {
  std::printf("\n[weight blob compression accounting]\n");
  using namespace ghostane::ane_w4a16;
  std::vector<float> weight(static_cast<std::size_t>(1024) * 8, 0.25f);
  const GroupedWeight q = quantize_group_symmetric(weight, 1024, 8, 1024);
  const CompressionStats stats = compression_stats(q);
  check(stats.elements == 8192 && stats.fp16_weight_bytes == 16384 && stats.int4_weight_bytes == 4096 &&
            stats.fp16_scale_bytes == 8 * 2,
        "compression stats count fp16 weight 2N bytes, packed int4 N/2 bytes and fp16 per-output-channel scales 2*out");
  check(stats.cache_blob_total_bytes == encode_cache_blob(q).size() &&
            stats.cache_blob_total_bytes == 24 + 4096 + 16 && stats.cache_blob_total_bytes == 4136u,
        "cache blob total bytes include 24-byte header + packed qweight + fp16 per-channel scales");
  check(stats.ane_weight_file_bytes == build_ane_weight_file(q).weight_bin.size() &&
            stats.ane_weight_file_bytes < stats.fp16_weight_bytes,
        "ANE weight file bytes include outer header + two aligned typed headers + int4/fp16 payloads and stay below fp16");
  const double expected_ratio = 1.0 - static_cast<double>(24 + 4096 + 16) / 16384.0;
  check(std::fabs(stats.weight_bytes_reduction_ratio - expected_ratio) < 1e-12 &&
            stats.weight_bytes_reduction_ratio < 0.748 && stats.weight_bytes_reduction_ratio > 0.747,
        "cache blob weight storage reduction vs fp16 is reported honestly (about 74.8% for this kernel)");
  const GroupedWeight full = quantize_group_symmetric(
      std::vector<float>(static_cast<std::size_t>(1024) * 8224, 1.0f), 1024, 8224, 1024);
  const CompressionStats full_stats = compression_stats(full);
  const std::size_t expected_blob = 24 + static_cast<std::size_t>(1024) * 8224 / 2 +
                                   static_cast<std::size_t>(8224) * 2;
  check(full_stats.fp16_weight_bytes == 16842752 && full_stats.int4_weight_bytes == 4210688 &&
            full_stats.cache_blob_total_bytes == expected_blob && full_stats.cache_blob_total_bytes == 4227160u &&
            full_stats.weight_bytes_reduction_ratio > 0.749 && full_stats.weight_bytes_reduction_ratio < 0.7491,
        "representative 1024->8224 kernel reports ~74.9% cache weight storage reduction (~0.502 bytes/weight)");
}

void test_cache_isolation() {
  std::printf("\n[WeMM W4A16 cache root/key/index/format isolation]\n");
  using namespace ghostane;
  const WemmAnECacheSpec fp16 = wemm_ane_cache_spec(AneQuantMode::kFp16);
  const WemmAnECacheSpec w8 = wemm_ane_cache_spec(AneQuantMode::kW8A16);
  const WemmAnECacheSpec w4 = wemm_ane_cache_spec(AneQuantMode::kW4A16);
  check(w4.requested_quant == "w4a16" && w4.cache_root_name == "wemm-ane-w4a16" &&
            w4.cache_root_name != fp16.cache_root_name && w4.cache_root_name != w8.cache_root_name,
        "w4a16 uses its own wemm-ane-w4a16 cache root; original/fp16 and w8a16 stay untouched");
  check(w4.format_version == "wemm-ane-w4a16-repack-v1" && w4.format_version != fp16.format_version &&
            w4.format_version != w8.format_version,
        "w4a16 has a distinct cache format version");
  check(w4.manifest_profile == "ane-w4a16+cpu-fp32" && w4.manifest_profile != fp16.manifest_profile &&
            w4.manifest_profile != w8.manifest_profile,
        "w4a16 manifest profile is the actual effective profile ane-w4a16+cpu-fp32");
  check(w4.blob_extension == ".w4a16" && w4.blob_extension != fp16.blob_extension && w4.blob_extension != w8.blob_extension,
        "w4a16 cache blobs use .w4a16 extension distinct from .fp16 and .w8a16");
  check(w4.weight_precision == "int4-per-output-channel-symmetric" && w4.activation_precision == "fp16" &&
            w4.weight_quantization == "constexpr_blockwise_shift_scale-int4-symmetric-per-output-channel" &&
            w4.weight_storage.find("int4-packed-qweight") != std::string::npos &&
            w4.weight_storage.find("fp16-per-output-channel-scale") != std::string::npos,
        "w4a16 cache spec reports compressed int4 weights, fp16 activations, quantization op and storage");
  const std::string model = "/models/weMM";
  const std::string cache = "/cache/root";
  check(wemm_ane_cache_root(cache, AneQuantMode::kW4A16) == "/cache/root/wemm-ane-w4a16" &&
            wemm_ane_cache_root(cache, AneQuantMode::kW8A16) == "/cache/root/wemm-ane-w8a16" &&
            wemm_ane_cache_root(cache, AneQuantMode::kFp16) == "/cache/root/wemm-ane-fp16",
        "cache root helper isolates the w4a16 directory from w8a16 and fp16");
  const std::string id_w4 = wemm_ane_index_identity(model, AneQuantMode::kW4A16);
  check(id_w4 == model + "\nrequested_quant=w4a16\ncache_format=wemm-ane-w4a16-repack-v1" &&
            id_w4 != wemm_ane_index_identity(model, AneQuantMode::kW8A16) &&
            wemm_ane_index_path(cache, model, AneQuantMode::kW4A16) ==
                "/cache/root/wemm-ane-w4a16/index-80ac260bb5e2ae0defa0b6682ac5c463c5e2ecf0353fab353c1da12407e167b4.json",
        "index identity/path are content-addressed per mode and live only under the w4a16 root");
  const std::string config(64, 'a');
  const std::string weights(64, 'b');
  const std::string key_w4 = wemm_ane_cache_key(w4, config, weights, 64);
  check(key_w4 == "411eb33dc31b562c84801c1a4847cce7ddaae60c82a8ac51d68d8ddb8fac6514" &&
            key_w4 != wemm_ane_cache_key(fp16, config, weights, 64) &&
            key_w4 != wemm_ane_cache_key(w8, config, weights, 64) &&
            wemm_ane_cache_key(w4, config, weights, 32) != key_w4,
        "w4a16 cache key matches independently computed SHA-256 fixture, differs from fp16/w8a16 and varies with bucket");
  check(wemm_ane_cached_weight_bytes(AneQuantMode::kW4A16, 1024, 8) == ane_w4a16::cache_blob_bytes(1024, 8, 1024) &&
            wemm_ane_cached_weight_bytes(AneQuantMode::kW4A16, 1024, 8) == 24 + 4096 + 16 &&
            wemm_ane_cached_weight_bytes(AneQuantMode::kW4A16, 1024, 8224) == 4227160u,
        "prepared per-kernel cache blob size switches to packed int4+fp16 per-output-channel scales only for w4a16");
  check(throws_invalid([] { wemm_ane_cache_spec(static_cast<AneQuantMode>(99)); }) &&
            throws_invalid([] { wemm_ane_cached_weight_bytes(static_cast<AneQuantMode>(99), 4, 4); }),
        "unknown quant mode enum values are rejected by cache helpers");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_quantize_exact();
  test_quantize_general();
  test_ane_weight_file_and_mil();
  test_cache_blob();
  test_compression_stats();
  test_cache_isolation();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
