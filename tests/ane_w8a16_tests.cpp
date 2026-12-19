// T29b pure unit tests: W8A16 quantization/dequantization, MIL and ANE weight
// file layout, cache blob round-trip and WeMM cache-key isolation. No model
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
#include "ane_w8a16.h"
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

void test_fp16_helpers() {
  std::printf("\n[fp16 helpers]\n");
  using namespace ghostane::ane_w8a16;
  check(fp16_bits_to_float(0x3c00) == 1.0f, "0x3c00 is fp16 1.0");
  check(fp16_bits_to_float(0xbc00) == -1.0f, "0xbc00 is fp16 -1.0");
  check(fp16_bits_to_float(0x0000) == 0.0f, "0x0000 is fp16 zero");
  check(fp16_bits_to_float(0x8000) == 0.0f && std::signbit(fp16_bits_to_float(0x8000)),
        "0x8000 is fp16 negative zero");
  check(float_to_fp16_bits(1.0f) == 0x3c00 && float_to_fp16_bits(-1.0f) == 0xbc00,
        "float_to_fp16_bits encodes +/-1.0");
  check(float_to_fp16_bits(0.0078125f) == 0x2000, "1/128 is exact fp16 0x2000");
  check(float_to_fp16_bits(0.5f) == 0x3800 && float_to_fp16_bits(2.0f) == 0x4000,
        "0.5 and 2.0 are exact fp16");
  for (const std::uint16_t bits : {std::uint16_t{0x0001}, std::uint16_t{0x03ff}, std::uint16_t{0x0400},
                                   std::uint16_t{0x3555}, std::uint16_t{0x7bff}, std::uint16_t{0xfbff}}) {
    check(float_to_fp16_bits(fp16_bits_to_float(bits)) == bits,
          "finite fp16 bits round-trip exactly: " + std::to_string(bits));
  }
}

void test_quantize_exact() {
  std::printf("\n[W8A16 per-output-channel quantization]\n");
  using namespace ghostane::ane_w8a16;
  // scale exactly fp16 1/128; values k/128 quantize to k exactly.
  const int in = 4;
  const int out = 2;
  std::vector<float> weight = {
      127.0f / 128.0f, -64.0f / 128.0f, 1.0f / 128.0f, 0.0f,
      0.0f, 0.0f, 0.0f, 0.0f,
  };
  const QuantizedWeight q = quantize_per_output_channel(weight, in, out);
  check(q.input_features == in && q.output_features == out && q.qweight.size() == 8 &&
            q.scales_fp16.size() == 2,
        "quantized weight records shape, qweight[out,in] and scales[out]");
  check(q.scales_fp16[0] == 0x2000, "row 0 scale is exact fp16 1/128 (0x2000)");
  check(q.scales_fp16[1] == 0x0000, "all-zero row has scale 0");
  const std::vector<int> expected_q = {127, -64, 1, 0, 0, 0, 0, 0};
  bool q_ok = true;
  for (int i = 0; i < 8; ++i) q_ok = q_ok && static_cast<int>(q.qweight[i]) == expected_q[i];
  check(q_ok, "qweight is row-major [out,in] with exact q=127,-64,1,0 for row0 and zeros for row1");
  const std::vector<std::uint16_t> deq = dequantize_to_fp16_bits(q);
  check(deq.size() == 8 && deq[0] == float_to_fp16_bits(127.0f / 128.0f) &&
            deq[1] == float_to_fp16_bits(-0.5f) && deq[2] == float_to_fp16_bits(1.0f / 128.0f) &&
            deq[3] == 0x0000 && deq[4] == 0 && deq[5] == 0 && deq[6] == 0 && deq[7] == 0,
        "exact dequantization reproduces q*scale in fp16 (zero row stays +0)");
  const std::vector<float> deq32 = dequantize_to_fp32(q);
  check(deq32.size() == 8 && deq32[0] == 127.0f / 128.0f && deq32[1] == -0.5f &&
            deq32[2] == 1.0f / 128.0f,
        "dequantize_to_fp32 widens the same exact fp16 values");
}

void test_quantize_general() {
  std::printf("\n[W8A16 bounds, errors and error quantification]\n");
  using namespace ghostane::ane_w8a16;
  const int in = 32;
  const int out = 8;
  std::vector<float> weight(static_cast<std::size_t>(in) * out);
  std::uint32_t state = 0x12345678u;
  for (int o = 0; o < out; ++o) {
    const float row_scale = 0.01f * static_cast<float>(o + 1);
    for (int i = 0; i < in; ++i) {
      state = state * 1664525u + 1013904223u;
      const float u = static_cast<float>((state >> 8) & 0xffffu) / 32768.0f - 1.0f;
      float value = u * row_scale * 4.0f;
      if (o == 3 && i == 0) value = 7.0f;    // outlier in one channel
      if (o == 5 && i == 0) value = -0.0f;
      weight[static_cast<std::size_t>(o) * in + i] = value;
    }
  }
  const QuantizedWeight q = quantize_per_output_channel(weight, in, out);
  bool finite_ok = true;
  bool range_ok = true;
  bool row_bound_ok = true;
  double max_rel_rmse = 0.0;
  const std::vector<float> deq = dequantize_to_fp32(q);
  for (int o = 0; o < out; ++o) {
    const float scale = fp16_bits_to_float(q.scales_fp16[o]);
    finite_ok = finite_ok && std::isfinite(scale) && scale >= 0.0f;
    double sq_err = 0.0, sq_ref = 0.0;
    int max_abs_q = 0;
    for (int i = 0; i < in; ++i) {
      const std::size_t idx = static_cast<std::size_t>(o) * in + i;
      const int qi = static_cast<int>(q.qweight[idx]);
      max_abs_q = std::max(max_abs_q, std::abs(qi));
      range_ok = range_ok && qi >= kQuantMin && qi <= kQuantMax;
      const float ref = weight[idx];
      const float got = deq[idx];
      const double err = std::fabs(static_cast<double>(got) - static_cast<double>(ref));
      if (scale > 0.0f) {
        row_bound_ok = row_bound_ok && err <= 0.51 * scale + 0.001 * std::fabs(ref) + 1e-6 * scale;
      }
      sq_err += err * err;
      sq_ref += static_cast<double>(ref) * ref;
    }
    if (sq_ref > 0.0) max_rel_rmse = std::max(max_rel_rmse, std::sqrt(sq_err / sq_ref));
    row_bound_ok = row_bound_ok && max_abs_q <= kQuantMax && max_abs_q >= 1;
  }
  check(finite_ok && range_ok, "all scales finite non-negative and every q in [-127,127]");
  check(row_bound_ok, "per-row reconstruction error is within half an fp16 scale step");
  check(max_rel_rmse < 0.02, "relative RMSE stays below 2% on varied rows (got " +
                                std::to_string(max_rel_rmse) + ")");

  // Saturation check: a value whose ideal ratio slightly exceeds 127 due to
  // fp16 scale rounding is clamped, never wrapped.
  std::vector<float> sat = {0.9f, -0.9f, 0.0f, 0.45f, 0.1f, -0.2f, 0.03f, -0.04f};
  const QuantizedWeight qs = quantize_per_output_channel(sat, 4, 2);
  check(static_cast<int>(qs.qweight[0]) >= kQuantMax - 1 && static_cast<int>(qs.qweight[0]) <= kQuantMax &&
            static_cast<int>(qs.qweight[1]) >= -kQuantMax && static_cast<int>(qs.qweight[1]) <= -kQuantMax + 1,
        "max-abs elements saturate within symmetric int8 range [-127,127]");

  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  std::vector<float> bad_nan(8, 0.0f);
  bad_nan[3] = nan;
  std::vector<float> bad_inf(8, 0.0f);
  bad_inf[5] = inf;
  check(throws_invalid([&] { quantize_per_output_channel(bad_nan, 4, 2); }),
        "NaN source weight is rejected");
  check(throws_invalid([&] { quantize_per_output_channel(bad_inf, 4, 2); }),
        "Inf source weight is rejected");
  check(throws_invalid([&] { quantize_per_output_channel(weight, 0, out); }),
        "non-positive input_features is rejected");
  check(throws_invalid([&] { quantize_per_output_channel(weight, in, -1); }),
        "negative output_features is rejected");
  check(throws_invalid([&] { quantize_per_output_channel(weight, in, out + 1); }),
        "weight element count mismatch is rejected");
  const QuantizedWeight empty = quantize_per_output_channel(std::vector<float>(8, 0.0f), 4, 2);
  check(empty.qweight.size() == 8 && empty.scales_fp16[0] == 0 && empty.scales_fp16[1] == 0,
        "all-zero matrix quantizes to zero qweight and zero scales");
}

ghostane::ane_w8a16::QuantizedWeight broken_quantized() {
  ghostane::ane_w8a16::QuantizedWeight q;
  q.input_features = 4;
  q.output_features = 2;
  q.qweight = {1, 2, 3};
  q.scales_fp16 = {0x2000, 0x2000};
  return q;
}

void test_ane_weight_file_and_mil() {
  std::printf("\n[ANE W8A16 weight file + constexpr affine MIL]\n");
  using namespace ghostane::ane_w8a16;
  const int in = 32;
  const int out = 8;
  const std::size_t count = static_cast<std::size_t>(in) * out;
  std::vector<float> weight(count, 0.0f);
  for (int o = 0; o < out; ++o) {
    for (int i = 0; i < in; ++i) {
      weight[static_cast<std::size_t>(o) * in + i] = static_cast<float>((o + 1) * (i % 5) - (i % 3)) / 128.0f;
    }
  }
  const QuantizedWeight q = quantize_per_output_channel(weight, in, out);
  const AneWeightFile file = build_ane_weight_file(q);
  auto u32 = [](const std::vector<std::uint8_t> &b, std::size_t off) {
    return static_cast<std::uint32_t>(b[off]) | (static_cast<std::uint32_t>(b[off + 1]) << 8) |
           (static_cast<std::uint32_t>(b[off + 2]) << 16) | (static_cast<std::uint32_t>(b[off + 3]) << 24);
  };
  check(file.weight_bin.size() > 128 && file.weight_bin[0] == 0x01 && file.weight_bin[4] == 0x02,
        "ANE weight file starts with the 64-byte outer header used by prepared kernels");
  const std::size_t qoff = file.offsets.qweight_blob_offset;
  const std::size_t soff = file.offsets.scale_blob_offset;
  const std::size_t zoff = file.offsets.zero_point_blob_offset;
  check(qoff == 64 && soff == 128 + count && zoff == ((soff + 64 + out * 2 + 63) / 64) * 64,
        "BLOBFILE offsets point at 64-byte aligned blob headers (q at 64, then scale, then zero point)");
  auto header_ok = [&](std::size_t off, std::uint32_t type, std::size_t payload_bytes, std::uint32_t data_start) {
    return off + 64 <= file.weight_bin.size() && file.weight_bin[off] == 0xEF && file.weight_bin[off + 1] == 0xBE &&
           file.weight_bin[off + 2] == 0xAD && file.weight_bin[off + 3] == 0xDE && u32(file.weight_bin, off + 4) == type &&
           u32(file.weight_bin, off + 8) == payload_bytes && u32(file.weight_bin, off + 16) == data_start;
  };
  check(header_ok(qoff, 4, count, 128), "qweight header has magic/type=4(int8)/payload size=out*in/data_start=128");
  check(header_ok(soff, 1, out * 2, static_cast<std::uint32_t>(soff + 64)),
        "scale header has magic/type=1(fp16)/payload size=out*2/data_start=header+64");
  check(header_ok(zoff, 4, out, static_cast<std::uint32_t>(zoff + 64)),
        "zero-point header has magic/type=4(int8)/payload size=out/data_start=header+64");
  bool qpayload_ok = true;
  for (std::size_t i = 0; i < count; ++i) {
    if (static_cast<std::int8_t>(file.weight_bin[128 + i]) != q.qweight[i]) qpayload_ok = false;
  }
  check(qpayload_ok, "int8 qweight payload is stored row-major directly after the qweight header");
  bool scales_ok = true;
  for (int o = 0; o < out; ++o) {
    const std::uint16_t got = static_cast<std::uint16_t>(file.weight_bin[soff + 64 + o * 2]) |
                              (static_cast<std::uint16_t>(file.weight_bin[soff + 64 + o * 2 + 1]) << 8);
    if (got != q.scales_fp16[static_cast<std::size_t>(o)]) scales_ok = false;
  }
  check(scales_ok, "fp16 per-output-channel scales are stored little-endian after the scale header");
  bool zeros_ok = true;
  for (int o = 0; o < out; ++o) if (file.weight_bin[zoff + 64 + o] != 0) zeros_ok = false;
  check(zeros_ok, "symmetric int8 zero-point payload is all zeros");
  check(file.weight_bin.size() == zoff + 64 + out, "ANE weight file contains exactly the outer header and three blobs");

  const std::string mil = make_mil_program(in, out, 64, file.offsets);
  check(mil.find("func main<ios18>(tensor<fp32, [1, 32, 1, 64]> x)") != std::string::npos &&
            mil.find("tensor<fp16, [1, 32, 1, 64]> x16 = cast(dtype=to16, x=x)") != std::string::npos,
        "MIL keeps FP32 IOSurface input and casts activations to FP16 (A16)");
  check(mil.find("constexpr_affine_dequantize()") != std::string::npos &&
            mil.find("axis=tensor<int32, []>(0)") != std::string::npos &&
            mil.find("tensor<int8, [8, 32, 1, 1]>(BLOBFILE(path=tensor<string, []>(\"@model_path/weights/weight.bin\"), offset=tensor<uint64, []>(64)))") != std::string::npos,
        "MIL quantized_data is int8 [out,in,1,1] BLOBFILE at the qweight header offset");
  check(mil.find("scale=tensor<fp16, [8]>(BLOBFILE(path=tensor<string, []>(\"@model_path/weights/weight.bin\"), offset=tensor<uint64, []>(" + std::to_string(soff) + ")))") != std::string::npos &&
            mil.find("zero_point=tensor<int8, [8]>(BLOBFILE(path=tensor<string, []>(\"@model_path/weights/weight.bin\"), offset=tensor<uint64, []>(" + std::to_string(zoff) + ")))") != std::string::npos,
        "MIL scale (fp16) and zero_point (int8) reference their own weight.bin blob headers");
  check(mil.find("tensor<fp16, [8, 32, 1, 1]> W = constexpr_affine_dequantize()") != std::string::npos &&
            mil.find("conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=W, x=x16)") != std::string::npos,
        "MIL dequantizes to an fp16 [out,in,1,1] conv weight and runs the fp16 convolution");
  check(mil.find("tensor<fp16, [8, 32, 1, 1]> W = const()[") == std::string::npos,
        "MIL never embeds an uncompressed fp16 [out,in] weight constant");
  std::size_t blob_count = 0;
  for (std::size_t pos = 0; (pos = mil.find("BLOBFILE(", pos)) != std::string::npos; ++pos) ++blob_count;
  check(blob_count == 3, "MIL references exactly three weight.bin blobs (qweight, scale, zero point)");
  check(make_mil_program(in, out, 64, file.offsets) == mil, "MIL generation is deterministic");
  check(throws_invalid([&] { make_mil_program(0, out, 64, file.offsets); }) &&
            throws_invalid([&] { make_mil_program(in, -1, 64, file.offsets); }) &&
            throws_invalid([&] { make_mil_program(in, out, 0, file.offsets); }),
        "MIL generation rejects non-positive dimensions");
  QuantizedWeight broken = q;
  broken.qweight.pop_back();
  check(throws_invalid([&] { build_ane_weight_file(broken); }),
        "ANE weight file builder rejects inconsistent qweight counts");
}

void test_cache_blob() {
  std::printf("\n[W8A16 cache blob serialization]\n");
  using namespace ghostane::ane_w8a16;
  std::vector<float> weight = {1.0f, -0.5f, 0.25f, 0.0f, 0.0f, 0.125f, -0.0625f, 0.0f};
  const QuantizedWeight q = quantize_per_output_channel(weight, 4, 2);
  const std::vector<std::uint8_t> bytes = encode_cache_blob(q);
  check(bytes.size() == cache_blob_bytes(4, 2) && bytes.size() == 16 + 8 + 4,
        "cache blob size is 16-byte header + out*in int8 + out fp16 scales");
  check(std::string(reinterpret_cast<const char *>(bytes.data()), 8) == "W8A16Q01",
        "cache blob magic is W8A16Q01");
  auto u32 = [&](std::size_t off) {
    return static_cast<std::uint32_t>(bytes[off]) | (static_cast<std::uint32_t>(bytes[off + 1]) << 8) |
           (static_cast<std::uint32_t>(bytes[off + 2]) << 16) | (static_cast<std::uint32_t>(bytes[off + 3]) << 24);
  };
  check(u32(8) == 4 && u32(12) == 2, "cache blob header records input_features and output_features");
  bool payload_ok = true;
  for (std::size_t i = 0; i < q.qweight.size(); ++i) {
    if (static_cast<std::int8_t>(bytes[16 + i]) != q.qweight[i]) payload_ok = false;
  }
  bool scale_ok = true;
  for (int o = 0; o < 2; ++o) {
    const std::uint16_t got = static_cast<std::uint16_t>(bytes[16 + q.qweight.size() + o * 2]) |
                              (static_cast<std::uint16_t>(bytes[16 + q.qweight.size() + o * 2 + 1]) << 8);
    if (got != q.scales_fp16[static_cast<std::size_t>(o)]) scale_ok = false;
  }
  check(payload_ok && scale_ok, "cache blob stores qweight and fp16 scale bits exactly");
  QuantizedWeight decoded;
  std::string error;
  check(decode_cache_blob(bytes, &decoded, &error) && decoded.input_features == 4 && decoded.output_features == 2 &&
            decoded.qweight == q.qweight && decoded.scales_fp16 == q.scales_fp16,
        "cache blob decode round-trips dims/qweight/scales: " + error);
  std::vector<std::uint8_t> bad_magic = bytes;
  bad_magic[0] = 'X';
  error.clear();
  check(!decode_cache_blob(bad_magic, &decoded, &error) && error.find("magic") != std::string::npos,
        "cache blob decode rejects wrong magic");
  std::vector<std::uint8_t> truncated(bytes.begin(), bytes.end() - 1);
  error.clear();
  check(!decode_cache_blob(truncated, &decoded, &error) && error.find("size") != std::string::npos,
        "cache blob decode rejects truncated payload");
  std::vector<std::uint8_t> extended = bytes;
  extended.push_back(0);
  error.clear();
  check(!decode_cache_blob(extended, &decoded, &error), "cache blob decode rejects trailing bytes");
  std::vector<std::uint8_t> nan_scale = bytes;
  nan_scale[16 + 8] = 0x00;
  nan_scale[16 + 9] = 0x7c;
  error.clear();
  check(!decode_cache_blob(nan_scale, &decoded, &error) && error.find("non-finite") != std::string::npos,
        "cache blob decode rejects non-finite fp16 scales");
  std::vector<std::uint8_t> zero_dims(16, 0);
  zero_dims[0] = 'W'; zero_dims[1] = '8'; zero_dims[2] = 'A'; zero_dims[3] = '1'; zero_dims[4] = '6'; zero_dims[5] = 'Q'; zero_dims[6] = '0'; zero_dims[7] = '1';
  error.clear();
  check(!decode_cache_blob(zero_dims, &decoded, &error), "cache blob decode rejects zero dimensions");
  check(throws_invalid([&] { encode_cache_blob(broken_quantized()); }),
        "cache blob encode rejects inconsistent quantized weight buffers");
}

void test_compression_stats() {
  std::printf("\n[weight blob compression accounting]\n");
  using namespace ghostane::ane_w8a16;
  std::vector<float> weight(static_cast<std::size_t>(1024) * 8, 0.25f);
  const QuantizedWeight q = quantize_per_output_channel(weight, 1024, 8);
  const CompressionStats stats = compression_stats(q);
  check(stats.elements == 8192 && stats.fp16_weight_bytes == 16384 && stats.int8_weight_bytes == 8192 &&
            stats.fp16_scale_bytes == 16 && stats.int8_zero_point_bytes == 8,
        "compression stats count fp16 weight bytes 2N, int8 qweight N, fp16 scales 2*out and int8 zeros out");
  check(stats.cache_blob_total_bytes == encode_cache_blob(q).size() &&
            stats.cache_blob_total_bytes == 16 + 8192 + 16,
        "cache blob total bytes include serialization header + qweight + fp16 scales");
  // Zero-point header is 64-byte aligned after the 16-byte scale payload (48 bytes padding).
  const std::size_t expected_ane_bytes = ((64 + 64 + 8192 + 64 + 16 + 63) / 64) * 64 + 64 + 8;
  check(stats.ane_weight_file_bytes == build_ane_weight_file(q).weight_bin.size() &&
            stats.ane_weight_file_bytes == expected_ane_bytes && expected_ane_bytes == 8520,
        "ANE weight file bytes include outer header + three aligned typed headers + int8/fp16 payloads");
  check(stats.weight_bytes_reduction_ratio > 0.49 && stats.weight_bytes_reduction_ratio < 0.501 &&
            std::fabs(stats.weight_bytes_reduction_ratio - (1.0 - 8224.0 / 16384.0)) < 1e-12,
        "cache blob weight storage reduction is reported against fp16 (about 49.8%)");
  const CompressionStats full = compression_stats(quantize_per_output_channel(
      std::vector<float>(static_cast<std::size_t>(1024) * 8224, 1.0f), 1024, 8224));
  check(full.fp16_weight_bytes == 16842752 && full.int8_weight_bytes == 8421376 &&
            full.cache_blob_total_bytes == 16 + 8421376 + 16448 &&
            full.weight_bytes_reduction_ratio > 0.499 && full.weight_bytes_reduction_ratio < 0.5005,
        "representative 1024->8224 kernel reports ~50% cache weight storage reduction");
}

void test_cache_isolation() {
  std::printf("\n[WeMM cache root/key/index/format isolation]\n");
  using namespace ghostane;
  const WemmAnECacheSpec orig = wemm_ane_cache_spec(AneQuantMode::kOriginal);
  const WemmAnECacheSpec fp16 = wemm_ane_cache_spec(AneQuantMode::kFp16);
  const WemmAnECacheSpec w8 = wemm_ane_cache_spec(AneQuantMode::kW8A16);
  check(orig.requested_quant == "original" && fp16.requested_quant == "fp16" && w8.requested_quant == "w8a16",
        "cache specs name requested_quant original/fp16/w8a16");
  check(orig.cache_root_name == "wemm-ane-fp16" && fp16.cache_root_name == "wemm-ane-fp16" &&
            w8.cache_root_name == "wemm-ane-w8a16" && w8.cache_root_name != orig.cache_root_name,
        "w8a16 uses its own wemm-ane-w8a16 cache root; original/fp16 keep wemm-ane-fp16 entries");
  check(orig.format_version == "wemm-ane-fp16-repack-v3" && fp16.format_version == orig.format_version &&
            w8.format_version == "wemm-ane-w8a16-repack-v1" && w8.format_version != orig.format_version,
        "w8a16 has a distinct cache format version from T28 original/fp16");
  check(orig.manifest_profile == "ane-fp16" && fp16.manifest_profile == "ane-fp16" &&
            w8.manifest_profile == "ane-w8a16" && w8.manifest_profile != fp16.manifest_profile,
        "w8a16 manifest profile is ane-w8a16; original/fp16 stay ane-fp16");
  check(orig.blob_extension == ".fp16" && fp16.blob_extension == ".fp16" && w8.blob_extension == ".w8a16",
        "w8a16 cache blobs use .w8a16 extension distinct from .fp16");
  check(orig.weight_precision == "fp16" && fp16.weight_precision == "fp16" &&
            w8.weight_precision == "int8-per-output-channel-symmetric" &&
            w8.activation_precision == "fp16" && w8.weight_storage.find("constexpr") == std::string::npos &&
            w8.weight_storage.find("int8-qweight") != std::string::npos,
        "w8a16 cache spec reports compressed int8 weights and fp16 activations");
  const std::string model = "/models/weMM";
  const std::string cache = "/cache/root";
  check(wemm_ane_cache_root(cache, AneQuantMode::kOriginal) == "/cache/root/wemm-ane-fp16" &&
            wemm_ane_cache_root(cache, AneQuantMode::kFp16) == "/cache/root/wemm-ane-fp16" &&
            wemm_ane_cache_root(cache, AneQuantMode::kW8A16) == "/cache/root/wemm-ane-w8a16",
        "cache root helper isolates w8a16 directory from original/fp16");
  const std::string id_orig = wemm_ane_index_identity(model, AneQuantMode::kOriginal);
  const std::string id_fp16 = wemm_ane_index_identity(model, AneQuantMode::kFp16);
  const std::string id_w8 = wemm_ane_index_identity(model, AneQuantMode::kW8A16);
  check(id_orig == model + "\nrequested_quant=original" &&
            id_fp16 == model + "\nrequested_quant=fp16" &&
            id_w8 == model + "\nrequested_quant=w8a16\ncache_format=wemm-ane-w8a16-repack-v1",
        "index identities keep original/fp16 legacy strings and give w8a16 its own mode+format identity");
  check(id_w8 != id_orig && id_w8 != id_fp16 &&
            wemm_ane_index_path(cache, model, AneQuantMode::kW8A16) ==
                "/cache/root/wemm-ane-w8a16/index-03a0f4cb5bea00db0c4ff0dcb035e087806606169fed0bb71944cb106e4d350b.json" &&
            wemm_ane_index_path(cache, model, AneQuantMode::kOriginal) ==
                "/cache/root/wemm-ane-fp16/index-3a6b8b071954c7bc0b79b88f0b66b00139886fdd127a593951197509a997239b.json" &&
            wemm_ane_index_path(cache, model, AneQuantMode::kFp16) ==
                "/cache/root/wemm-ane-fp16/index-f7d259cb18dcc6442eed8b16c26d39c72a07dd9f8c42bc08ba683838f5c1cada.json",
        "index paths are content-addressed per mode and w8a16 lives only under its isolated root");
  const std::string config(64, 'a');
  const std::string weights(64, 'b');
  const std::string key_orig = wemm_ane_cache_key(orig, config, weights, 64);
  const std::string key_fp16 = wemm_ane_cache_key(fp16, config, weights, 64);
  const std::string key_w8 = wemm_ane_cache_key(w8, config, weights, 64);
  check(key_orig == "cf9ea3223b9ba2a6c4a18e91b88df55143dcf92ea43d78626e75cb31110ecd74" &&
            key_fp16 == "af2478360fe547b696a4ce3dfc652d58e3bc1035c65267be36b1f3911233d9bf" &&
            key_w8 == "8cade66fa4f618a651b72b0d4ba8e6f23bb25ab48e414341473b0d37a6883f63",
        "cache keys match independently computed SHA-256 fixtures; original/fp16 legacy keys are unchanged");
  check(key_w8 != key_orig && key_w8 != key_fp16 && key_orig != key_fp16 &&
            wemm_ane_cache_key(w8, config, weights, 32) != key_w8,
        "w8a16 cache key differs from original/fp16 and varies with bucket");
  check(wemm_ane_cached_weight_bytes(AneQuantMode::kOriginal, 1024, 8) == 16384 &&
            wemm_ane_cached_weight_bytes(AneQuantMode::kFp16, 1024, 8) == 16384 &&
            wemm_ane_cached_weight_bytes(AneQuantMode::kW8A16, 1024, 8) == 16 + 8192 + 16,
        "prepared per-kernel cache blob size switches to int8+scale encoding only for w8a16");
  check(throws_invalid([] { wemm_ane_cache_spec(static_cast<AneQuantMode>(99)); }) &&
            throws_invalid([] { wemm_ane_cached_weight_bytes(static_cast<AneQuantMode>(99), 4, 4); }),
        "unknown quant mode enum values are rejected by cache helpers");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_fp16_helpers();
  test_quantize_exact();
  test_quantize_general();
  test_ane_weight_file_and_mil();
  test_cache_blob();
  test_compression_stats();
  test_cache_isolation();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
