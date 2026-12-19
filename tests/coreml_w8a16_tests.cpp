// Unit tests for T29a native Core ML W8A16 quantization and MIL serialization.
// Pure C++ with no model weights or Core ML runtime required.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

#include "gemma_safetensors_converter.h"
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

std::uint32_t read_u32(const std::string &bytes, std::size_t offset) {
  std::uint32_t value = 0;
  std::memcpy(&value, bytes.data() + offset, sizeof(value));
  return value;
}

std::uint64_t read_u64(const std::string &bytes, std::size_t offset) {
  std::uint64_t value = 0;
  std::memcpy(&value, bytes.data() + offset, sizeof(value));
  return value;
}

void test_mil_constexpr_affine_dequantize() {
  std::printf("\n[MIL constexpr_affine_dequantize and INT8 blob serialization]\n");
  ghostane::mlprogram::WeightBlobStore store;
  ghostane::mlprogram::MilProgram program;
  const std::vector<std::uint8_t> q = {127, 192, 2, 255, 127, 231, 38, 205};
  const std::vector<std::uint16_t> scales = {0x3800, 0x2008};
  const std::vector<std::uint8_t> zero_points = {0, 0};
  const auto w = program.constexpr_affine_dequantize(store, q, {2, 4}, scales, {2}, zero_points, 0, "Wfixture");
  check(w.data_type == ghostane::mlprogram::kDataTypeFloat16 && w.shape == ghostane::mlprogram::Shape({2, 4}),
        "dequantize op output is fp16 with quantized_data shape");
  const auto x = ghostane::mlprogram::Value{"x", ghostane::mlprogram::kDataTypeFloat16, {1, 4}};
  (void)program.op("matmul", {{"x", {x}}, {"y", {w}}}, ghostane::mlprogram::kDataTypeFloat16, {1, 2}, "y");
  ghostane::mlprogram::ModelSpec spec;
  spec.function_name = "main";
  spec.opset = "CoreML8";
  spec.inputs = {{"x", 65552, {1, 4}}};
  spec.outputs = {{"y", 65552, {1, 2}}};
  const std::string model = program.serialize_model(spec);
  const std::string weights = store.serialize();
  check(contains(model, "constexpr_affine_dequantize") && contains(model, "quantized_data") &&
            contains(model, "zero_point") && contains(model, "scale") && contains(model, "axis"),
        "serialized ML Program contains the affine dequantize op and its four attributes");
  check(program.operation_count() == 2 && store.count() == 3,
        "parameters are op attributes (one op + three blobs), not extra const operations");
  check(weights.size() == 448 && read_u32(weights, 0) == 3 && read_u32(weights, 4) == 2,
        "weight.bin header records three blobs, version 2 and expected padded size");
  const std::vector<std::tuple<std::size_t, std::size_t, std::uint32_t>> expected_blobs = {
      {64, 8, 4}, {192, 4, 1}, {320, 2, 4}};
  bool blobs_ok = true;
  for (const auto &[offset, size, version] : expected_blobs) {
    blobs_ok = blobs_ok && read_u32(weights, offset) == 0xdeadbeefu && read_u32(weights, offset + 4) == version &&
               read_u64(weights, offset + 8) == size && read_u64(weights, offset + 16) == offset + 64;
  }
  check(blobs_ok, "INT8 payload/zero-point blobs use entry version 4, FP16 scale uses version 1, all keep size/data_offset invariants");
  const std::string q_blob = weights.substr(128, 8);
  const std::string scale_blob = weights.substr(256, 4);
  const std::string zero_blob = weights.substr(384, 2);
  check(q_blob == std::string(reinterpret_cast<const char *>(q.data()), q.size()) &&
            scale_blob == std::string(reinterpret_cast<const char *>(scales.data()), 4) &&
            zero_blob == std::string(2, '\0'),
        "blob payload bytes hold signed INT8 payload, little-endian FP16 scales and INT8 zero points");

  const auto w2 = program.constexpr_affine_dequantize(store, q, {2, 4}, scales, {2}, zero_points, 0, "Wsecond");
  check(w2.name != w.name && store.count() == 6 && store.file_size() == 832,
        "each op appends independent quantized payload, scale and zero-point blobs");

  std::string error;
  bool rejected = false;
  try {
    (void)program.constexpr_affine_dequantize(store, {1, 2, 3}, {2, 4}, scales, {2}, zero_points, 0, "bad");
  } catch (const std::exception &exception) {
    rejected = true;
    error = exception.what();
  }
  check(rejected && contains(error, "quantized_data") && contains(error, "2 * 4"),
        "quantized_data byte count is validated against the 2-D shape");
  rejected = false;
  error.clear();
  try {
    (void)program.constexpr_affine_dequantize(store, q, {2, 4}, {0x3c00}, {2}, zero_points, 0, "bad");
  } catch (const std::exception &exception) {
    rejected = true;
    error = exception.what();
  }
  check(rejected && contains(error, "scale"), "one scale per output channel is validated");
}

void test_w8a16_symmetric_per_output_channel() {
  std::printf("\n[W8A16 symmetric int8 per-output-channel quantization]\n");
  const std::vector<float> values = {
      63.5f, -32.0f, 1.0f, -0.5f,
      1.0f, -0.2f, 0.3f, -0.4f,
      0.0f, 0.0f, 0.0f, 0.0f,
  };
  std::vector<std::uint8_t> quantized;
  std::vector<std::uint16_t> scales;
  ghostane::GemmaW8A16QuantStats stats;
  std::string error;
  const bool ok = ghostane::quantize_gemma_linear_weight_w8a16(values, {3, 4}, &quantized, &scales, &stats, &error);
  check(ok, "3x4 fixture quantizes: " + error);
  const std::vector<std::uint8_t> expected_q = {
      127, 192, 2, 255,
      127, 231, 38, 205,
      0, 0, 0, 0,
  };
  check(quantized == expected_q, "int8 payload is row-major two's-complement, symmetric [-127,127], round-to-nearest-even");
  check(scales == std::vector<std::uint16_t>({0x3800, 0x2008, 0x3c00}),
        "one fp16 scale per output channel (axis 0); zero row uses a finite unit scale");
  check(stats.source_tensors == 1 && stats.source_elements == 12 && stats.int8_bytes == 12 &&
            stats.scale_bytes == 6 && stats.zero_point_bytes == 3 && stats.zero_rows == 1 &&
            stats.clipped_values == 0,
        "quantization stats record source elements, int8 payload, fp16 scales, logical zero points and zero rows");
  check(std::fabs(stats.max_abs_error - 0.00316162) < 2e-6,
        "max absolute dequantization error matches literal fp16-scale reference (0.00316162)");
  const double expected_rms = std::sqrt(0.000013052096 / 12.0);
  check(std::fabs(stats.rms_error() - expected_rms) < 2e-6,
        "RMS dequantization error is accumulated over all elements");
  check(stats.sum_squared_error > 0.000013 && stats.sum_squared_error < 0.000014,
        "squared dequantization error is exposed for independent aggregation");
}

void test_w8a16_rejections() {
  std::printf("\n[W8A16 quantization rejection and finite edge cases]\n");
  std::vector<std::uint8_t> q;
  std::vector<std::uint16_t> scales;
  std::string error;
  {
    ghostane::GemmaW8A16QuantStats stats;
    check(!ghostane::quantize_gemma_linear_weight_w8a16({1, 2, 3, 4}, {2, 3}, &q, &scales, &stats, &error) &&
              contains(error, "shape") && contains(error, "elements"),
          "value count mismatch is rejected with shape diagnostic");
  }
  {
    ghostane::GemmaW8A16QuantStats stats;
    error.clear();
    check(!ghostane::quantize_gemma_linear_weight_w8a16({1, 2, 3, 4}, {2}, &q, &scales, &stats, &error) &&
              contains(error, "2-D"),
          "non-2-D linear weight shape is rejected");
  }
  {
    ghostane::GemmaW8A16QuantStats stats;
    error.clear();
    check(!ghostane::quantize_gemma_linear_weight_w8a16({1.0f, std::numeric_limits<float>::quiet_NaN()}, {1, 2}, &q, &scales, &stats, &error) &&
              contains(error, "non-finite"),
          "NaN source value is rejected");
  }
  {
    ghostane::GemmaW8A16QuantStats stats;
    error.clear();
    check(!ghostane::quantize_gemma_linear_weight_w8a16({1.0e9f, 1.0f}, {1, 2}, &q, &scales, &stats, &error) &&
              contains(error, "overflow"),
          "per-channel scale that overflows fp16 is rejected explicitly");
  }
  {
    ghostane::GemmaW8A16QuantStats stats;
    error.clear();
    const bool ok = ghostane::quantize_gemma_linear_weight_w8a16({127.0f, 0.5f, 1.5f, 3.0f}, {1, 4}, &q, &scales, &stats, &error);
    check(ok && scales == std::vector<std::uint16_t>({0x3c00}) && q == std::vector<std::uint8_t>({127, 0, 2, 3}) &&
              std::fabs(stats.max_abs_error - 0.5) < 1e-9,
          "half-integer quotients round to nearest even and expose their dequant error");
  }
  {
    ghostane::GemmaW8A16QuantStats stats;
    error.clear();
    const bool ok = ghostane::quantize_gemma_linear_weight_w8a16({1.0e-9f, -1.0e-9f}, {1, 2}, &q, &scales, &stats, &error);
    check(ok && scales.size() == 1 && scales[0] == 0x0001u && q == std::vector<std::uint8_t>({0, 0}),
          "near-zero row keeps a finite non-overflowing fp16 scale");
  }
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_w8a16_symmetric_per_output_channel();
  test_w8a16_rejections();
  test_mil_constexpr_affine_dequantize();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
