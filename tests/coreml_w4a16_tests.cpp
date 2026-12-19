// Unit tests for T31a native Core ML W4A16 quantization and MIL serialization.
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

void append_row(std::vector<float> *values, const std::vector<float> &row) {
  values->insert(values->end(), row.begin(), row.end());
}

void test_mil_constexpr_blockwise_shift_scale() {
  std::printf("\n[MIL constexpr_blockwise_shift_scale and INT4/FP16 blob serialization]\n");
  check(ghostane::mlprogram::kDataTypeInt4 == 25, "INT4 is MIL DataType value 25");
  ghostane::mlprogram::WeightBlobStore store;
  ghostane::mlprogram::MilProgram program;
  std::vector<std::uint8_t> packed(64);
  for (std::size_t i = 0; i < packed.size(); ++i) packed[i] = static_cast<std::uint8_t>((i * 37u + 0x81u) & 0xffu);
  const std::vector<std::uint16_t> scales = {0x3c00, 0x3000, 0x3800, 0x2c00};
  const auto w = program.constexpr_blockwise_shift_scale(store, packed, {2, 64}, scales, {2, 2}, "Wfixture");
  check(w.data_type == ghostane::mlprogram::kDataTypeFloat16 &&
            w.shape == ghostane::mlprogram::Shape({2, 64}),
        "blockwise shift/scale output is fp16 with the logical data shape");
  const auto x = ghostane::mlprogram::Value{"x", ghostane::mlprogram::kDataTypeFloat16, {1, 64}};
  (void)program.op("matmul", {{"x", {x}}, {"y", {w}}}, ghostane::mlprogram::kDataTypeFloat16, {1, 2}, "y");
  ghostane::mlprogram::ModelSpec spec;
  spec.function_name = "main";
  spec.opset = "CoreML8";
  spec.inputs = {{"x", 65552, {1, 64}}};
  spec.outputs = {{"y", 65552, {1, 2}}};
  const std::string model = program.serialize_model(spec);
  const std::string weights = store.serialize();
  auto occurrences = [](const std::string &text, const std::string &needle) {
    std::size_t count = 0;
    for (std::size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size())) ++count;
    return count;
  };
  ghostane::mlprogram::ModelSpec classic = spec;
  classic.function_name = "embed_64";
  classic.classic_single_function_description = true;
  ghostane::mlprogram::ModelSpec multifunction = classic;
  multifunction.classic_single_function_description = false;
  const std::string classic_model = program.serialize_model(classic);
  const std::string multifunction_model = program.serialize_model(multifunction);
  check(occurrences(classic_model, "embed_64") == 0 && occurrences(classic_model, "main") >= 1 &&
            occurrences(multifunction_model, "embed_64") >= 3 &&
            classic_model.size() + 16 < multifunction_model.size(),
        "classic single-function description emits main as sole ML Program function key and omits FunctionDescription/defaultFunctionName");
  check(contains(model, "constexpr_blockwise_shift_scale") && contains(model, "CoreML8") &&
            !contains(model, "constexpr_affine_dequantize"),
        "serialized ML Program contains the Core ML8 blockwise shift/scale op, not int8 affine dequantize");
  check(contains(model, "data") && contains(model, "scale") && !contains(model, "offset"),
        "symmetric blockwise op binds inline data and scale inputs and omits the implicit-zero offset");
  check(program.operation_count() == 2 && store.count() == 2,
        "blockwise weights are inline op inputs (one op + two blobs), not extra const operations");
  check(weights.size() == 320 && read_u32(weights, 0) == 2 && read_u32(weights, 4) == 2,
        "weight.bin header records two blobs, version 2 and expected padded size");
  check(read_u32(weights, 64) == 0xdeadbeefu && read_u32(weights, 68) == 8 && read_u64(weights, 72) == 64 &&
            read_u64(weights, 80) == 128,
        "nibble-packed INT4 data uses blob entry version 8 with logical packed size and 64-byte header");
  check(read_u32(weights, 192) == 0xdeadbeefu && read_u32(weights, 196) == 1 && read_u64(weights, 200) == 8 &&
            read_u64(weights, 208) == 256,
        "FP16 block scales use blob entry version 1 with little-endian payload");
  check(weights.substr(128, 64) == std::string(reinterpret_cast<const char *>(packed.data()), packed.size()),
        "INT4 blob payload preserves low-nibble-first packed bytes written by the quantizer");
  check(weights.substr(256, 8) == std::string(reinterpret_cast<const char *>(scales.data()), 8),
        "FP16 scale blob payload is the little-endian fp16 scale bits");
  const auto w2 = program.constexpr_blockwise_shift_scale(store, packed, {2, 64}, scales, {2, 2}, "Wsecond");
  check(w2.name != w.name && store.count() == 4 && store.file_size() == 576,
        "each blockwise op appends independent packed-data and scale blobs");
  std::string error;
  bool rejected = false;
  try {
    (void)program.constexpr_blockwise_shift_scale(store, std::vector<std::uint8_t>{1, 2, 3}, {2, 64}, scales, {2, 2}, "bad");
  } catch (const std::exception &exception) {
    rejected = true;
    error = exception.what();
  }
  check(rejected && contains(error, "packed_int4_data") && contains(error, "64"),
        "packed INT4 payload byte count is validated against the logical shape");
  rejected = false;
  error.clear();
  try {
    (void)program.constexpr_blockwise_shift_scale(store, packed, {2, 64}, scales, {4}, "bad");
  } catch (const std::exception &exception) {
    rejected = true;
    error = exception.what();
  }
  check(rejected && contains(error, "same rank"), "scale rank must match data rank");
  rejected = false;
  error.clear();
  try {
    (void)program.constexpr_blockwise_shift_scale(store, packed, {2, 64}, scales, {2, 3}, "bad");
  } catch (const std::exception &exception) {
    rejected = true;
    error = exception.what();
  }
  check(rejected && contains(error, "divide"), "each block scale dimension must evenly divide the data dimension");
  rejected = false;
  error.clear();
  try {
    (void)program.constexpr_blockwise_shift_scale(store, packed, {2, 64}, {0x3c00}, {2, 2}, "bad");
  } catch (const std::exception &exception) {
    rejected = true;
    error = exception.what();
  }
  check(rejected && contains(error, "scale"), "scale count must equal the block count");
}

void test_w4a16_symmetric_per_block32() {
  std::printf("\n[W4A16 symmetric int4 nibble-packed per-block32 quantization]\n");
  check(ghostane::kGemmaW4A16BlockSize == 32, "production W4A16 block size is 32 input features per row");
  const std::vector<float> row0 = {
      -7.0f, -6.0f, -5.0f, -4.0f, -3.0f, -2.0f, -1.0f, 0.0f,
      0.5f,  1.5f,  2.5f,  3.5f,  4.5f,  5.5f,  6.5f,  7.0f,
      -0.5f, -1.5f, -2.5f, -3.5f, -4.5f, -5.5f, -6.5f, 0.25f,
      -0.25f, 6.0f, -6.0f, 0.99f, -0.99f, 7.0f, -7.0f, 0.777f,
  };
  std::vector<float> values;
  append_row(&values, row0);
  append_row(&values, std::vector<float>(32, 0.0f));
  std::vector<float> row2(32, 0.0f);
  row2[0] = 0.875f;
  row2[1] = -0.875f;
  append_row(&values, row2);
  std::vector<std::uint8_t> packed;
  std::vector<std::uint16_t> scales;
  ghostane::GemmaW4A16QuantStats stats;
  std::string error;
  const bool ok = ghostane::quantize_gemma_linear_weight_w4a16(values, {3, 32}, &packed, &scales, &stats, &error);
  check(ok, "3x32 fixture quantizes: " + error);
  const std::string expected_row0_hex = "a9cbed0f20426476e0ceac0a601a7f19";
  std::string packed_hex;
  for (std::size_t i = 0; i < 16 && i < packed.size(); ++i) {
    char buffer[4];
    std::snprintf(buffer, sizeof(buffer), "%02x", static_cast<unsigned>(packed[i]));
    packed_hex += buffer;
  }
  check(packed_hex == expected_row0_hex,
        "row0 packed bytes are two signed int4 two's-complement nibbles per byte, low nibble first: " + packed_hex);
  check(packed.size() == 48 && packed[16] == 0 && packed[31] == 0 && packed[32] == 0x97 &&
            packed[33] == 0 && packed[47] == 0,
        "zero block packs sixteen zero bytes and 0.875/-0.875 block packs 0x97 low-nibble-first");
  check(scales == std::vector<std::uint16_t>({0x3c00, 0x3c00, 0x3000}),
        "one fp16 scale per 32-element block; max_abs 7 uses 1.0, zero block uses finite unit scale, 0.875 uses 0.125");
  check(stats.source_tensors == 1 && stats.source_elements == 96 && stats.packed_int4_bytes == 48 &&
            stats.scale_bytes == 6 && stats.blocks == 3 && stats.zero_blocks == 1 && stats.clipped_values == 0,
        "stats record source elements, packed INT4 payload bytes, fp16 scale bytes, blocks and zero blocks");
  check(std::fabs(stats.max_abs_error - 0.5) < 1e-9,
        "max absolute dequantization error matches literal fp16-scale reference (0.5)");
  const double expected_rms = std::sqrt(3.674929 / 96.0);
  check(std::fabs(stats.sum_squared_error - 3.674929) < 1e-6 && std::fabs(stats.rms_error() - expected_rms) < 1e-6,
        "dequantization squared error and RMS aggregate all elements against fp16-rounded scales");
  std::vector<float> pc_values(128, 0.0f);
  pc_values[0] = 7.0f;
  pc_values[32] = -3.5f;
  for (std::size_t i = 64; i < 128; ++i) pc_values[i] = 1.75f;
  std::vector<std::uint8_t> pc_packed;
  std::vector<std::uint16_t> pc_scales;
  ghostane::GemmaW4A16QuantStats pc_stats;
  error.clear();
  const bool pc_ok = ghostane::quantize_gemma_linear_weight_w4a16(pc_values, {2, 64}, &pc_packed, &pc_scales,
                                                                   &pc_stats, &error, 64);
  check(pc_ok && pc_packed.size() == 64 && pc_scales == std::vector<std::uint16_t>({0x3c00, 0x3400}) &&
            pc_stats.blocks == 2 && pc_stats.scale_bytes == 4 && pc_stats.packed_int4_bytes == 64 &&
            pc_stats.clipped_values == 0,
        "per-output-channel mode stores one fp16 scale per row (block size = all input features)");
}

void test_w4a16_edge_cases() {
  std::printf("\n[W4A16 zero block, subnormal scale and rejection edge cases]\n");
  std::vector<std::uint8_t> packed;
  std::vector<std::uint16_t> scales;
  std::string error;
  {
    ghostane::GemmaW4A16QuantStats stats;
    const bool ok = ghostane::quantize_gemma_linear_weight_w4a16(std::vector<float>(32, 0.0f), {1, 32},
                                                                  &packed, &scales, &stats, &error);
    check(ok && scales == std::vector<std::uint16_t>({0x3c00}) && packed == std::vector<std::uint8_t>(16, 0) &&
              stats.zero_blocks == 1 && stats.max_abs_error == 0.0,
          "all-zero block keeps finite unit scale, zero payload and zero error");
  }
  {
    ghostane::GemmaW4A16QuantStats stats;
    std::vector<float> tiny(32, 0.0f);
    tiny[0] = 1.0e-9f;
    tiny[1] = -1.0e-9f;
    error.clear();
    const bool ok = ghostane::quantize_gemma_linear_weight_w4a16(tiny, {1, 32}, &packed, &scales, &stats, &error);
    check(ok && scales == std::vector<std::uint16_t>({0x0001}) && packed == std::vector<std::uint8_t>(16, 0) &&
              stats.zero_blocks == 0,
          "near-zero block clamps the fp16 scale to the smallest positive subnormal and quantizes to zero");
  }
  {
    ghostane::GemmaW4A16QuantStats stats;
    error.clear();
    check(!ghostane::quantize_gemma_linear_weight_w4a16({1, 2, 3, 4}, {2, 3}, &packed, &scales, &stats, &error) &&
              contains(error, "shape") && contains(error, "elements"),
          "value count mismatch is rejected with shape diagnostic");
  }
  {
    ghostane::GemmaW4A16QuantStats stats;
    error.clear();
    check(!ghostane::quantize_gemma_linear_weight_w4a16({1, 2, 3, 4}, {2}, &packed, &scales, &stats, &error) &&
              contains(error, "2-D"),
          "non-2-D linear weight shape is rejected");
  }
  {
    ghostane::GemmaW4A16QuantStats stats;
    error.clear();
    check(!ghostane::quantize_gemma_linear_weight_w4a16(std::vector<float>(48, 0.1f), {1, 48}, &packed, &scales,
                                                       &stats, &error) &&
              contains(error, "divisible") && contains(error, "32"),
          "input feature count not divisible by block size 32 is rejected explicitly");
  }
  {
    ghostane::GemmaW4A16QuantStats stats;
    error.clear();
    std::vector<float> bad(32, 0.0f);
    bad[7] = std::numeric_limits<float>::quiet_NaN();
    check(!ghostane::quantize_gemma_linear_weight_w4a16(bad, {1, 32}, &packed, &scales, &stats, &error) &&
              contains(error, "non-finite"),
          "NaN source value is rejected");
  }
  {
    ghostane::GemmaW4A16QuantStats stats;
    error.clear();
    std::vector<float> big(32, 0.0f);
    big[0] = 1.0e9f;
    check(!ghostane::quantize_gemma_linear_weight_w4a16(big, {1, 32}, &packed, &scales, &stats, &error) &&
              contains(error, "overflow"),
          "block scale that overflows fp16 is rejected explicitly");
  }
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_w4a16_symmetric_per_block32();
  test_w4a16_edge_cases();
  test_mil_constexpr_blockwise_shift_scale();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
