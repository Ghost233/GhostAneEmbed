#include "ane_w8a16.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace ghostane {
namespace ane_w8a16 {
namespace {

std::size_t checked_elements(int input_features, int output_features) {
  if (input_features <= 0 || output_features <= 0) {
    throw std::invalid_argument("W8A16 requires positive input_features and output_features");
  }
  return static_cast<std::size_t>(input_features) * static_cast<std::size_t>(output_features);
}

void write_u32_le(std::uint8_t *dst, std::uint32_t value) {
  dst[0] = static_cast<std::uint8_t>(value & 0xffu);
  dst[1] = static_cast<std::uint8_t>((value >> 8) & 0xffu);
  dst[2] = static_cast<std::uint8_t>((value >> 16) & 0xffu);
  dst[3] = static_cast<std::uint8_t>((value >> 24) & 0xffu);
}

std::uint32_t read_u32_le(const std::uint8_t *src) {
  return static_cast<std::uint32_t>(src[0]) | (static_cast<std::uint32_t>(src[1]) << 8) |
         (static_cast<std::uint32_t>(src[2]) << 16) | (static_cast<std::uint32_t>(src[3]) << 24);
}

std::size_t align64(std::size_t value) { return (value + 63u) & ~static_cast<std::size_t>(63u); }

// Types empirically verified against the private ANE compiler and real
// CoreML weight.bin blobs: 1=fp16, 2=fp32, 4=int8.
constexpr std::uint32_t kBlobTypeFp16 = 1;
constexpr std::uint32_t kBlobTypeInt8 = 4;

std::uint64_t append_blob(std::vector<std::uint8_t> &file, const void *payload, std::size_t bytes,
                          std::uint32_t type) {
  const std::size_t header_offset = align64(file.size());
  file.resize(header_offset, 0);
  const std::size_t payload_offset = header_offset + 64;
  file.resize(payload_offset + bytes, 0);
  std::uint8_t *header = file.data() + header_offset;
  header[0] = 0xEF;
  header[1] = 0xBE;
  header[2] = 0xAD;
  header[3] = 0xDE;
  write_u32_le(header + 4, type);
  write_u32_le(header + 8, static_cast<std::uint32_t>(bytes));
  write_u32_le(header + 16, static_cast<std::uint32_t>(payload_offset));
  if (bytes != 0) std::memcpy(file.data() + payload_offset, payload, bytes);
  return static_cast<std::uint64_t>(header_offset);
}

void validate_quantized(const QuantizedWeight &weight) {
  const std::size_t elements = checked_elements(weight.input_features, weight.output_features);
  if (weight.qweight.size() != elements ||
      weight.scales_fp16.size() != static_cast<std::size_t>(weight.output_features)) {
    throw std::invalid_argument("W8A16 quantized weight buffers do not match [out, in] and [out]");
  }
  for (const std::uint16_t bits : weight.scales_fp16) {
    const float scale = fp16_bits_to_float(bits);
    if (!std::isfinite(scale) || scale < 0.0f) {
      throw std::invalid_argument("W8A16 quantized weight has a non-finite or negative fp16 scale");
    }
  }
}

}  // namespace

float fp16_bits_to_float(std::uint16_t bits) {
  _Float16 half = 0.0f;
  std::memcpy(&half, &bits, sizeof(bits));
  return static_cast<float>(half);
}

std::uint16_t float_to_fp16_bits(float value) {
  const _Float16 half = static_cast<_Float16>(value);
  std::uint16_t bits = 0;
  std::memcpy(&bits, &half, sizeof(bits));
  return bits;
}

QuantizedWeight quantize_per_output_channel(const std::vector<float> &weight, int input_features,
                                            int output_features) {
  const std::size_t elements = checked_elements(input_features, output_features);
  if (weight.size() != elements) {
    throw std::invalid_argument("W8A16 source weight element count does not match [out, in]");
  }
  QuantizedWeight result;
  result.input_features = input_features;
  result.output_features = output_features;
  result.qweight.assign(elements, 0);
  result.scales_fp16.assign(static_cast<std::size_t>(output_features), 0);
  for (int o = 0; o < output_features; ++o) {
    const std::size_t row = static_cast<std::size_t>(o) * static_cast<std::size_t>(input_features);
    float max_abs = 0.0f;
    for (int i = 0; i < input_features; ++i) {
      const float value = weight[row + static_cast<std::size_t>(i)];
      if (!std::isfinite(value)) {
        throw std::invalid_argument("W8A16 source weight contains a non-finite value");
      }
      max_abs = std::max(max_abs, std::fabs(value));
    }
    const std::uint16_t scale_bits = float_to_fp16_bits(max_abs / 127.0f);
    const float scale = fp16_bits_to_float(scale_bits);
    if (!std::isfinite(scale)) {
      throw std::invalid_argument("W8A16 per-output-channel scale overflows fp16");
    }
    result.scales_fp16[static_cast<std::size_t>(o)] = scale_bits;
    if (scale == 0.0f) continue;
    for (int i = 0; i < input_features; ++i) {
      const std::size_t idx = row + static_cast<std::size_t>(i);
      const float ratio = weight[idx] / scale;
      long quantized = std::lrintf(ratio);
      quantized = std::max<long>(kQuantMin, std::min<long>(kQuantMax, quantized));
      result.qweight[idx] = static_cast<std::int8_t>(quantized);
    }
  }
  return result;
}

std::vector<std::uint16_t> dequantize_to_fp16_bits(const QuantizedWeight &weight) {
  validate_quantized(weight);
  const std::size_t elements = static_cast<std::size_t>(weight.input_features) *
                               static_cast<std::size_t>(weight.output_features);
  std::vector<std::uint16_t> result(elements, 0);
  for (int o = 0; o < weight.output_features; ++o) {
    const float scale = fp16_bits_to_float(weight.scales_fp16[static_cast<std::size_t>(o)]);
    const std::size_t row = static_cast<std::size_t>(o) * static_cast<std::size_t>(weight.input_features);
    for (int i = 0; i < weight.input_features; ++i) {
      const std::size_t idx = row + static_cast<std::size_t>(i);
      const float value = static_cast<float>(weight.qweight[idx]) * scale;
      result[idx] = float_to_fp16_bits(value);
    }
  }
  return result;
}

std::vector<float> dequantize_to_fp32(const QuantizedWeight &weight) {
  const std::vector<std::uint16_t> bits = dequantize_to_fp16_bits(weight);
  std::vector<float> result(bits.size());
  for (std::size_t i = 0; i < bits.size(); ++i) result[i] = fp16_bits_to_float(bits[i]);
  return result;
}

AneWeightFile build_ane_weight_file(const QuantizedWeight &weight) {
  validate_quantized(weight);
  const std::size_t elements = static_cast<std::size_t>(weight.input_features) *
                               static_cast<std::size_t>(weight.output_features);
  const std::size_t scale_bytes = static_cast<std::size_t>(weight.output_features) * sizeof(std::uint16_t);
  const std::size_t zero_bytes = static_cast<std::size_t>(weight.output_features);

  std::vector<std::uint8_t> scale_payload(scale_bytes);
  for (int o = 0; o < weight.output_features; ++o) {
    const std::uint16_t bits = weight.scales_fp16[static_cast<std::size_t>(o)];
    scale_payload[static_cast<std::size_t>(o) * 2] = static_cast<std::uint8_t>(bits & 0xffu);
    scale_payload[static_cast<std::size_t>(o) * 2 + 1] = static_cast<std::uint8_t>((bits >> 8) & 0xffu);
  }
  const std::vector<std::uint8_t> zero_payload(zero_bytes, 0);

  AneWeightFile file;
  file.weight_bin.assign(64, 0);
  file.weight_bin[0] = 0x01;
  file.weight_bin[4] = 0x02;
  file.offsets.qweight_blob_offset =
      append_blob(file.weight_bin, weight.qweight.data(), elements, kBlobTypeInt8);
  file.offsets.scale_blob_offset =
      append_blob(file.weight_bin, scale_payload.data(), scale_payload.size(), kBlobTypeFp16);
  file.offsets.zero_point_blob_offset =
      append_blob(file.weight_bin, zero_payload.data(), zero_payload.size(), kBlobTypeInt8);
  return file;
}

std::string make_mil_program(int input_features, int output_features, int sequence_length,
                             const AneWeightOffsets &offsets) {
  if (input_features <= 0 || output_features <= 0 || sequence_length <= 0) {
    throw std::invalid_argument("W8A16 MIL program requires positive features and sequence length");
  }
  const std::string in = std::to_string(input_features);
  const std::string out = std::to_string(output_features);
  const std::string seq = std::to_string(sequence_length);
  const std::string qoff = std::to_string(offsets.qweight_blob_offset);
  const std::string soff = std::to_string(offsets.scale_blob_offset);
  const std::string zoff = std::to_string(offsets.zero_point_blob_offset);
  const std::string path = "@model_path/weights/weight.bin";
  std::string mil;
  mil += "program(1.3)\n";
  mil += "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
         "{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
         "{\"coremltools-version\", \"9.0\"}})]\n";
  mil += "{\n";
  mil += "    func main<ios18>(tensor<fp32, [1, " + in + ", 1, " + seq + "]> x) {\n";
  mil += "        string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n";
  mil += "        tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1, 1])];\n";
  mil += "        tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0, 0, 0, 0])];\n";
  mil += "        tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1, 1])];\n";
  mil += "        int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n";
  mil += "        string to16 = const()[name=string(\"to16\"), val=string(\"fp16\")];\n";
  mil += "        tensor<fp16, [1, " + in + ", 1, " + seq + "]> x16 = cast(dtype=to16, x=x)[name=string(\"cast_in\")];\n";
  mil += "        tensor<fp16, [" + out + ", " + in + ", 1, 1]> W = constexpr_affine_dequantize()[axis=tensor<int32, []>(0), "
         "name=tensor<string, []>(\"W\"), quantized_data=tensor<int8, [" + out + ", " + in + ", 1, 1]>(BLOBFILE(path=tensor<string, []>(\"" + path + "\"), offset=tensor<uint64, []>(" + qoff + "))), "
         "scale=tensor<fp16, [" + out + "]>(BLOBFILE(path=tensor<string, []>(\"" + path + "\"), offset=tensor<uint64, []>(" + soff + "))), "
         "zero_point=tensor<int8, [" + out + "]>(BLOBFILE(path=tensor<string, []>(\"" + path + "\"), offset=tensor<uint64, []>(" + zoff + ")))];\n";
  mil += "        tensor<fp16, [1, " + out + ", 1, " + seq + "]> y16 = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=W, x=x16)[name=string(\"conv\")];\n";
  mil += "        string to32 = const()[name=string(\"to32\"), val=string(\"fp32\")];\n";
  mil += "        tensor<fp32, [1, " + out + ", 1, " + seq + "]> y = cast(dtype=to32, x=y16)[name=string(\"cast_out\")];\n";
  mil += "    } -> (y);\n";
  mil += "}\n";
  return mil;
}

std::size_t cache_blob_bytes(int input_features, int output_features) {
  const std::size_t elements = checked_elements(input_features, output_features);
  return 16 + elements + static_cast<std::size_t>(output_features) * sizeof(std::uint16_t);
}

std::vector<std::uint8_t> encode_cache_blob(const QuantizedWeight &weight) {
  validate_quantized(weight);
  const std::size_t elements = static_cast<std::size_t>(weight.input_features) *
                               static_cast<std::size_t>(weight.output_features);
  const std::size_t total = cache_blob_bytes(weight.input_features, weight.output_features);
  std::vector<std::uint8_t> bytes(total, 0);
  const char magic[8] = {'W', '8', 'A', '1', '6', 'Q', '0', '1'};
  std::memcpy(bytes.data(), magic, 8);
  write_u32_le(bytes.data() + 8, static_cast<std::uint32_t>(weight.input_features));
  write_u32_le(bytes.data() + 12, static_cast<std::uint32_t>(weight.output_features));
  std::memcpy(bytes.data() + 16, weight.qweight.data(), elements);
  std::uint8_t *scales = bytes.data() + 16 + elements;
  for (int o = 0; o < weight.output_features; ++o) {
    const std::uint16_t bits = weight.scales_fp16[static_cast<std::size_t>(o)];
    scales[static_cast<std::size_t>(o) * 2] = static_cast<std::uint8_t>(bits & 0xffu);
    scales[static_cast<std::size_t>(o) * 2 + 1] = static_cast<std::uint8_t>((bits >> 8) & 0xffu);
  }
  return bytes;
}

bool decode_cache_blob(const std::vector<std::uint8_t> &bytes, QuantizedWeight *out,
                       std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    return false;
  };
  if (bytes.size() < 16) return fail("W8A16 cache blob is shorter than its 16-byte header");
  const char magic[8] = {'W', '8', 'A', '1', '6', 'Q', '0', '1'};
  if (std::memcmp(bytes.data(), magic, 8) != 0) return fail("W8A16 cache blob magic mismatch");
  const std::uint32_t in = read_u32_le(bytes.data() + 8);
  const std::uint32_t out_features = read_u32_le(bytes.data() + 12);
  if (in == 0 || out_features == 0 || in > 0x7fffffffu || out_features > 0x7fffffffu) {
    return fail("W8A16 cache blob has zero or out-of-range dimensions");
  }
  const std::uint64_t expected = 16ull + static_cast<std::uint64_t>(in) * out_features +
                                 static_cast<std::uint64_t>(out_features) * 2ull;
  if (expected != bytes.size()) {
    return fail("W8A16 cache blob size mismatch for declared [out, in] and scale dimensions");
  }
  const std::size_t elements = static_cast<std::size_t>(in) * static_cast<std::size_t>(out_features);
  QuantizedWeight decoded;
  decoded.input_features = static_cast<int>(in);
  decoded.output_features = static_cast<int>(out_features);
  decoded.qweight.resize(elements);
  std::memcpy(decoded.qweight.data(), bytes.data() + 16, elements);
  decoded.scales_fp16.resize(out_features);
  const std::uint8_t *scales = bytes.data() + 16 + elements;
  for (std::size_t o = 0; o < out_features; ++o) {
    const std::uint16_t bits =
        static_cast<std::uint16_t>(scales[o * 2]) | (static_cast<std::uint16_t>(scales[o * 2 + 1]) << 8);
    const float scale = fp16_bits_to_float(bits);
    if (!std::isfinite(scale)) return fail("W8A16 cache blob contains a non-finite fp16 scale");
    if (scale < 0.0f) return fail("W8A16 cache blob contains a negative fp16 scale");
    decoded.scales_fp16[o] = bits;
  }
  if (error != nullptr) error->clear();
  if (out != nullptr) *out = std::move(decoded);
  return true;
}

CompressionStats compression_stats(const QuantizedWeight &weight) {
  validate_quantized(weight);
  CompressionStats stats;
  stats.elements = static_cast<std::size_t>(weight.input_features) *
                   static_cast<std::size_t>(weight.output_features);
  stats.fp16_weight_bytes = stats.elements * sizeof(std::uint16_t);
  stats.int8_weight_bytes = stats.elements;
  stats.fp16_scale_bytes = static_cast<std::size_t>(weight.output_features) * sizeof(std::uint16_t);
  stats.int8_zero_point_bytes = static_cast<std::size_t>(weight.output_features);
  stats.cache_blob_total_bytes = cache_blob_bytes(weight.input_features, weight.output_features);
  stats.ane_weight_file_bytes = build_ane_weight_file(weight).weight_bin.size();
  stats.weight_bytes_reduction_ratio =
      stats.fp16_weight_bytes == 0
          ? 0.0
          : 1.0 - static_cast<double>(stats.cache_blob_total_bytes) / static_cast<double>(stats.fp16_weight_bytes);
  return stats;
}

}  // namespace ane_w8a16
}  // namespace ghostane
