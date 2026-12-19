#include "ane_w4a16.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace ghostane {
namespace ane_w4a16 {
namespace {

namespace fp16 = ::ghostane::ane_w8a16;

std::size_t checked_elements(int input_features, int output_features) {
  if (input_features <= 0 || output_features <= 0) {
    throw std::invalid_argument("W4A16 requires positive input_features and output_features");
  }
  return static_cast<std::size_t>(input_features) * static_cast<std::size_t>(output_features);
}

int checked_group_size(int input_features, int group_size) {
  if (group_size <= 0 || input_features <= 0 || input_features % group_size != 0) {
    throw std::invalid_argument("W4A16 requires a positive group_size dividing input_features");
  }
  if (input_features % 2 != 0) {
    throw std::invalid_argument("W4A16 packed int4 layout requires even input_features");
  }
  return group_size;
}

void write_u32_le(std::uint8_t *dst, std::uint32_t value) {
  dst[0] = static_cast<std::uint8_t>(value & 0xffu);
  dst[1] = static_cast<std::uint8_t>((value >> 8) & 0xffu);
  dst[2] = static_cast<std::uint8_t>((value >> 16) & 0xffu);
  dst[3] = static_cast<std::uint8_t>((value >> 24) & 0xffu);
}

void write_u64_le(std::uint8_t *dst, std::uint64_t value) {
  for (int i = 0; i < 8; ++i) dst[i] = static_cast<std::uint8_t>((value >> (8 * i)) & 0xffu);
}

std::uint32_t read_u32_le(const std::uint8_t *src) {
  return static_cast<std::uint32_t>(src[0]) | (static_cast<std::uint32_t>(src[1]) << 8) |
         (static_cast<std::uint32_t>(src[2]) << 16) | (static_cast<std::uint32_t>(src[3]) << 24);
}

std::size_t align64(std::size_t value) { return (value + 63u) & ~static_cast<std::size_t>(63u); }

// Blob header types observed in Core ML iOS18 compiled output:
// 1=fp16, 8=packed int4. Both payloads are preceded by a 64-byte header whose
// bytes 16..23 hold the absolute payload offset.
constexpr std::uint32_t kBlobTypeFp16 = 1;
constexpr std::uint32_t kBlobTypeInt4 = 8;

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
  write_u64_le(header + 16, static_cast<std::uint64_t>(payload_offset));
  if (bytes != 0) std::memcpy(file.data() + payload_offset, payload, bytes);
  return static_cast<std::uint64_t>(header_offset);
}

void validate_grouped(const GroupedWeight &weight) {
  const std::size_t elements = checked_elements(weight.input_features, weight.output_features);
  const int group_size = checked_group_size(weight.input_features, weight.group_size);
  const std::size_t packed = elements / 2;
  const std::size_t groups = static_cast<std::size_t>(weight.output_features) *
                            static_cast<std::size_t>(groups_per_row(weight.input_features, group_size));
  if (weight.qweight_packed.size() != packed || weight.scales_fp16.size() != groups) {
    throw std::invalid_argument("W4A16 grouped weight buffers do not match packed [out,in/2] and [out,in/group]");
  }
  for (const std::uint16_t bits : weight.scales_fp16) {
    const float scale = fp16::fp16_bits_to_float(bits);
    if (!std::isfinite(scale) || scale < 0.0f) {
      throw std::invalid_argument("W4A16 grouped weight has a non-finite or negative fp16 scale");
    }
  }
}

}  // namespace

int groups_per_row(int input_features, int group_size) {
  checked_group_size(input_features, group_size);
  return input_features / group_size;
}

std::size_t packed_qweight_bytes(int input_features, int output_features) {
  return checked_elements(input_features, output_features) / 2;
}

std::vector<std::int8_t> unpack_qweight(const GroupedWeight &weight) {
  validate_grouped(weight);
  const std::size_t count = static_cast<std::size_t>(weight.input_features) *
                            static_cast<std::size_t>(weight.output_features);
  std::vector<std::int8_t> result(count, 0);
  for (std::size_t i = 0; i < count; ++i) {
    const std::uint8_t byte = weight.qweight_packed[i / 2];
    const std::uint8_t nibble = (i % 2 == 0) ? static_cast<std::uint8_t>(byte & 0x0fu)
                                             : static_cast<std::uint8_t>((byte >> 4) & 0x0fu);
    result[i] = static_cast<std::int8_t>(nibble >= 8 ? static_cast<int>(nibble) - 16
                                                  : static_cast<int>(nibble));
  }
  return result;
}

GroupedWeight quantize_group_symmetric(const std::vector<float> &weight, int input_features,
                                       int output_features, int group_size) {
  const std::size_t elements = checked_elements(input_features, output_features);
  const int group = checked_group_size(input_features, group_size);
  if (weight.size() != elements) {
    throw std::invalid_argument("W4A16 source weight element count does not match [out, in]");
  }
  const int groups = input_features / group;
  GroupedWeight result;
  result.input_features = input_features;
  result.output_features = output_features;
  result.group_size = group;
  result.qweight_packed.assign(elements / 2, 0);
  result.scales_fp16.assign(static_cast<std::size_t>(output_features) * static_cast<std::size_t>(groups), 0);
  constexpr int kSymmetricMax = 7;
  for (int o = 0; o < output_features; ++o) {
    const std::size_t row = static_cast<std::size_t>(o) * static_cast<std::size_t>(input_features);
    for (int g = 0; g < groups; ++g) {
      const int base = g * group;
      float max_abs = 0.0f;
      for (int j = 0; j < group; ++j) {
        const float value = weight[row + static_cast<std::size_t>(base + j)];
        if (!std::isfinite(value)) {
          throw std::invalid_argument("W4A16 source weight contains a non-finite value");
        }
        max_abs = std::max(max_abs, std::fabs(value));
      }
      const std::uint16_t scale_bits = fp16::float_to_fp16_bits(max_abs / static_cast<float>(kSymmetricMax));
      const float scale = fp16::fp16_bits_to_float(scale_bits);
      if (!std::isfinite(scale)) {
        throw std::invalid_argument("W4A16 per-group scale overflows fp16");
      }
      result.scales_fp16[static_cast<std::size_t>(o) * static_cast<std::size_t>(groups) +
                         static_cast<std::size_t>(g)] = scale_bits;
      if (scale == 0.0f) continue;
      for (int j = 0; j < group; ++j) {
        const std::size_t idx = row + static_cast<std::size_t>(base + j);
        long quantized = std::lrintf(weight[idx] / scale);
        quantized = std::max<long>(-kSymmetricMax, std::min<long>(kSymmetricMax, quantized));
        const std::uint8_t nibble = static_cast<std::uint8_t>(quantized & 0x0f);
        std::uint8_t &packed = result.qweight_packed[idx / 2];
        if (idx % 2 == 0) {
          packed = static_cast<std::uint8_t>((packed & 0xf0u) | nibble);
        } else {
          packed = static_cast<std::uint8_t>((packed & 0x0fu) | (nibble << 4));
        }
      }
    }
  }
  return result;
}

std::vector<std::uint16_t> dequantize_to_fp16_bits(const GroupedWeight &weight) {
  validate_grouped(weight);
  const std::size_t elements = static_cast<std::size_t>(weight.input_features) *
                               static_cast<std::size_t>(weight.output_features);
  const int group = weight.group_size;
  const int groups = weight.input_features / group;
  const std::vector<std::int8_t> unpacked = unpack_qweight(weight);
  std::vector<std::uint16_t> result(elements, 0);
  for (int o = 0; o < weight.output_features; ++o) {
    for (int i = 0; i < weight.input_features; ++i) {
      const std::size_t idx = static_cast<std::size_t>(o) * static_cast<std::size_t>(weight.input_features) +
                              static_cast<std::size_t>(i);
      const std::size_t scale_idx = static_cast<std::size_t>(o) * static_cast<std::size_t>(groups) +
                                    static_cast<std::size_t>(i / group);
      const float scale = fp16::fp16_bits_to_float(weight.scales_fp16[scale_idx]);
      const float value = static_cast<float>(unpacked[idx]) * scale;
      result[idx] = fp16::float_to_fp16_bits(value);
    }
  }
  return result;
}

std::vector<float> dequantize_to_fp32(const GroupedWeight &weight) {
  validate_grouped(weight);
  const std::size_t elements = static_cast<std::size_t>(weight.input_features) *
                               static_cast<std::size_t>(weight.output_features);
  const int group = weight.group_size;
  const int groups = weight.input_features / group;
  const std::vector<std::int8_t> unpacked = unpack_qweight(weight);
  std::vector<float> result(elements, 0.0f);
  for (int o = 0; o < weight.output_features; ++o) {
    for (int i = 0; i < weight.input_features; ++i) {
      const std::size_t idx = static_cast<std::size_t>(o) * static_cast<std::size_t>(weight.input_features) +
                              static_cast<std::size_t>(i);
      const std::size_t scale_idx = static_cast<std::size_t>(o) * static_cast<std::size_t>(groups) +
                                    static_cast<std::size_t>(i / group);
      const float scale = fp16::fp16_bits_to_float(weight.scales_fp16[scale_idx]);
      result[idx] = static_cast<float>(unpacked[idx]) * scale;
    }
  }
  return result;
}

AneWeightFile build_ane_weight_file(const GroupedWeight &weight) {
  validate_grouped(weight);
  const std::size_t packed_bytes = weight.qweight_packed.size();
  const std::size_t scale_bytes = weight.scales_fp16.size() * sizeof(std::uint16_t);
  std::vector<std::uint8_t> scale_payload(scale_bytes);
  for (std::size_t i = 0; i < weight.scales_fp16.size(); ++i) {
    const std::uint16_t bits = weight.scales_fp16[i];
    scale_payload[i * 2] = static_cast<std::uint8_t>(bits & 0xffu);
    scale_payload[i * 2 + 1] = static_cast<std::uint8_t>((bits >> 8) & 0xffu);
  }
  AneWeightFile file;
  file.weight_bin.assign(64, 0);
  write_u32_le(file.weight_bin.data(), 2u);  // two BLOBFILE blobs
  write_u32_le(file.weight_bin.data() + 4, 2u);
  file.offsets.data_blob_offset =
      append_blob(file.weight_bin, weight.qweight_packed.data(), packed_bytes, kBlobTypeInt4);
  file.offsets.scale_blob_offset =
      append_blob(file.weight_bin, scale_payload.data(), scale_payload.size(), kBlobTypeFp16);
  return file;
}

std::string make_mil_program(int input_features, int output_features, int group_size,
                             int sequence_length, const AneWeightOffsets &offsets) {
  if (input_features <= 0 || output_features <= 0 || sequence_length <= 0) {
    throw std::invalid_argument("W4A16 MIL program requires positive features and sequence length");
  }
  const int groups = input_features / checked_group_size(input_features, group_size);
  const std::string in = std::to_string(input_features);
  const std::string out = std::to_string(output_features);
  const std::string grp = std::to_string(groups);
  const std::string seq = std::to_string(sequence_length);
  const std::string doff = std::to_string(offsets.data_blob_offset);
  const std::string soff = std::to_string(offsets.scale_blob_offset);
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
  mil += "        tensor<fp16, [" + out + ", " + in + ", 1, 1]> W = constexpr_blockwise_shift_scale(";
  mil += "data = tensor<int4, [" + out + ", " + in + ", 1, 1]>(BLOBFILE(path = string(\"" + path +
         "\"), offset = uint64(" + doff + "))), ";
  mil += "scale = tensor<fp16, [" + out + ", " + grp + ", 1, 1]>(BLOBFILE(path = string(\"" + path +
         "\"), offset = uint64(" + soff + "))))[name = string(\"W\")];\n";
  mil += "        tensor<fp16, [1, " + out + ", 1, " + seq + "]> y16 = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=W, x=x16)[name=string(\"conv\")];\n";
  mil += "        string to32 = const()[name=string(\"to32\"), val=string(\"fp32\")];\n";
  mil += "        tensor<fp32, [1, " + out + ", 1, " + seq + "]> y = cast(dtype=to32, x=y16)[name=string(\"cast_out\")];\n";
  mil += "    } -> (y);\n";
  mil += "}\n";
  return mil;
}

std::size_t cache_blob_bytes(int input_features, int output_features, int group_size) {
  const std::size_t elements = checked_elements(input_features, output_features);
  const int groups = groups_per_row(input_features, group_size);
  return kCacheHeaderBytes + elements / 2 +
         static_cast<std::size_t>(output_features) * static_cast<std::size_t>(groups) * sizeof(std::uint16_t);
}

std::vector<std::uint8_t> encode_cache_blob(const GroupedWeight &weight) {
  validate_grouped(weight);
  const std::size_t packed_bytes = weight.qweight_packed.size();
  const std::size_t total = cache_blob_bytes(weight.input_features, weight.output_features, weight.group_size);
  std::vector<std::uint8_t> bytes(total, 0);
  const char magic[8] = {'W', '4', 'A', '1', '6', 'Q', '0', '1'};
  std::memcpy(bytes.data(), magic, 8);
  write_u32_le(bytes.data() + 8, static_cast<std::uint32_t>(weight.input_features));
  write_u32_le(bytes.data() + 12, static_cast<std::uint32_t>(weight.output_features));
  write_u32_le(bytes.data() + 16, static_cast<std::uint32_t>(weight.group_size));
  write_u32_le(bytes.data() + 20, 0u);  // reserved
  std::memcpy(bytes.data() + kCacheHeaderBytes, weight.qweight_packed.data(), packed_bytes);
  std::uint8_t *scales = bytes.data() + kCacheHeaderBytes + packed_bytes;
  for (std::size_t i = 0; i < weight.scales_fp16.size(); ++i) {
    const std::uint16_t bits = weight.scales_fp16[i];
    scales[i * 2] = static_cast<std::uint8_t>(bits & 0xffu);
    scales[i * 2 + 1] = static_cast<std::uint8_t>((bits >> 8) & 0xffu);
  }
  return bytes;
}

bool decode_cache_blob(const std::vector<std::uint8_t> &bytes, GroupedWeight *out,
                       std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    return false;
  };
  if (bytes.size() < kCacheHeaderBytes) return fail("W4A16 cache blob is shorter than its 24-byte header");
  const char magic[8] = {'W', '4', 'A', '1', '6', 'Q', '0', '1'};
  if (std::memcmp(bytes.data(), magic, 8) != 0) return fail("W4A16 cache blob magic mismatch");
  const std::uint32_t in = read_u32_le(bytes.data() + 8);
  const std::uint32_t out_features = read_u32_le(bytes.data() + 12);
  const std::uint32_t group_size = read_u32_le(bytes.data() + 16);
  const std::uint32_t reserved = read_u32_le(bytes.data() + 20);
  if (in == 0 || out_features == 0 || in > 0x7fffffffu || out_features > 0x7fffffffu) {
    return fail("W4A16 cache blob has zero or out-of-range dimensions");
  }
  if (group_size == 0 || group_size > in || in % group_size != 0 || in % 2 != 0) {
    return fail("W4A16 cache blob has an invalid group size for declared input_features");
  }
  if (reserved != 0) return fail("W4A16 cache blob reserved header word is non-zero");
  const std::uint64_t expected =
      static_cast<std::uint64_t>(kCacheHeaderBytes) +
      static_cast<std::uint64_t>(in) * out_features / 2ull +
      static_cast<std::uint64_t>(out_features) * (in / group_size) * 2ull;
  if (expected != bytes.size()) {
    return fail("W4A16 cache blob size mismatch for declared [out, in], group size and scale dimensions");
  }
  const std::size_t elements = static_cast<std::size_t>(in) * static_cast<std::size_t>(out_features);
  const std::size_t packed_bytes = elements / 2;
  GroupedWeight decoded;
  decoded.input_features = static_cast<int>(in);
  decoded.output_features = static_cast<int>(out_features);
  decoded.group_size = static_cast<int>(group_size);
  decoded.qweight_packed.resize(packed_bytes);
  std::memcpy(decoded.qweight_packed.data(), bytes.data() + kCacheHeaderBytes, packed_bytes);
  const std::size_t scale_count = static_cast<std::size_t>(out_features) * (in / group_size);
  decoded.scales_fp16.resize(scale_count);
  const std::uint8_t *scales = bytes.data() + kCacheHeaderBytes + packed_bytes;
  for (std::size_t i = 0; i < scale_count; ++i) {
    const std::uint16_t bits =
        static_cast<std::uint16_t>(scales[i * 2]) | (static_cast<std::uint16_t>(scales[i * 2 + 1]) << 8);
    const float scale = fp16::fp16_bits_to_float(bits);
    if (!std::isfinite(scale)) return fail("W4A16 cache blob contains a non-finite fp16 scale");
    if (scale < 0.0f) return fail("W4A16 cache blob contains a negative fp16 scale");
    decoded.scales_fp16[i] = bits;
  }
  if (error != nullptr) error->clear();
  if (out != nullptr) *out = std::move(decoded);
  return true;
}

CompressionStats compression_stats(const GroupedWeight &weight) {
  validate_grouped(weight);
  CompressionStats stats;
  const std::size_t elements = static_cast<std::size_t>(weight.input_features) *
                               static_cast<std::size_t>(weight.output_features);
  stats.elements = elements;
  stats.fp16_weight_bytes = elements * sizeof(std::uint16_t);
  stats.int4_weight_bytes = elements / 2;
  stats.fp16_scale_bytes = weight.scales_fp16.size() * sizeof(std::uint16_t);
  stats.cache_blob_total_bytes = cache_blob_bytes(weight.input_features, weight.output_features, weight.group_size);
  stats.ane_weight_file_bytes = build_ane_weight_file(weight).weight_bin.size();
  stats.weight_bytes_reduction_ratio =
      stats.fp16_weight_bytes == 0
          ? 0.0
          : 1.0 - static_cast<double>(stats.cache_blob_total_bytes) / static_cast<double>(stats.fp16_weight_bytes);
  return stats;
}

}  // namespace ane_w4a16
}  // namespace ghostane
