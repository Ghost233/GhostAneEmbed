#include "ane_w8a8.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace ghostane {
namespace ane_w8a8 {
namespace {

void write_u16_le(std::uint8_t *dst, std::uint16_t value) {
  dst[0] = static_cast<std::uint8_t>(value & 0xffu);
  dst[1] = static_cast<std::uint8_t>((value >> 8) & 0xffu);
}

std::uint16_t read_u16_le(const std::uint8_t *src) {
  return static_cast<std::uint16_t>(src[0]) | (static_cast<std::uint16_t>(src[1]) << 8);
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

void write_u64_le(std::uint8_t *dst, std::uint64_t value) {
  for (int i = 0; i < 8; ++i) dst[i] = static_cast<std::uint8_t>((value >> (8 * i)) & 0xffu);
}

std::uint64_t read_u64_le(const std::uint8_t *src) {
  std::uint64_t value = 0;
  for (int i = 0; i < 8; ++i) value |= static_cast<std::uint64_t>(src[i]) << (8 * i);
  return value;
}

std::string fp16_scale_literal(std::uint16_t bits) {
  const float value = ane_w8a16::fp16_bits_to_float(bits);
  char buffer[64];
  std::snprintf(buffer, sizeof(buffer), "%.9g", static_cast<double>(value));
  return std::string(buffer);
}

void validate_weight_buffers(const ane_w8a16::QuantizedWeight &weight, bool throw_on_error,
                             std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    if (throw_on_error) throw std::invalid_argument(message);
  };
  if (weight.input_features <= 0 || weight.output_features <= 0) {
    fail("W8A8 requires positive input_features and output_features");
    return;
  }
  const std::size_t elements = static_cast<std::size_t>(weight.input_features) *
                               static_cast<std::size_t>(weight.output_features);
  if (weight.qweight.size() != elements ||
      weight.scales_fp16.size() != static_cast<std::size_t>(weight.output_features)) {
    fail("W8A8 quantized weight buffers do not match [out, in] and [out]");
    return;
  }
  for (const std::uint16_t bits : weight.scales_fp16) {
    const float scale = ane_w8a16::fp16_bits_to_float(bits);
    if (!std::isfinite(scale) || scale < 0.0f) {
      fail("W8A8 quantized weight has a non-finite or negative fp16 scale");
      return;
    }
  }
}

_Float16 fp16_from_bits(std::uint16_t bits) {
  _Float16 half = 0.0f;
  std::memcpy(&half, &bits, sizeof(half));
  return half;
}

}  // namespace

bool valid_activation_quant_params(const ActivationQuantParams &params, std::string *error) {
  const float scale = ane_w8a16::fp16_bits_to_float(params.scale_fp16);
  if (!std::isfinite(scale) || scale <= 0.0f) {
    if (error != nullptr) *error = "W8A8 activation scale must be a finite positive fp16 value";
    return false;
  }
  if (params.zero_point != 0) {
    if (error != nullptr) *error = "W8A8 symmetric activation quantization requires zero_point == 0";
    return false;
  }
  if (error != nullptr) error->clear();
  return true;
}

std::vector<std::int8_t> quantize_activations(const float *input, std::size_t count,
                                              const ActivationQuantParams &params) {
  std::string error;
  if (!valid_activation_quant_params(params, &error)) throw std::invalid_argument(error);
  if (count != 0 && input == nullptr) throw std::invalid_argument("W8A8 activation quantize input is null");
  std::vector<std::int8_t> quantized(count, 0);
  const _Float16 scale = fp16_from_bits(params.scale_fp16);
  for (std::size_t i = 0; i < count; ++i) {
    if (!std::isfinite(input[i])) throw std::invalid_argument("W8A8 activation input contains a non-finite value");
    const _Float16 x = static_cast<_Float16>(input[i]);
    const float ratio = static_cast<float>(x / scale);
    long q = 0;
    if (std::isnan(ratio)) {
      q = 0;
    } else if (ratio >= 127.5f) {
      q = 127;
    } else if (ratio <= -128.5f) {
      q = -128;
    } else {
      q = std::lrintf(ratio);
      q = std::max<long>(-128, std::min<long>(127, q));
    }
    quantized[i] = static_cast<std::int8_t>(q + params.zero_point);
  }
  return quantized;
}

std::vector<float> dequantize_activations(const std::int8_t *input, std::size_t count,
                                          const ActivationQuantParams &params) {
  std::string error;
  if (!valid_activation_quant_params(params, &error)) throw std::invalid_argument(error);
  if (count != 0 && input == nullptr) throw std::invalid_argument("W8A8 activation dequantize input is null");
  std::vector<float> out(count, 0.0f);
  const _Float16 scale = fp16_from_bits(params.scale_fp16);
  for (std::size_t i = 0; i < count; ++i) {
    const _Float16 q = static_cast<_Float16>(static_cast<float>(input[i]));
    out[i] = static_cast<float>(q * scale);
  }
  return out;
}

bool valid_channel_activation_scales(const std::vector<std::uint16_t> &scales_fp16,
                                     int expected_channels, std::string *error) {
  if (expected_channels <= 0 || scales_fp16.size() != static_cast<std::size_t>(expected_channels)) {
    if (error != nullptr) {
      *error = "W8A8 per-input-channel activation scales require exactly input_features finite positive fp16 values";
    }
    return false;
  }
  for (std::size_t j = 0; j < scales_fp16.size(); ++j) {
    const float scale = ane_w8a16::fp16_bits_to_float(scales_fp16[j]);
    if (!std::isfinite(scale) || scale <= 0.0f) {
      if (error != nullptr) {
        *error = "W8A8 activation scale channel " + std::to_string(j) +
                 " must be a finite positive fp16 value";
      }
      return false;
    }
  }
  if (error != nullptr) error->clear();
  return true;
}

std::uint64_t activation_scale_hash_fnv1a64(const std::vector<std::uint16_t> &scales_fp16) {
  std::uint64_t value = 0xCBF29CE484222325ULL;
  for (const std::uint16_t bits : scales_fp16) {
    for (int byte_index = 0; byte_index < 2; ++byte_index) {
      const std::uint8_t byte = static_cast<std::uint8_t>((bits >> (8 * byte_index)) & 0xffu);
      value ^= static_cast<std::uint64_t>(byte);
      value *= 0x100000001B3ULL;
    }
  }
  return value;
}

std::string activation_scale_hash_hex(const std::vector<std::uint16_t> &scales_fp16) {
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "0x%016llx",
                static_cast<unsigned long long>(activation_scale_hash_fnv1a64(scales_fp16)));
  return std::string(buffer);
}

std::vector<std::int8_t> quantize_activations_per_input_channel(
    const float *input_row_major, std::size_t tokens, std::size_t channels,
    const std::vector<std::uint16_t> &scales_fp16) {
  std::string error;
  if (!valid_channel_activation_scales(scales_fp16, static_cast<int>(channels), &error)) {
    throw std::invalid_argument(error);
  }
  const std::size_t count = tokens * channels;
  if (count != 0 && input_row_major == nullptr) {
    throw std::invalid_argument("W8A8 per-channel activation quantize input is null");
  }
  std::vector<std::int8_t> quantized(count, 0);
  for (std::size_t t = 0; t < tokens; ++t) {
    for (std::size_t j = 0; j < channels; ++j) {
      const float x = input_row_major[t * channels + j];
      if (!std::isfinite(x)) throw std::invalid_argument("W8A8 activation input contains a non-finite value");
      const _Float16 xh = static_cast<_Float16>(x);
      const _Float16 sh = fp16_from_bits(scales_fp16[j]);
      const float ratio = static_cast<float>(xh / sh);
      long q = 0;
      if (std::isnan(ratio)) {
        q = 0;
      } else if (ratio >= 127.5f) {
        q = 127;
      } else if (ratio <= -128.5f) {
        q = -128;
      } else {
        q = std::lrintf(ratio);
        q = std::max<long>(-128, std::min<long>(127, q));
      }
      quantized[t * channels + j] = static_cast<std::int8_t>(q);
    }
  }
  return quantized;
}

std::vector<float> dequantize_activations_per_input_channel(
    const std::int8_t *input_row_major, std::size_t tokens, std::size_t channels,
    const std::vector<std::uint16_t> &scales_fp16) {
  std::string error;
  if (!valid_channel_activation_scales(scales_fp16, static_cast<int>(channels), &error)) {
    throw std::invalid_argument(error);
  }
  const std::size_t count = tokens * channels;
  if (count != 0 && input_row_major == nullptr) {
    throw std::invalid_argument("W8A8 per-channel activation dequantize input is null");
  }
  std::vector<float> out(count, 0.0f);
  for (std::size_t t = 0; t < tokens; ++t) {
    for (std::size_t j = 0; j < channels; ++j) {
      const _Float16 q = static_cast<_Float16>(static_cast<float>(input_row_major[t * channels + j]));
      const _Float16 scale = fp16_from_bits(scales_fp16[j]);
      out[t * channels + j] = static_cast<float>(q * scale);
    }
  }
  return out;
}

std::string make_activation_mil_program(int input_features, int sequence_length,
                                        const ActivationQuantParams &params,
                                        const std::string &instance_tag) {
  if (input_features <= 0 || sequence_length <= 0) {
    throw std::invalid_argument("W8A8 activation MIL program requires positive input_features and sequence_length");
  }
  std::string error;
  if (!valid_activation_quant_params(params, &error)) throw std::invalid_argument(error);
  const std::string in = std::to_string(input_features);
  const std::string seq = std::to_string(sequence_length);
  std::string suffix;
  if (!instance_tag.empty()) {
    suffix = "_";
    for (const char c : instance_tag) {
      const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                      (c >= '0' && c <= '9') || c == '_';
      suffix.push_back(ok ? c : '_');
    }
  }
  const std::string quant_name = "\"quant_act" + suffix + "\"";
  const std::string dequant_name = "\"dequant_act" + suffix + "\"";
  const std::string cast_in_name = "\"cast_in" + suffix + "\"";
  const std::string cast_out_name = "\"cast_out" + suffix + "\"";
  std::string mil;
  mil += "program(1.3)\n";
  mil += "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
         "{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
         "{\"coremltools-version\", \"9.0\"}})]\n";
  mil += "{\n";
  mil += "    func main<ios18>(tensor<fp32, [1, " + in + ", 1, " + seq + "]> x) {\n";
  mil += "        string to16 = const()[name=string(\"to16\"), val=string(\"fp16\")];\n";
  mil += "        tensor<fp16, [1, " + in + ", 1, " + seq + "]> x16 = cast(dtype=to16, x=x)[name=string(" + cast_in_name + ")];\n";
  mil += "        string qdt = const()[name=string(\"qdt\"), val=string(\"int8\")];\n";
  mil += "        tensor<fp16, []> aqs = const()[name=string(\"aqs\"), val=tensor<fp16, []>(" +
         fp16_scale_literal(params.scale_fp16) + ")];\n";
  mil += "        tensor<int8, []> azp = const()[name=string(\"azp\"), val=tensor<int8, []>(" +
         std::to_string(static_cast<int>(params.zero_point)) + ")];\n";
  mil += "        tensor<int8, [1, " + in + ", 1, " + seq +
         "]> xq = quantize(input=x16, zero_point=azp, scale=aqs, output_dtype=qdt)[name=string(" + quant_name + ")];\n";
  mil += "        tensor<fp16, [1, " + in + ", 1, " + seq +
         "]> xdq = dequantize(input=xq, zero_point=azp, scale=aqs)[name=string(" + dequant_name + ")];\n";
  mil += "        string to32 = const()[name=string(\"to32\"), val=string(\"fp32\")];\n";
  mil += "        tensor<fp32, [1, " + in + ", 1, " + seq +
         "]> y = cast(dtype=to32, x=xdq)[name=string(" + cast_out_name + ")];\n";
  mil += "    } -> (y);\n";
  mil += "}\n";
  return mil;
}

std::string make_conv_mil_program(int input_features, int output_features, int sequence_length,
                                  const ane_w8a16::AneWeightOffsets &offsets) {
  return ane_w8a16::make_mil_program(input_features, output_features, sequence_length, offsets);
}

std::size_t cache_blob_bytes(int input_features, int output_features) {
  if (input_features <= 0 || output_features <= 0) {
    throw std::invalid_argument("W8A8 cache blob requires positive input_features and output_features");
  }
  return kCacheHeaderBytes + static_cast<std::size_t>(input_features) *
                                static_cast<std::size_t>(output_features) +
         static_cast<std::size_t>(output_features) * sizeof(std::uint16_t);
}

std::vector<std::uint8_t> encode_cache_blob(
    const ane_w8a16::QuantizedWeight &effective_weight,
    const std::vector<std::uint16_t> &activation_scales_fp16) {
  validate_weight_buffers(effective_weight, true, nullptr);
  std::string error;
  if (!valid_channel_activation_scales(activation_scales_fp16, effective_weight.input_features, &error)) {
    throw std::invalid_argument(error);
  }
  if (effective_weight.input_features > 0xffff) {
    throw std::invalid_argument("W8A8 cache blob input_features exceeds u16 scale count");
  }
  const std::size_t elements = static_cast<std::size_t>(effective_weight.input_features) *
                               static_cast<std::size_t>(effective_weight.output_features);
  const std::size_t total = cache_blob_bytes(effective_weight.input_features, effective_weight.output_features);
  std::vector<std::uint8_t> bytes(total, 0);
  const char magic[8] = {'W', '8', 'A', '8', 'Q', '0', '0', '2'};
  std::memcpy(bytes.data(), magic, 8);
  write_u32_le(bytes.data() + 8, static_cast<std::uint32_t>(effective_weight.input_features));
  write_u32_le(bytes.data() + 12, static_cast<std::uint32_t>(effective_weight.output_features));
  bytes[16] = 0;  // activation zero_point == 0
  bytes[17] = 0;  // reserved
  write_u16_le(bytes.data() + 18, static_cast<std::uint16_t>(activation_scales_fp16.size()));
  write_u64_le(bytes.data() + 20, activation_scale_hash_fnv1a64(activation_scales_fp16));
  write_u32_le(bytes.data() + 28, kActivationCalibrationFormatVersion);
  std::memcpy(bytes.data() + kCacheHeaderBytes, effective_weight.qweight.data(), elements);
  std::uint8_t *scales = bytes.data() + kCacheHeaderBytes + elements;
  for (int o = 0; o < effective_weight.output_features; ++o) {
    write_u16_le(scales + static_cast<std::size_t>(o) * 2,
                 effective_weight.scales_fp16[static_cast<std::size_t>(o)]);
  }
  return bytes;
}

bool decode_cache_blob(const std::vector<std::uint8_t> &bytes,
                       const std::vector<std::uint16_t> &expected_activation_scales_fp16,
                       ane_w8a16::QuantizedWeight *out, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    return false;
  };
  if (bytes.size() < kCacheHeaderBytes) return fail("W8A8 cache blob is shorter than its 32-byte header");
  const char magic[8] = {'W', '8', 'A', '8', 'Q', '0', '0', '2'};
  if (std::memcmp(bytes.data(), magic, 8) != 0) return fail("W8A8 cache blob magic mismatch");
  const std::uint32_t in = read_u32_le(bytes.data() + 8);
  const std::uint32_t out_features = read_u32_le(bytes.data() + 12);
  if (in == 0 || out_features == 0 || in > 0x7fffffffu || out_features > 0x7fffffffu) {
    return fail("W8A8 cache blob has zero or out-of-range dimensions");
  }
  if (bytes[16] != 0) return fail("W8A8 cache blob activation zero_point must be zero");
  if (bytes[17] != 0) return fail("W8A8 cache blob header reserved byte must be zero");
  const std::uint16_t scale_count = read_u16_le(bytes.data() + 18);
  if (scale_count != in) return fail("W8A8 cache blob activation scale count does not match input_features");
  if (read_u32_le(bytes.data() + 28) != kActivationCalibrationFormatVersion) {
    return fail("W8A8 cache blob has an unsupported activation calibration format version");
  }
  std::string scale_error;
  if (!valid_channel_activation_scales(expected_activation_scales_fp16, static_cast<int>(in), &scale_error)) {
    return fail("W8A8 cache blob expected calibration scales invalid: " + scale_error);
  }
  if (read_u64_le(bytes.data() + 20) != activation_scale_hash_fnv1a64(expected_activation_scales_fp16)) {
    return fail("W8A8 cache blob activation scale hash mismatch against embedded calibration");
  }
  const std::uint64_t expected = static_cast<std::uint64_t>(kCacheHeaderBytes) +
                                 static_cast<std::uint64_t>(in) * out_features +
                                 static_cast<std::uint64_t>(out_features) * 2ull;
  if (expected != bytes.size()) {
    return fail("W8A8 cache blob size mismatch for declared [out, in], activation header and weight scale dimensions");
  }
  const std::size_t elements = static_cast<std::size_t>(in) * static_cast<std::size_t>(out_features);
  ane_w8a16::QuantizedWeight decoded;
  decoded.input_features = static_cast<int>(in);
  decoded.output_features = static_cast<int>(out_features);
  decoded.qweight.resize(elements);
  std::memcpy(decoded.qweight.data(), bytes.data() + kCacheHeaderBytes, elements);
  decoded.scales_fp16.resize(out_features);
  const std::uint8_t *scales = bytes.data() + kCacheHeaderBytes + elements;
  for (std::size_t o = 0; o < out_features; ++o) {
    const std::uint16_t bits = read_u16_le(scales + o * 2);
    const float scale = ane_w8a16::fp16_bits_to_float(bits);
    if (!std::isfinite(scale)) return fail("W8A8 cache blob contains a non-finite fp16 weight scale");
    if (scale < 0.0f) return fail("W8A8 cache blob contains a negative fp16 weight scale");
    decoded.scales_fp16[o] = bits;
  }
  if (error != nullptr) error->clear();
  if (out != nullptr) *out = std::move(decoded);
  return true;
}

}  // namespace ane_w8a8
}  // namespace ghostane
