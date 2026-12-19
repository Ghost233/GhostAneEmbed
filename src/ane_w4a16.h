#pragma once

// T31b: private-ANE W4A16 grouped int4 weight representation for the WeMM trunk.
// Pure C++ (no Core ML / ANE runtime dependency) so quantization, exact
// dequantization, blockwise-shift-scale MIL generation, ANE weight-file layout
// and cache blob serialization are unit-testable without model weights or
// private hardware.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "ane_w8a16.h"

namespace ghostane {
namespace ane_w4a16 {

// Actual precision facts reported by /props, manifests, logs and evidence.
// Storage is compressed 4-bit; arithmetic is FP16 weights after native
// blockwise dequantization and FP16 activations (A16).
inline constexpr const char *kWeightPrecision = "int4-per-output-channel-symmetric";
inline constexpr const char *kActivationPrecision = "fp16";
inline constexpr const char *kWeightStorage =
    "int4-packed-qweight+fp16-per-output-channel-scale-ane-weight-file-blockwise-shift-scale";
inline constexpr const char *kCacheWeightStorage = "int4-packed-qweight+fp16-per-output-channel-scale";
inline constexpr const char *kWeightQuantization =
    "constexpr_blockwise_shift_scale-int4-symmetric-per-output-channel";
inline constexpr const char *kDequantization =
    "mil-constexpr-blockwise-shift-scale(signed-int4-packed,fp16-per-output-channel-scale)->fp16-conv";

inline constexpr int kQuantBits = 4;
inline constexpr int kQuantMin = -8;
inline constexpr int kQuantMax = 7;

// Row-major [output_features, input_features] weights quantized symmetric
// signed int4 q in [-7,7] (representable range [-8,7]) with one fp16 scale per
// contiguous group along the input dimension. The production private-ANE
// kernel uses one group per output channel (group_size=input_features, scale
// shape [out,1,1,1]); the representation also supports smaller groups for
// reproducible quantization studies:
//   scale = fp16(max_abs(group) / 7)   (zero group -> scale 0, q all 0)
//   q     = clamp(round_half_to_even(w / scale), -7, 7)
// Packed qweight stores two adjacent input elements per byte: the even input
// in the low nibble and the odd input in the high nibble, two's complement.
struct GroupedWeight {
  int input_features = 0;
  int output_features = 0;
  int group_size = 0;
  std::vector<std::uint8_t> qweight_packed;  // [out, in/2] packed signed int4
  std::vector<std::uint16_t> scales_fp16;    // [out, in/group] IEEE-754 binary16
};

int groups_per_row(int input_features, int group_size);
std::size_t packed_qweight_bytes(int input_features, int output_features);
// Unpacks packed qweight to row-major signed int8 values in [-8,7].
std::vector<std::int8_t> unpack_qweight(const GroupedWeight &weight);

// Throws std::invalid_argument on dimension mismatch, odd input_features,
// non-divisible/non-positive group size or non-finite source weights.
GroupedWeight quantize_group_symmetric(const std::vector<float> &weight, int input_features,
                                       int output_features, int group_size);

// Dequantization matching scale * (q - 0) from constexpr_blockwise_shift_scale:
// fp16 scale * fp16(q), rounded once to fp16 for the ANE execution view;
// dequantize_to_fp32 returns the widened CPU FP32 dequantized reference values.
std::vector<std::uint16_t> dequantize_to_fp16_bits(const GroupedWeight &weight);
std::vector<float> dequantize_to_fp32(const GroupedWeight &weight);

// ANE weight.bin payload layout for constexpr_blockwise_shift_scale (two blobs
// after the 64-byte outer header, matching Core ML iOS18 compiled output):
//   [64-byte outer header: u32 blob_count=2, u32 format=2]
//   [int4 data header type=8][64B aligned][packed qweight payload]
//   [scale header type=1 fp16][64B aligned][scales payload [out, in/group]]
struct AneWeightOffsets {
  std::uint64_t data_blob_offset = 0;
  std::uint64_t scale_blob_offset = 0;
};

struct AneWeightFile {
  std::vector<std::uint8_t> weight_bin;
  AneWeightOffsets offsets;
};

AneWeightFile build_ane_weight_file(const GroupedWeight &weight);

// MIL program for the private ANE 1x1 convolution: FP32 input -> FP16
// activation (A16); the weight is a compile-time constexpr_blockwise_shift_scale
// over packed signed int4 BLOBFILE data and fp16 per-group BLOBFILE scales;
// then FP16 conv -> FP32.
std::string make_mil_program(int input_features, int output_features, int group_size,
                             int sequence_length, const AneWeightOffsets &offsets);

// Persistent cache blob (.w4a16) for one kernel: 24-byte header
// ("W4A16Q01", u32 input_features, u32 output_features, u32 group_size,
// u32 reserved=0, little-endian) + packed qweight + fp16 scale bits.
constexpr std::size_t kCacheHeaderBytes = 24;
std::size_t cache_blob_bytes(int input_features, int output_features, int group_size);
std::vector<std::uint8_t> encode_cache_blob(const GroupedWeight &weight);
bool decode_cache_blob(const std::vector<std::uint8_t> &bytes, GroupedWeight *out,
                       std::string *error = nullptr);

struct CompressionStats {
  std::size_t elements = 0;
  std::size_t fp16_weight_bytes = 0;       // elements * 2
  std::size_t int4_weight_bytes = 0;       // elements / 2 (packed)
  std::size_t fp16_scale_bytes = 0;        // out * (in/group) * 2
  std::size_t cache_blob_total_bytes = 0;  // header + packed qweight + fp16 scales
  std::size_t ane_weight_file_bytes = 0;   // outer + 2 headers + packed qweight + scales
  double weight_bytes_reduction_ratio = 0.0;  // 1 - cache_blob_total / fp16_weight_bytes
};
CompressionStats compression_stats(const GroupedWeight &weight);

}  // namespace ane_w4a16
}  // namespace ghostane
