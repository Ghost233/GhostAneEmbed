#pragma once

// T29b: private-ANE W8A16 weight representation for the WeMM trunk.
// Pure C++ (no Core ML / ANE runtime dependency) so quantization, exact
// dequantization, MIL generation, ANE weight-file layout and cache blob
// serialization are unit-testable without model weights or private hardware.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ghostane {
namespace ane_w8a16 {

// Actual precision facts reported by /props, manifests, logs and evidence.
inline constexpr const char *kWeightPrecision = "int8-per-output-channel-symmetric";
inline constexpr const char *kActivationPrecision = "fp16";
inline constexpr const char *kWeightStorage =
    "int8-qweight+fp16-per-output-channel-scale+int8-zero-point-ane-weight-file";
inline constexpr const char *kDequantization =
    "mil-constexpr-affine-dequantize(axis=0,fp16-scale,int8-zero-point)->fp16-conv";

inline constexpr int kQuantBits = 8;
inline constexpr int kQuantMin = -127;
inline constexpr int kQuantMax = 127;

// Row-major [output_features, input_features] weights quantized per output
// channel (symmetric signed int8, zero point 0).
struct QuantizedWeight {
  int input_features = 0;
  int output_features = 0;
  std::vector<std::int8_t> qweight;       // [out, in] row-major signed int8
  std::vector<std::uint16_t> scales_fp16; // [out] IEEE-754 binary16 bits
};

// IEEE-754 binary16 bit <-> float helpers (round-to-nearest-even).
float fp16_bits_to_float(std::uint16_t bits);
std::uint16_t float_to_fp16_bits(float value);

// Quantizes each output row independently:
//   scale = fp16(max_abs(row) / 127)   (zero row -> scale 0, q all 0)
//   q     = clamp(round_half_to_even(w / scale), -127, 127)
// Scale is rounded to fp16 before computing q so CPU reference and MIL
// execution use the exact same fp16 scale. Throws std::invalid_argument on
// dimension mismatch, non-positive dimensions or non-finite source weights.
QuantizedWeight quantize_per_output_channel(const std::vector<float> &weight, int input_features,
                                            int output_features);

// Exact dequantization matching the MIL constexpr_affine_dequantize result:
// fp16(q) * fp16(scale), rounded once to fp16. Returned row-major [out, in].
std::vector<std::uint16_t> dequantize_to_fp16_bits(const QuantizedWeight &weight);
// Widened fp32 values of the FP16 dequantized weights (CPU reference view).
std::vector<float> dequantize_to_fp32(const QuantizedWeight &weight);

// ANE weight.bin payload layout used by LinearKernel (single weight file with
// three typed 64-byte blob headers after the 64-byte outer header):
//   [64-byte outer header]
//   [qweight header type=4][offset 64][int8 qweight payload]
//   [scale header   type=1][fp16 scales payload]
//   [zero point header type=4][int8 zero-point payload]
// All payload offsets are 64-byte aligned. BLOBFILE offsets are the absolute
// offsets of the corresponding 64-byte blob headers, matching CoreML's
// weight.bin convention (verified against real quantized models and on the
// private ANE compiler).
struct AneWeightOffsets {
  std::uint64_t qweight_blob_offset = 0;
  std::uint64_t scale_blob_offset = 0;
  std::uint64_t zero_point_blob_offset = 0;
};

struct AneWeightFile {
  std::vector<std::uint8_t> weight_bin;
  AneWeightOffsets offsets;
};

AneWeightFile build_ane_weight_file(const QuantizedWeight &weight);

// MIL program for the private ANE 1x1 convolution: FP32 input -> FP16
// activation (A16); the weight is a compile-time constexpr_affine_dequantize
// over int8 BLOBFILE qweight + fp16 per-output-channel scale + int8 zero
// point decoded natively to FP16 by the ANE compiler; then FP16 conv -> FP32.
std::string make_mil_program(int input_features, int output_features, int sequence_length,
                             const AneWeightOffsets &offsets);

// Persistent cache blob (.w8a16) for one kernel: 16-byte header
// ("W8A16Q01", u32 input_features, u32 output_features, little-endian) +
// int8 qweight [out, in] + fp16 scale bits [out] (little-endian).
std::size_t cache_blob_bytes(int input_features, int output_features);
std::vector<std::uint8_t> encode_cache_blob(const QuantizedWeight &weight);
bool decode_cache_blob(const std::vector<std::uint8_t> &bytes, QuantizedWeight *out,
                       std::string *error = nullptr);

struct CompressionStats {
  std::size_t elements = 0;
  std::size_t fp16_weight_bytes = 0;   // elements * 2 (fp16 weight blob payload)
  std::size_t int8_weight_bytes = 0;   // elements * 1
  std::size_t fp16_scale_bytes = 0;    // output_features * 2
  std::size_t int8_zero_point_bytes = 0;  // output_features * 1
  std::size_t cache_blob_total_bytes = 0; // header + qweight + fp16 scales
  std::size_t ane_weight_file_bytes = 0;  // outer + 3 headers + qweight + scales + zero points
  double weight_bytes_reduction_ratio = 0.0;  // 1 - cache_blob_total / fp16_weight_bytes
};
CompressionStats compression_stats(const QuantizedWeight &weight);

}  // namespace ane_w8a16
}  // namespace ghostane
