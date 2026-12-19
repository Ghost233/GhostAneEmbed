#pragma once

// T30b: true private-ANE W8A8 representation for the WeMM trunk.
// Weights are per-output-channel symmetric int8 (shared with T29b
// ane_w8a16); activations are statically calibrated per input feature channel
// (symmetric int8, zero_point=0). Each input channel has its own fp16
// calibration scale:
//   scale_j = fp16(max_abs_j_calibrated * safety_margin / 127)
// Runtime host pre-scales x[t,j] by 1/scale_j; a shared weightless ANE
// activation kernel with unit fp16 scale (1.0) executes native MIL
// quantize(int8)/dequantize(fp16), producing exact integer q = round(x/scale_j);
// the shared ANE kernel outputs integer q, and host post-dequantization rounds
// fp16(q)*fp16(scale_j) back to fp16 before the conv. Conv weights remain the
// T29b per-output-channel int8 quantized weights (unchanged W8A16 weight
// representation; no column scaling that would worsen weight error).
//
// Private ANE compiler boundary measured by T30b probes on this host: a single
// MIL graph combining quantize/dequantize with conv is rejected with
// ANECCompile FAILED / InvalidMILProgram (both before and after conv, with
// constexpr_affine_dequantize or fp16 BLOBFILE weights). A standalone
// quantize/dequantize kernel compiles and evaluates on ANE, and the T29b
// constexpr_affine_dequantize conv kernel compiles and evaluates unchanged.
//
// Hardware capacity: a per-projection activation+conv model pair (192 resident
// models) hit "no ANE resources (underlying=0x5)" at 126 resident private ANE
// programs. W8A8 therefore shares one weightless unit-scale activation kernel
// per unique projection input_features shape (3 shapes for official WeMM-0.9B:
// 1024, 2048, 3584), keeping 96 conv + 3 shared activation = 99 resident
// models while each request still performs 96 activation qdq + 96 conv = 192
// real ANE model evaluations.
//
// Pure C++ (no Core ML / ANE runtime dependency) so activation quantization,
// MIL generation, weight-file reuse and the W8A8 cache blob are unit-testable
// without model weights or private hardware.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "ane_w8a16.h"

namespace ghostane {
namespace ane_w8a8 {

inline constexpr const char *kEffectiveProfile = "ane-w8a8+cpu-fp32";
inline constexpr const char *kWeightPrecision = "int8-per-output-channel-symmetric";
inline constexpr const char *kActivationPrecision =
    "int8-per-input-channel-calibrated-symmetric-shared-unit-qdq-dequantized-to-fp16";
inline constexpr const char *kWeightQuantization =
    "constexpr_affine_dequantize-int8-symmetric-per-output-channel+mil-quantize-dequantize-int8-unit-scale-shared-kernel";
inline constexpr const char *kWeightStorage =
    "int8-qweight+fp16-per-output-channel-scale+int8-zero-point-ane-weight-file-constexpr-affine-dequantize";
inline constexpr const char *kActivationScaleMode = "per-input-channel-static-symmetric-fp16-calibrated";
inline constexpr const char *kActivationScaleFolding =
    "host-prescale-by-inverse-calibrated-scale+host-post-dequant-fp16-scale-before-conv-int8-weights-unchanged";
inline constexpr const char *kCacheRootName = "wemm-ane-w8a8";
inline constexpr const char *kCacheFormatVersion = "wemm-ane-w8a8-repack-v2";
inline constexpr const char *kManifestProfile = "ane-w8a8";
inline constexpr const char *kBlobExtension = ".w8a8";

inline constexpr std::uint32_t kActivationCalibrationFormatVersion = 2;
inline constexpr std::size_t kCacheHeaderBytes = 32;

// Scalar activation quantization parameters for the shared weightless unit-scale
// MIL activation kernel (fp16 scale 1.0, zero_point 0) and the scalar CPU
// reference helpers below. Per-projection calibrated per-channel scales live in
// the generated calibration table and the per-channel helpers.
struct ActivationQuantParams {
  std::uint16_t scale_fp16 = 0;
  std::int8_t zero_point = 0;
};

bool valid_activation_quant_params(const ActivationQuantParams &params, std::string *error = nullptr);

// CPU reference of the MIL scalar activation quantization/dequantization.
std::vector<std::int8_t> quantize_activations(const float *input, std::size_t count,
                                              const ActivationQuantParams &params);
std::vector<float> dequantize_activations(const std::int8_t *input, std::size_t count,
                                          const ActivationQuantParams &params);

// Per-input-channel calibration helpers (W8A8 actual runtime scheme).
// valid: scales.size() == expected_channels, every fp16 scale finite and > 0.
bool valid_channel_activation_scales(const std::vector<std::uint16_t> &scales_fp16,
                                     int expected_channels, std::string *error = nullptr);
// FNV-1a 64-bit over little-endian uint16 fp16 scale bits in input-channel order.
std::uint64_t activation_scale_hash_fnv1a64(const std::vector<std::uint16_t> &scales_fp16);
std::string activation_scale_hash_hex(const std::vector<std::uint16_t> &scales_fp16);

// CPU reference for the actual per-input-channel path: channel j divides by
// fp16(scale_j) (host pre-scale), rounds half-to-even to int8 [-128,127]
// (unit-scale ANE quantize/dequantize), and dequantization multiplies by
// fp16(scale_j). input is row-major [tokens, channels]; output row-major.
std::vector<std::int8_t> quantize_activations_per_input_channel(
    const float *input_row_major, std::size_t tokens, std::size_t channels,
    const std::vector<std::uint16_t> &scales_fp16);
std::vector<float> dequantize_activations_per_input_channel(
    const std::int8_t *input_row_major, std::size_t tokens, std::size_t channels,
    const std::vector<std::uint16_t> &scales_fp16);

// Weightless private-ANE activation kernel MIL:
//   FP32 IOSurface input [1,in,1,seq] -> cast FP16 -> native quantize int8
//   (scalar fp16 scale, int8 zero_point) -> native dequantize FP16 ->
//   cast FP32 output. Shared kernels use scale fp16 1.0 / zero_point 0 with
//   host pre-scaled activations; instance_tag makes MIL text unique per shape.
std::string make_activation_mil_program(int input_features, int sequence_length,
                                        const ActivationQuantParams &params,
                                        const std::string &instance_tag = {});

// T29b affine-dequantized int8-weight conv kernel reused unchanged.
std::string make_conv_mil_program(int input_features, int output_features, int sequence_length,
                                  const ane_w8a16::AneWeightOffsets &offsets);

// Per-kernel persistent W8A8 blob for per-output-channel int8 effective weights:
//   32-byte header: magic "W8A8Q002" (8), u32 input_features, u32
//   output_features, int8 activation_zero_point (0), u8 reserved (0),
//   u16 activation_scale_count (= input_features), u64 activation scale hash
//   (FNV-1a 64-bit over LE u16 fp16 calibration scales), u32 activation
//   calibration format version (2); then int8 qweight [out,in] row-major and
//   fp16 effective weight scales [out] little-endian.
std::size_t cache_blob_bytes(int input_features, int output_features);
std::vector<std::uint8_t> encode_cache_blob(
    const ane_w8a16::QuantizedWeight &effective_weight,
    const std::vector<std::uint16_t> &activation_scales_fp16);
// Decode against the currently embedded expected calibration scale vector:
// dimensions, scale count, zero_point, reserved, format version and scale hash
// must match; qweight and fp16 weight scales are validated and returned.
bool decode_cache_blob(const std::vector<std::uint8_t> &bytes,
                       const std::vector<std::uint16_t> &expected_activation_scales_fp16,
                       ane_w8a16::QuantizedWeight *out, std::string *error = nullptr);

// Content-addressed official calibration table lives in generated
// wemm_w8a8_calibration.h.

}  // namespace ane_w8a8
}  // namespace ghostane
