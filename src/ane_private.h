#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "ane_w8a8.h"
#include "ane_w4a16.h"
#include "ane_w8a16.h"

namespace ghostane {
namespace ane_private {

// Thrown when the private AppleNeuralEngine backend is unavailable or an ANE
// operation fails. `stage` identifies the exact failure point so diagnostics
// never collapse into a generic crash: dlopen, resolve_classes,
// resolve_selectors, connection, descriptor, compile, load, io_surface,
// evaluate, unload, objc_exception.
class AneBackendError : public std::runtime_error {
 public:
  AneBackendError(const std::string &stage, const std::string &detail);
  const std::string &stage() const { return stage_; }

 private:
  std::string stage_;
};

struct DeviceInfo {
  bool queried = false;
  bool has_ane = false;
  unsigned long num_anes = 0;
  unsigned long num_ane_cores = 0;
  std::string architecture_type;
  std::string product_name;
  std::string error;
};

struct RuntimeProbe {
  bool available = false;
  std::string stage;   // empty when available
  std::string detail;  // human-readable diagnostic when unavailable
  std::string library_path;
  bool shared_connection = false;
  std::vector<std::string> resolved_classes;
  DeviceInfo device;
};

// Returns GHOSTANE_ANE_LIBRARY_PATH when set, otherwise the system framework path.
std::string default_library_path();

// Dynamically loads AppleNeuralEngine.framework with RTLD_LOCAL and probes the
// required private classes/selectors and _ANEClient shared connection. Never
// throws for an unavailable backend; callers get an explicit stage/detail.
RuntimeProbe probe_runtime(const std::string &library_path_override = {});

// The ANE IOSurface/MIL schedule pads the spatial dimension to a multiple of 16.
int padded_spatial(int sequence_length);

struct KernelTimings {
  int input_features = 0;
  int output_features = 0;
  int sequence_length = 0;
  int padded_spatial = 0;
  int eval_samples = 0;
  double compile_ms = 0.0;
  double load_ms = 0.0;
  double first_eval_ms = 0.0;
  double eval_min_ms = 0.0;
  double eval_median_ms = 0.0;
  double eval_p95_ms = 0.0;
  double eval_mean_ms = 0.0;
  double eval_max_ms = 0.0;
  double eval_total_ms = 0.0;
  // Persistent-kernel host-side I/O accumulation (channel-first pack and
  // row-major unpack of IOSurface memory); zero for the one-shot T22 helper.
  double pack_total_ms = 0.0;
  double unpack_total_ms = 0.0;
};

struct LinearProjectionResult {
  std::vector<float> output;  // [sequence_length, output_features], row-major
  KernelTimings timings;
  std::string mil_program_sha256;
  std::string profile = "fp16";
};

// T30b shared weightless activation int8 quantize/dequantize kernel.
// One loaded private-ANE model is shared by every W8A8 projection with the same
// input_features/spatial shape: it quantizes host-pre-scaled activations
// (x / calibrated_activation_scale) to int8 with unit fp16 scale (1.0) and
// zero_point 0 and dequantizes them back to exact integer fp16 values. The
// per-projection activation dequant scale is folded into that projection's
// conv weight scales, so 24-layer W8A8 keeps only 96 conv + 3 shared activation
// models (99 resident private ANE programs instead of 192).
class SharedActivationKernel {
 public:
  SharedActivationKernel();
  ~SharedActivationKernel();
  SharedActivationKernel(SharedActivationKernel &&other) noexcept;
  SharedActivationKernel &operator=(SharedActivationKernel &&other) noexcept;
  SharedActivationKernel(const SharedActivationKernel &) = delete;
  SharedActivationKernel &operator=(const SharedActivationKernel &) = delete;

  // Compiles/loads the unit-scale (fp16 1.0) int8 quantize/dequantize MIL for
  // [1,input_features,1,spatial_length]. instance_tag makes the weightless MIL
  // text unique per shared shape. Throws AneBackendError with stage on failure.
  void load(int input_features, int spatial_length, const std::string &instance_tag = {},
            const std::string &library_path_override = {});
  bool loaded() const;
  int input_features() const;
  int spatial_length() const;
  const std::string &tag() const;
  const std::string &identifier() const;
  const KernelTimings &timings() const;
  // Opaque bridge to the underlying private ANE kernel for LinearKernel.
  void *raw_kernel_handle() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Encodes row-major FP32 weights as the FP16 bit patterns used by the private
// ANE FP16 weight blob (same conversion as LinearKernel::load). Exposed so the
// T23 weight-repack cache can persist and reload the exact prepared FP16 blob.
std::vector<std::uint16_t> encode_fp16_weights(const std::vector<float> &weight);

// Runs y[L, out] = x[L, in] * weight[out, in]^T on the private ANE backend.
//   weight: row-major [output_features, input_features] FP32 source values
//           converted to FP16 for the ANE weight blob (FP16 execution profile).
//   input:  row-major [sequence_length, input_features] FP32; cast to FP16 by
//           the MIL program and written as channel-first IOSurface data.
// The MIL graph is a single 1x1 convolution with IOSurface FP32 I/O around an
// FP16 compute body. `eval_repeats` >= 1 controls how many real ANE
// evaluations are timed; the last output is returned.
LinearProjectionResult run_linear_projection_ane(const std::vector<float> &weight,
                                                 const std::vector<float> &input,
                                                 int sequence_length,
                                                 int input_features,
                                                 int output_features,
                                                 int eval_repeats = 1,
                                                 const std::string &library_path_override = {});

// A persistent private-ANE linear projection: weights are compiled and loaded
// once, then the same loaded model, IOSurfaces and _ANERequest are reused for
// every evaluation. `spatial_length` is the fixed logical sequence length baked
// into the MIL program (a multiple of 16); evaluate() accepts any
// 1 <= sequence_length <= spatial_length and zero-pads the tail. This is the
// building block for serving WeMM's trunk projections (T23).
class LinearKernel {
 public:
  LinearKernel();
  ~LinearKernel();
  LinearKernel(LinearKernel &&other) noexcept;
  LinearKernel &operator=(LinearKernel &&other) noexcept;
  LinearKernel(const LinearKernel &) = delete;
  LinearKernel &operator=(const LinearKernel &) = delete;

  // weight is row-major [output_features, input_features] FP32 (e.g. widened
  // from the read-only BF16 safetensors source) and is packed as FP16 for the
  // ANE weight blob. Throws AneBackendError with the failing stage on error.
  void load(const std::vector<float> &weight, int input_features, int output_features,
            int spatial_length, const std::string &tag = {},
            const std::string &library_path_override = {});
  // Same as load() for already-encoded row-major FP16 weight bit patterns
  // (for example read from the T23 prepared-weight cache).
  void load_fp16(const std::vector<std::uint16_t> &weight_fp16, int input_features,
                 int output_features, int spatial_length, const std::string &tag = {},
                 const std::string &library_path_override = {});
  // T29b native W8A16 kernel: the ANE weight file stores per-output-channel
  // symmetric int8 qweight + fp16 scales + int8 zero points; the MIL graph
  // uses constexpr_affine_dequantize decoded by the ANE compiler while the
  // activation path remains FP16 (A16).
  void load_w8a16(const ane_w8a16::QuantizedWeight &weight, int spatial_length,
                  const std::string &tag = {}, const std::string &library_path_override = {});
  // T30b native W8A8 kernel: per-output-channel symmetric int8 weights
  // (constexpr_affine_dequantize conv kernel, same weight representation as
  // W8A16) plus a shared
  // weightless unit-scale private-ANE activation qdq kernel. Host pre-scales
  // each input channel by 1/scale_j, the shared ANE kernel executes native
  // int8 quantize/dequantize with unit scale, and the conv consumes the exact
  // integer q with the unchanged int8 weights while host pre/post-scales by
  // calibrated per-input-channel activation scales. The private compiler
  // rejects quantize/dequantize and conv in one graph, so this is two ANE model
  // evaluations per projection (with the activation kernel shared by shape).
  void load_w8a8(const ane_w8a16::QuantizedWeight &effective_weight,
                 const std::vector<std::uint16_t> &activation_scales_fp16,
                 const SharedActivationKernel *shared_activation, int spatial_length,
                 const std::string &tag = {}, const std::string &library_path_override = {});
  // T31b native W4A16 kernel: packed signed int4 qweight + fp16 per-group
  // scales in the ANE weight file; constexpr_blockwise_shift_scale decodes
  // natively to an FP16 conv weight while activations remain FP16 (A16).
  void load_w4a16(const ane_w4a16::GroupedWeight &weight, int spatial_length,
                  const std::string &tag = {}, const std::string &library_path_override = {});

  // input is row-major [sequence_length, input_features]; output is assigned
  // row-major [sequence_length, output_features] FP32 values. Throws
  // AneBackendError if the kernel is not loaded or evaluation fails.
  void evaluate(const float *input, int sequence_length, std::vector<float> &output);

  bool loaded() const;
  const std::string &tag() const;
  const std::string &identifier() const;
  const std::string &mil_program_sha256() const;
  const KernelTimings &timings() const;
  // Prepared cache-blob bytes and the fp16 weight-payload equivalent used for
  // W8A16 memory/weight-blob accounting ("fp16" precision kernels equal both).
  std::size_t cached_weight_bytes() const;
  std::size_t fp16_equivalent_weight_bytes() const;
  const std::string &weight_precision() const;
  const std::string &activation_precision() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ane_private
}  // namespace ghostane
