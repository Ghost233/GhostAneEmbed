#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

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
};

struct LinearProjectionResult {
  std::vector<float> output;  // [sequence_length, output_features], row-major
  KernelTimings timings;
  std::string mil_program_sha256;
  std::string profile = "fp16";
};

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

}  // namespace ane_private
}  // namespace ghostane
