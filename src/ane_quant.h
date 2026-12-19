#pragma once

// T28/T29a/T29b/T30a/T30b/T31a/T31b: --ane-quant mode enumeration, strict parsing and backend policy
// metadata. This module deliberately has no Core ML / ANE / model dependency so
// the CLI contract and metadata strings are unit-testable without model weights.
//
// Implemented modes: original (default), explicit fp16 (Gemma Core ML and WeMM
// private ANE), explicit auto (T32), explicit w8a16 (T29a/T29b), explicit w8a8 (T30a/T30b) and explicit w4a16 (T31a/T31b).

#include <string>
#include <vector>

namespace ghostane {

// Requested execution quantization mode of --ane-quant. original (the default),
// explicit fp16, explicit auto (T32: verified-record selection with fidelity
// fallback), explicit w8a16 (T29a/T29b), explicit w8a8 (T30a/T30b) and
// explicit w4a16 (T31a/T31b) are implemented on both Core ML and WeMM private ANE.
enum class AneQuantMode { kOriginal, kFp16, kAuto, kW8A16, kW8A8, kW4A16 };

// Which formal serving backend resolves the requested mode into an effective
// execution profile.
enum class AneQuantBackend { kGemmaCoreMl, kWemmAnE };

enum class AneQuantParseStatus { kOk, kUnsupported, kUnknown };

struct AneQuantParseResult {
  AneQuantParseStatus status = AneQuantParseStatus::kUnknown;
  AneQuantMode mode = AneQuantMode::kOriginal;
  std::string error;
  bool ok() const { return status == AneQuantParseStatus::kOk; }
};

// accepted: 'original', 'fp16', 'auto', 'w8a16', 'w8a8' or 'w4a16' (case-sensitive).
// Backend/source compatibility is checked by the selected model driver before
// preparation. unknown: any other value.
AneQuantParseResult parse_ane_quant_mode(const std::string &value);

const char *ane_quant_mode_name(AneQuantMode mode);
bool ane_quant_is_implemented(AneQuantMode mode);
// Human-readable list of globally implemented modes: "original, fp16, auto, w8a16, w8a8, w4a16".
const char *ane_quant_implemented_values();
// Per-backend support: both Gemma Core ML and WeMM private ANE support
// original, fp16, auto, w8a16, w8a8 and w4a16.
bool ane_quant_supported_for_backend(AneQuantBackend backend, AneQuantMode mode);
bool ane_quant_backend_supports(AneQuantBackend backend, AneQuantMode mode);
bool ane_quant_supported_for_backend(AneQuantBackend backend, AneQuantMode mode);
std::string ane_quant_unsupported_reason(AneQuantBackend backend, AneQuantMode mode);
const char *ane_quant_backend_implemented_values(AneQuantBackend backend);
const char *ane_quant_backend_name(AneQuantBackend backend);

// Actual execution profiles eligible for --ane-quant auto selection in this build.
// T53c: Core ML implements all four actual profiles (fp16, w8a16, w8a8, w4a16)
// for the read-only official safetensors source; prebuilt/GGUF/MLX sources
// keep the honest fidelity baseline only. T53d extends the WeMM multi-profile
// set later; its current auto contract remains the baseline profile only.
const std::vector<std::string> &ane_quant_implemented_profiles(AneQuantBackend backend);

// Read-only input source classes that bound which actual profiles --ane-quant
// auto may select without an explicit mode. Core ML official safetensors admits
// fp16/w8a16/w8a8/w4a16; prebuilt Core ML packages and quantized/foreign source
// formats (GGUF, MLX) admit only the fidelity fp16 baseline. WeMM keeps its
// backend baseline profile for every source kind until T53d.
enum class AneQuantSourceKind { kOfficialSafetensors, kPrebuiltCoreMlPackage, kGguf, kMlx };
std::vector<std::string> ane_quant_source_profiles(AneQuantBackend backend, AneQuantSourceKind source);

struct AneQuantPolicy {
  std::string requested_quant;       // original | fp16 | auto | w8a16 | w8a8 | w4a16
  std::string source_dtype;          // immutable read-only source precision label
  std::string effective_profile;     // actual execution profile (never mislabeled)
  std::string weight_conversion;     // explicit conversion / passthrough description
  std::string weight_precision;      // independent weight precision label
  std::string activation_precision;  // independent activation precision label
  std::string weight_quantization;   // native weight quantization op/scheme or "none"
  std::string activation_quantization;  // native activation quantization op/scheme or "none"
  std::string activation_scale_decomposition;  // T30a decomposed scalar quantize/dequantize formula
  std::string weight_storage;        // explicit on-disk/ANE weight storage representation
};

// Resolves policy for a validated, backend-supported mode; see
// parse_ane_quant_mode and ane_quant_backend_supports for validation.
AneQuantPolicy ane_quant_policy(AneQuantBackend backend, AneQuantMode mode);

// Canonical source dtype / effective profile strings reported by each backend.
inline constexpr const char *kGemmaSourceDtype = "fp16-mlprogram+bf16-embedding-table";
inline constexpr const char *kWemmSourceDtype = "bf16-safetensors";
inline constexpr const char *kGemmaEffectiveProfile = "fp16";
inline constexpr const char *kWemmEffectiveProfile = "ane-fp16+cpu-fp32";
inline constexpr const char *kGemmaW8A16EffectiveProfile = "w8a16";
inline constexpr const char *kGemmaW8A8EffectiveProfile = "w8a8";
inline constexpr const char *kGemmaW4A16EffectiveProfile = "w4a16";
inline constexpr const char *kWemmW8A16EffectiveProfile = "ane-w8a16+cpu-fp32";
inline constexpr const char *kWemmW8A16WeightConversion =
    "bf16-source-to-ane-w8a16-per-output-channel-int8-weights-fp16-activations";
inline constexpr const char *kWemmW8A16WeightStorage =
    "int8-qweight+fp16-per-output-channel-scale+int8-zero-point-ane-weight-file-constexpr-affine-dequantize";
inline constexpr const char *kWemmW8A8EffectiveProfile = "ane-w8a8+cpu-fp32";
inline constexpr const char *kWemmW8A8WeightConversion =
    "bf16-source-to-ane-w8a8-per-output-channel-int8-weights-per-input-channel-int8-calibrated-activations";
inline constexpr const char *kWemmW8A8MlxWeightConversion =
    "mlx-affine-dequant-to-cpu-fp32-then-ane-w8a8-int8-weights-int8-calibrated-activations";
inline constexpr const char *kWemmW8A8WeightPrecision = "int8-per-output-channel-symmetric";
inline constexpr const char *kWemmW8A8ActivationPrecision =
    "int8-per-input-channel-calibrated-symmetric-shared-unit-qdq-dequantized-to-fp16";
inline constexpr const char *kWemmW8A8WeightQuantization =
    "constexpr_affine_dequantize-int8-symmetric-per-output-channel+mil-quantize-dequantize-int8-unit-scale-shared-kernel";
inline constexpr const char *kWemmW8A8WeightStorage =
    "int8-qweight+fp16-per-output-channel-scale+int8-zero-point-ane-weight-file-constexpr-affine-dequantize";
inline constexpr const char *kWemmW4A16EffectiveProfile = "ane-w4a16+cpu-fp32";
inline constexpr const char *kWemmW4A16WeightConversion =
    "bf16-source-to-ane-w4a16-per-output-channel-int4-packed-weights-fp16-activations";
inline constexpr const char *kWemmW4A16WeightPrecision = "int4-per-output-channel-symmetric";
inline constexpr const char *kWemmW4A16WeightStorage =
    "int4-packed-qweight+fp16-per-output-channel-scale-ane-weight-file-blockwise-shift-scale";

}  // namespace ghostane
