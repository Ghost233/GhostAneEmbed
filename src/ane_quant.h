#pragma once

// T28/T29b: --ane-quant mode enumeration, strict parsing and backend policy
// metadata. This module deliberately has no Core ML / ANE / model dependency so
// the CLI contract and metadata strings are unit-testable without model weights.
//
// Implemented modes: original (default), explicit fp16 (Gemma Core ML and WeMM
// private ANE), and explicit w8a16 (WeMM private ANE only). auto, w8a8 and
// w4a16 remain recognized reserved values that fail explicitly.

#include <string>

namespace ghostane {

enum class AneQuantMode { kOriginal, kFp16, kW8A16 };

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

// accepted: 'original', 'fp16' or 'w8a16' (case-sensitive).
// unsupported: known reserved modes 'auto', 'w8a8', 'w4a16'.
// unknown: any other value.
AneQuantParseResult parse_ane_quant_mode(const std::string &value);

const char *ane_quant_mode_name(AneQuantMode mode);
bool ane_quant_is_implemented(AneQuantMode mode);
// Human-readable list of implemented modes: "original, fp16, w8a16".
const char *ane_quant_implemented_values();

// Backend support matrix: Gemma Core ML supports original/fp16; WeMM private
// ANE supports original/fp16/w8a16. Unsupported combinations must be rejected
// explicitly, never silently treated as another mode.
bool ane_quant_backend_supports(AneQuantBackend backend, AneQuantMode mode);
// Explicit diagnostic for an unsupported backend/mode combination.
std::string ane_quant_unsupported_reason(AneQuantBackend backend, AneQuantMode mode);

struct AneQuantPolicy {
  std::string requested_quant;       // original | fp16 | w8a16 (user request)
  std::string source_dtype;          // actual read-only weight source dtype
  std::string effective_profile;     // actual execution profile that results
  std::string weight_conversion;     // concrete source -> execution conversion route
  std::string weight_precision;      // actual stored/compute weight precision
  std::string activation_precision;  // actual activation precision
  std::string weight_storage;        // concrete weight representation / dequant route
};

// Resolves policy for a validated, backend-supported mode; see
// parse_ane_quant_mode and ane_quant_backend_supports for validation.
AneQuantPolicy ane_quant_policy(AneQuantBackend backend, AneQuantMode mode);

// Canonical source dtype / effective profile strings reported by each backend.
inline constexpr const char *kGemmaSourceDtype = "fp16-mlprogram+bf16-embedding-table";
inline constexpr const char *kWemmSourceDtype = "bf16-safetensors";
inline constexpr const char *kGemmaEffectiveProfile = "fp16";
inline constexpr const char *kWemmEffectiveProfile = "ane-fp16+cpu-fp32";
inline constexpr const char *kWemmW8A16EffectiveProfile = "ane-w8a16+cpu-fp32";
inline constexpr const char *kWemmW8A16WeightConversion =
    "bf16-source-to-ane-w8a16-per-output-channel-int8-weights-fp16-activations";
inline constexpr const char *kWemmW8A16WeightStorage =
    "int8-qweight+fp16-per-output-channel-scale+int8-zero-point-ane-weight-file-constexpr-affine-dequantize";

}  // namespace ghostane
