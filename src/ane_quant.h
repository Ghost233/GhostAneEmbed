#pragma once

// T28: --ane-quant mode enumeration, strict parsing and backend policy metadata.
// This module deliberately has no Core ML / ANE / model dependency so the CLI
// contract and metadata strings are unit-testable without model weights.

#include <string>
#include <vector>

namespace ghostane {

// Requested execution quantization mode of --ane-quant. original (the default),
// explicit fp16, explicit auto (T32: verified-record selection with fidelity
// fallback), explicit w8a16 (T29a: Gemma Core ML weight-only) and explicit
// w8a8 (T30a: Gemma Core ML int8 weights + int8 activations) are implemented;
// w4a16 remains a reserved value that must fail explicitly.
enum class AneQuantMode { kOriginal, kFp16, kAuto, kW8A16, kW8A8 };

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

// accepted: 'original', 'fp16', 'auto', 'w8a16' or 'w8a8' (case-sensitive).
// Backend/source compatibility is checked by the selected model driver before
// preparation. unsupported: known reserved mode 'w4a16'. unknown: any other value.
AneQuantParseResult parse_ane_quant_mode(const std::string &value);

const char *ane_quant_mode_name(AneQuantMode mode);
bool ane_quant_is_implemented(AneQuantMode mode);
// Human-readable list of globally implemented modes: "original, fp16, auto, w8a16, w8a8".
const char *ane_quant_implemented_values();
// Per-backend support: Gemma Core ML supports w8a16/w8a8; WeMM ANE does not.
bool ane_quant_supported_for_backend(AneQuantBackend backend, AneQuantMode mode);
const char *ane_quant_backend_implemented_values(AneQuantBackend backend);
const char *ane_quant_backend_name(AneQuantBackend backend);

// Actual execution profiles eligible for --ane-quant auto selection in this build.
// Explicit w8a16/w8a8 serve official safetensors text-only in T29a/T30a but are
// not auto candidates yet; multi-profile auto switching extends this set later.
const std::vector<std::string> &ane_quant_implemented_profiles(AneQuantBackend backend);

struct AneQuantPolicy {
  std::string requested_quant;       // original | fp16 | auto | w8a16 | w8a8 (user request)
  std::string source_dtype;          // actual read-only weight source dtype
  std::string effective_profile;     // actual execution profile that results
  std::string weight_conversion;     // concrete source -> execution conversion route
  std::string weight_precision;      // actual stored skeleton weight precision/encoding
  std::string activation_precision;  // actual activation precision in the graph
  std::string weight_quantization;   // weight quantization op/granularity or "none"
  std::string activation_quantization;  // activation quantization op/granularity or "none"
  std::string activation_scale_decomposition;  // concrete scale-to-native-op lowering or empty
};

// Resolves policy for an already validated, implemented mode; see
// parse_ane_quant_mode for value validation and exit classification.
AneQuantPolicy ane_quant_policy(AneQuantBackend backend, AneQuantMode mode);

// Canonical source dtype / effective profile strings reported by each backend.
inline constexpr const char *kGemmaSourceDtype = "fp16-mlprogram+bf16-embedding-table";
inline constexpr const char *kWemmSourceDtype = "bf16-safetensors";
inline constexpr const char *kGemmaEffectiveProfile = "fp16";
inline constexpr const char *kWemmEffectiveProfile = "ane-fp16+cpu-fp32";
inline constexpr const char *kGemmaW8A16EffectiveProfile = "w8a16";
inline constexpr const char *kGemmaW8A8EffectiveProfile = "w8a8";

}  // namespace ghostane
