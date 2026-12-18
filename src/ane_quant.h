#pragma once

// T28: --ane-quant mode enumeration, strict parsing and backend policy metadata.
// This module deliberately has no Core ML / ANE / model dependency so the CLI
// contract and metadata strings are unit-testable without model weights.

#include <string>

namespace ghostane {

// Requested execution quantization mode of --ane-quant. original (the
// default), explicit fp16 and explicit w8a16 (Gemma Core ML only) are
// implemented; auto, w8a8 and w4a16 are recognized reserved values that must
// fail explicitly.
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

// accepted: 'original', 'fp16' or 'w8a16' (case-sensitive). Backend/source
// compatibility is checked by the selected model driver before preparation.
// unsupported: known reserved modes 'auto', 'w8a8', 'w4a16'.
// unknown: any other value.
AneQuantParseResult parse_ane_quant_mode(const std::string &value);

const char *ane_quant_mode_name(AneQuantMode mode);
bool ane_quant_is_implemented(AneQuantMode mode);
// Human-readable list of globally implemented modes: "original, fp16, w8a16".
const char *ane_quant_implemented_values();
// Per-backend support: Gemma Core ML supports w8a16; WeMM ANE does not.
bool ane_quant_supported_for_backend(AneQuantBackend backend, AneQuantMode mode);
const char *ane_quant_backend_implemented_values(AneQuantBackend backend);

struct AneQuantPolicy {
  std::string requested_quant;       // original | fp16 | w8a16 (user request)
  std::string source_dtype;          // actual read-only weight source dtype
  std::string effective_profile;     // actual execution profile that results
  std::string weight_conversion;     // concrete source -> execution conversion route
  std::string weight_precision;      // actual stored skeleton weight precision/encoding
  std::string activation_precision;  // actual activation precision in the graph
  std::string weight_quantization;   // quantization op/granularity or "none"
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

}  // namespace ghostane
