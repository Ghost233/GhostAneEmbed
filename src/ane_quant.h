#pragma once

// T28: --ane-quant mode enumeration, strict parsing and backend policy metadata.
// This module deliberately has no Core ML / ANE / model dependency so the CLI
// contract and metadata strings are unit-testable without model weights.

#include <string>
#include <vector>

namespace ghostane {

// Requested execution quantization mode of --ane-quant. original (the default),
// explicit fp16 and explicit auto (T32: verified-record selection with fidelity
// fallback) are implemented; w8a16, w8a8 and w4a16 remain reserved values that
// fail explicitly.
enum class AneQuantMode { kOriginal, kFp16, kAuto };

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

// accepted: 'original', 'fp16' or 'auto' (case-sensitive).
// unsupported: known reserved modes 'w8a16', 'w8a8', 'w4a16'.
// unknown: any other value.
AneQuantParseResult parse_ane_quant_mode(const std::string &value);

const char *ane_quant_mode_name(AneQuantMode mode);
bool ane_quant_is_implemented(AneQuantMode mode);
// Human-readable list of implemented modes: "original, fp16, auto".
const char *ane_quant_implemented_values();
const char *ane_quant_backend_name(AneQuantBackend backend);

// Actual execution profiles this build can run for a backend. T32 selects auto
// candidates only from this set; later quantization tasks extend it as they
// land real execution profiles.
const std::vector<std::string> &ane_quant_implemented_profiles(AneQuantBackend backend);

struct AneQuantPolicy {
  std::string requested_quant;       // original | fp16 (user request)
  std::string source_dtype;          // actual read-only weight source dtype
  std::string effective_profile;     // actual execution profile that results
  std::string weight_conversion;     // concrete source -> execution conversion route
};

// Resolves policy for an already validated, implemented mode; see
// parse_ane_quant_mode for value validation and exit classification.
AneQuantPolicy ane_quant_policy(AneQuantBackend backend, AneQuantMode mode);

// Canonical source dtype / effective profile strings reported by each backend.
inline constexpr const char *kGemmaSourceDtype = "fp16-mlprogram+bf16-embedding-table";
inline constexpr const char *kWemmSourceDtype = "bf16-safetensors";
inline constexpr const char *kGemmaEffectiveProfile = "fp16";
inline constexpr const char *kWemmEffectiveProfile = "ane-fp16+cpu-fp32";

}  // namespace ghostane
