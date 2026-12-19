#include "ane_quant.h"

namespace ghostane {
namespace {

std::string unsupported_message(const std::string &value) {
  return "option '--ane-quant' value '" + value +
         "' is not implemented in this build; implemented modes are 'original', 'fp16' and 'w8a16' "
         "(w8a16 is supported only on the WeMM private ANE backend; auto, w8a8 and w4a16 are reserved "
         "but unsupported)";
}

std::string unknown_message(const std::string &value) {
  return "invalid value for '--ane-quant': '" + value +
         "' (expected 'original', 'fp16' or 'w8a16'; auto, w8a8 and w4a16 are not implemented in this build)";
}

}  // namespace

AneQuantParseResult parse_ane_quant_mode(const std::string &value) {
  AneQuantParseResult result;
  if (value == "original") {
    result.status = AneQuantParseStatus::kOk;
    result.mode = AneQuantMode::kOriginal;
    return result;
  }
  if (value == "fp16") {
    result.status = AneQuantParseStatus::kOk;
    result.mode = AneQuantMode::kFp16;
    return result;
  }
  if (value == "w8a16") {
    result.status = AneQuantParseStatus::kOk;
    result.mode = AneQuantMode::kW8A16;
    return result;
  }
  if (value == "auto" || value == "w8a8" || value == "w4a16") {
    result.status = AneQuantParseStatus::kUnsupported;
    result.error = unsupported_message(value);
    return result;
  }
  result.status = AneQuantParseStatus::kUnknown;
  result.error = unknown_message(value);
  return result;
}

const char *ane_quant_mode_name(AneQuantMode mode) {
  switch (mode) {
    case AneQuantMode::kOriginal:
      return "original";
    case AneQuantMode::kFp16:
      return "fp16";
    case AneQuantMode::kW8A16:
      return "w8a16";
  }
  return "original";
}

bool ane_quant_is_implemented(AneQuantMode mode) {
  return mode == AneQuantMode::kOriginal || mode == AneQuantMode::kFp16 || mode == AneQuantMode::kW8A16;
}

const char *ane_quant_implemented_values() { return "original, fp16, w8a16"; }

bool ane_quant_backend_supports(AneQuantBackend backend, AneQuantMode mode) {
  if (!ane_quant_is_implemented(mode)) return false;
  if (backend == AneQuantBackend::kGemmaCoreMl) {
    return mode == AneQuantMode::kOriginal || mode == AneQuantMode::kFp16;
  }
  if (backend == AneQuantBackend::kWemmAnE) {
    return mode == AneQuantMode::kOriginal || mode == AneQuantMode::kFp16 || mode == AneQuantMode::kW8A16;
  }
  return false;
}

std::string ane_quant_unsupported_reason(AneQuantBackend backend, AneQuantMode mode) {
  const std::string name = ane_quant_mode_name(mode);
  if (!ane_quant_is_implemented(mode)) {
    return "option '--ane-quant " + name + "' is not implemented in this build";
  }
  if (backend == AneQuantBackend::kGemmaCoreMl && mode == AneQuantMode::kW8A16) {
    return "option '--ane-quant w8a16' is not supported by the EmbeddingGemma 2 Core ML backend; "
           "w8a16 is implemented only on the WeMM private ANE backend (Gemma supports original and fp16)";
  }
  return "option '--ane-quant " + name + "' is not supported by the selected execution backend";
}

AneQuantPolicy ane_quant_policy(AneQuantBackend backend, AneQuantMode mode) {
  AneQuantPolicy policy;
  policy.requested_quant = ane_quant_mode_name(mode);
  if (backend == AneQuantBackend::kGemmaCoreMl) {
    policy.source_dtype = kGemmaSourceDtype;
    policy.effective_profile = kGemmaEffectiveProfile;
    // The compatible EmbeddingGemma 2 Core ML package is already an fp16 ML
    // Program with a BF16 external embedding table; no second quantization is
    // performed or needed in either implemented request mode.
    policy.weight_conversion = "source-fp16-passthrough-no-requantization";
    policy.weight_precision = "fp16";
    policy.activation_precision = "fp16";
    policy.weight_storage = "fp16-mlprogram-weights-passthrough";
    return policy;
  }
  policy.source_dtype = kWemmSourceDtype;
  if (mode == AneQuantMode::kW8A16) {
    policy.effective_profile = kWemmW8A16EffectiveProfile;
    policy.weight_conversion = kWemmW8A16WeightConversion;
    policy.weight_precision = "int8-per-output-channel-symmetric";
    policy.activation_precision = "fp16";
    policy.weight_storage = kWemmW8A16WeightStorage;
    return policy;
  }
  policy.effective_profile = kWemmEffectiveProfile;
  // The read-only source is BF16 safetensors. Apple's private ANE kernels in
  // this build accept FP16 weights, so original mode still performs the
  // required BF16->FP16 encoding (allowed necessary conversion), but never
  // adds W8A16/W8A8/W4A16 or another proactive quantization step.
  policy.weight_conversion = "bf16-source-to-required-ane-fp16-no-lower-bit-requant";
  policy.weight_precision = "fp16";
  policy.activation_precision = "fp16";
  policy.weight_storage = "fp16-row-major-ane-weight-file";
  return policy;
}

}  // namespace ghostane
