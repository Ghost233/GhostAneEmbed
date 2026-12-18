#include "ane_quant.h"

namespace ghostane {
namespace {

std::string unsupported_message(const std::string &value) {
  return "option '--ane-quant' value '" + value +
         "' is not implemented in this build; only 'original', 'fp16' and 'auto' are implemented "
         "(w8a16, w8a8 and w4a16 are reserved but unsupported)";
}

std::string unknown_message(const std::string &value) {
  return "invalid value for '--ane-quant': '" + value +
         "' (expected 'original', 'fp16' or 'auto'; only 'original', 'fp16' and 'auto' are implemented in this build; "
         "w8a16, w8a8 and w4a16 are not implemented in this build)";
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
  if (value == "auto") {
    result.status = AneQuantParseStatus::kOk;
    result.mode = AneQuantMode::kAuto;
    return result;
  }
  if (value == "w8a16" || value == "w8a8" || value == "w4a16") {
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
    case AneQuantMode::kAuto:
      return "auto";
  }
  return "original";
}

bool ane_quant_is_implemented(AneQuantMode mode) {
  return mode == AneQuantMode::kOriginal || mode == AneQuantMode::kFp16 || mode == AneQuantMode::kAuto;
}

const char *ane_quant_implemented_values() { return "original, fp16, auto"; }

const char *ane_quant_backend_name(AneQuantBackend backend) {
  return backend == AneQuantBackend::kGemmaCoreMl ? "gemma-coreml" : "wemm-private-ane";
}

const std::vector<std::string> &ane_quant_implemented_profiles(AneQuantBackend backend) {
  static const std::vector<std::string> gemma = {kGemmaEffectiveProfile};
  static const std::vector<std::string> wemm = {kWemmEffectiveProfile};
  return backend == AneQuantBackend::kGemmaCoreMl ? gemma : wemm;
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
    return policy;
  }
  policy.source_dtype = kWemmSourceDtype;
  policy.effective_profile = kWemmEffectiveProfile;
  // The read-only source is BF16 safetensors. Apple's private ANE kernels in
  // this build accept FP16 weights, so original mode still performs the
  // required BF16->FP16 encoding (allowed necessary conversion), but never
  // adds W8A16/W8A8/W4A16 or another proactive quantization step.
  policy.weight_conversion = "bf16-source-to-required-ane-fp16-no-lower-bit-requant";
  return policy;
}

}  // namespace ghostane
