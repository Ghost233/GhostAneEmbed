#include "ane_quant.h"

#include <stdexcept>

namespace ghostane {
namespace {

std::string unsupported_message(const std::string &value) {
  return "option '--ane-quant' value '" + value +
         "' is not implemented in this build; implemented modes are 'original', 'fp16', 'auto', 'w8a16', 'w8a8' and 'w4a16' "
         "(all six modes are supported on Core ML official EmbeddingGemma 2 safetensors and WeMM private ANE)";
}

std::string unknown_message(const std::string &value) {
  return "invalid value for '--ane-quant': '" + value +
         "' (expected 'original', 'fp16', 'auto', 'w8a16', 'w8a8' or 'w4a16'; implemented modes are 'original', 'fp16', 'auto', 'w8a16', 'w8a8' and 'w4a16')";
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
  if (value == "w8a16") {
    result.status = AneQuantParseStatus::kOk;
    result.mode = AneQuantMode::kW8A16;
    return result;
  }
  if (value == "w8a8") {
    result.status = AneQuantParseStatus::kOk;
    result.mode = AneQuantMode::kW8A8;
    return result;
  }
  if (value == "w4a16") {
    result.status = AneQuantParseStatus::kOk;
    result.mode = AneQuantMode::kW4A16;
    return result;
  }
  if (false) {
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
    case AneQuantMode::kW8A16:
      return "w8a16";
    case AneQuantMode::kW8A8:
      return "w8a8";
    case AneQuantMode::kW4A16:
      return "w4a16";
  }
  return "original";
}

bool ane_quant_is_implemented(AneQuantMode mode) {
  return mode == AneQuantMode::kOriginal || mode == AneQuantMode::kFp16 ||
         mode == AneQuantMode::kAuto || mode == AneQuantMode::kW8A16 || mode == AneQuantMode::kW8A8 ||
         mode == AneQuantMode::kW4A16;
}

const char *ane_quant_implemented_values() { return "original, fp16, auto, w8a16, w8a8, w4a16"; }

bool ane_quant_supported_for_backend(AneQuantBackend backend, AneQuantMode mode) {
  (void)backend;
  return ane_quant_is_implemented(mode);
}

bool ane_quant_backend_supports(AneQuantBackend backend, AneQuantMode mode) {
  return ane_quant_supported_for_backend(backend, mode);
}

std::string ane_quant_unsupported_reason(AneQuantBackend backend, AneQuantMode mode) {
  const std::string name = ane_quant_mode_name(mode);
  if (!ane_quant_is_implemented(mode)) {
    return "option '--ane-quant " + name + "' is not implemented in this build";
  }
  if (!ane_quant_supported_for_backend(backend, mode)) {
    return "option '--ane-quant " + name + "' is not supported by the selected execution backend";
  }
  return {};
}

const char *ane_quant_backend_implemented_values(AneQuantBackend backend) {
  (void)backend;
  return "original, fp16, auto, w8a16, w8a8, w4a16";
}

const char *ane_quant_backend_name(AneQuantBackend backend) {
  return backend == AneQuantBackend::kGemmaCoreMl ? "gemma-coreml" : "wemm-private-ane";
}

const std::vector<std::string> &ane_quant_implemented_profiles(AneQuantBackend backend) {
  // T53c/T53d: both Core ML (official safetensors) and WeMM private ANE have
  // four real selectable execution profiles in this build.
  static const std::vector<std::string> gemma = {kGemmaEffectiveProfile, kGemmaW8A16EffectiveProfile,
                                                 kGemmaW8A8EffectiveProfile, kGemmaW4A16EffectiveProfile};
  static const std::vector<std::string> wemm = {
      kWemmEffectiveProfile, kWemmW8A16EffectiveProfile,
      kWemmW8A8EffectiveProfile, kWemmW4A16EffectiveProfile};
  return backend == AneQuantBackend::kGemmaCoreMl ? gemma : wemm;
}

std::vector<std::string> ane_quant_source_profiles(AneQuantBackend backend, AneQuantSourceKind source) {
  if (backend != AneQuantBackend::kGemmaCoreMl) return ane_quant_implemented_profiles(backend);
  if (source != AneQuantSourceKind::kOfficialSafetensors) return {kGemmaEffectiveProfile};
  return ane_quant_implemented_profiles(backend);
}

AneQuantPolicy ane_quant_policy(AneQuantBackend backend, AneQuantMode mode) {
  AneQuantPolicy policy;
  policy.requested_quant = ane_quant_mode_name(mode);
  policy.activation_quantization = "none";
  if ((mode == AneQuantMode::kW8A16 || mode == AneQuantMode::kW8A8) && backend == AneQuantBackend::kGemmaCoreMl) {
    policy.source_dtype = kGemmaSourceDtype;
    policy.weight_precision = "int8-per-output-channel-affine";
    policy.weight_quantization = "constexpr_affine_dequantize-int8-symmetric-per-output-channel";
    policy.weight_storage = "int8-per-output-channel-affine-coreml-constexpr-affine-dequantize";
    if (mode == AneQuantMode::kW8A16) {
      policy.effective_profile = kGemmaW8A16EffectiveProfile;
      policy.weight_conversion =
          "read-only-official-safetensors-to-coreml-w8a16-int8-per-output-channel-constexpr_affine_dequantize-fp16-activation";
      policy.activation_precision = "fp16";
      return policy;
    }
    policy.effective_profile = kGemmaW8A8EffectiveProfile;
    policy.weight_conversion =
        "read-only-official-safetensors-to-coreml-w8a8-int8-per-output-channel-constexpr_affine_dequantize-"
        "int8-per-input-channel-quantize-dequantize-fp16-io";
    policy.activation_precision = "int8-per-input-channel-affine";
    policy.activation_quantization = "quantize-dequantize-int8-symmetric-per-input-channel";
    policy.activation_scale_decomposition =
        "effective_per_input_channel_scale = fp16_pre_scale_mul(s0/sc_j) * scalar_mil_quantize_dequantize(scale=s0) * fp16_post_scale_mul(sc_j/s0)";
    return policy;
  }
  if (mode == AneQuantMode::kW4A16 && backend == AneQuantBackend::kGemmaCoreMl) {
    policy.source_dtype = kGemmaSourceDtype;
    policy.effective_profile = kGemmaW4A16EffectiveProfile;
    policy.weight_conversion =
        "read-only-official-safetensors-to-coreml-w4a16-int4-per-output-channel-constexpr_blockwise_shift_scale-fp16-activation";
    policy.weight_precision = "int4-per-output-channel-symmetric";
    policy.activation_precision = "fp16";
    policy.weight_quantization = "constexpr_blockwise_shift_scale-int4-symmetric-per-output-channel";
    policy.weight_storage = "int4-per-output-channel-symmetric-coreml-constexpr-blockwise-shift-scale";
    return policy;
  }
  if (backend == AneQuantBackend::kGemmaCoreMl) {
    policy.source_dtype = kGemmaSourceDtype;
    policy.effective_profile = kGemmaEffectiveProfile;
    policy.weight_conversion = "source-fp16-passthrough-no-requantization";
    policy.weight_precision = "fp16";
    policy.activation_precision = "fp16";
    policy.weight_quantization = "none";
    policy.weight_storage = "fp16-mlprogram-weights-passthrough";
    return policy;
  }
  policy.source_dtype = kWemmSourceDtype;
  if (mode == AneQuantMode::kW8A8) {
    policy.effective_profile = kWemmW8A8EffectiveProfile;
    policy.weight_conversion = kWemmW8A8WeightConversion;
    policy.weight_precision = kWemmW8A8WeightPrecision;
    policy.activation_precision = kWemmW8A8ActivationPrecision;
    policy.weight_quantization = kWemmW8A8WeightQuantization;
    policy.weight_storage = kWemmW8A8WeightStorage;
    return policy;
  }
  if (mode == AneQuantMode::kW8A16) {
    policy.effective_profile = kWemmW8A16EffectiveProfile;
    policy.weight_conversion = kWemmW8A16WeightConversion;
    policy.weight_precision = "int8-per-output-channel-symmetric";
    policy.activation_precision = "fp16";
    policy.weight_quantization = "constexpr_affine_dequantize-int8-symmetric-per-output-channel";
    policy.weight_storage = kWemmW8A16WeightStorage;
    return policy;
  }
  if (mode == AneQuantMode::kW4A16) {
    policy.effective_profile = kWemmW4A16EffectiveProfile;
    policy.weight_conversion = kWemmW4A16WeightConversion;
    policy.weight_precision = kWemmW4A16WeightPrecision;
    policy.activation_precision = "fp16";
    policy.weight_quantization = "constexpr_blockwise_shift_scale-int4-symmetric-per-output-channel";
    policy.weight_storage = kWemmW4A16WeightStorage;
    return policy;
  }
  policy.effective_profile = kWemmEffectiveProfile;
  // The read-only source is BF16 safetensors. Apple's private ANE kernels in
  // this build accept FP16 weights, so original mode still performs the
  // required BF16->FP16 encoding (allowed necessary conversion), but never
  // adds W4A16/W8A16/W8A8 or another proactive quantization step.
  policy.weight_conversion = "bf16-source-to-required-ane-fp16-no-lower-bit-requant";
  policy.weight_precision = "fp16";
  policy.activation_precision = "fp16";
  policy.weight_quantization = "none";
  policy.weight_storage = "fp16-row-major-ane-weight-file";
  return policy;
}

}  // namespace ghostane
