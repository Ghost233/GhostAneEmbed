#include "wemm_ane_cache.h"

#include <stdexcept>

#include "ane_w8a8.h"
#include "ane_w4a16.h"
#include "ane_w8a16.h"
#include "wemm_weights.h"
#include "wemm_w8a8_calibration.h"

namespace ghostane {
namespace {

AneQuantMode validate_mode(AneQuantMode mode) {
  if (mode != AneQuantMode::kOriginal && mode != AneQuantMode::kFp16 && mode != AneQuantMode::kAuto &&
      mode != AneQuantMode::kW8A16 && mode != AneQuantMode::kW8A8 && mode != AneQuantMode::kW4A16) {
    throw std::invalid_argument("unsupported --ane-quant mode for WeMM cache");
  }
  return mode;
}

std::string validate_requested_quant(AneQuantMode mode, const std::string &requested_quant_override) {
  if (requested_quant_override.empty()) return ane_quant_mode_name(mode);
  if (!parse_ane_quant_mode(requested_quant_override).ok()) {
    throw std::invalid_argument("unsupported requested_quant override for WeMM cache: '" +
                                requested_quant_override + "'");
  }
  return requested_quant_override;
}

}  // namespace

WemmAnECacheSpec wemm_ane_cache_spec(AneQuantMode mode, const std::string &requested_quant_override) {
  validate_mode(mode);
  WemmAnECacheSpec spec;
  spec.mode = mode;
  spec.requested_quant = validate_requested_quant(mode, requested_quant_override);
  if (mode == AneQuantMode::kW4A16) {
    spec.cache_root_name = "wemm-ane-w4a16";
    spec.format_version = "wemm-ane-w4a16-repack-v1";
    spec.manifest_profile = kWemmW4A16EffectiveProfile;
    spec.blob_extension = ".w4a16";
    spec.weight_precision = ane_w4a16::kWeightPrecision;
    spec.activation_precision = ane_w4a16::kActivationPrecision;
    spec.weight_quantization = ane_w4a16::kWeightQuantization;
    spec.weight_storage = ane_w4a16::kCacheWeightStorage;
    return spec;
  }
  if (mode == AneQuantMode::kW8A16) {
    spec.cache_root_name = "wemm-ane-w8a16";
    spec.format_version = "wemm-ane-w8a16-repack-v1";
    spec.manifest_profile = "ane-w8a16";
    spec.blob_extension = ".w8a16";
    spec.weight_precision = ane_w8a16::kWeightPrecision;
    spec.activation_precision = ane_w8a16::kActivationPrecision;
    spec.weight_quantization = "constexpr_affine_dequantize-int8-symmetric-per-output-channel";
    spec.weight_storage = "int8-qweight+fp16-per-output-channel-scale+int8-zero-point";
    return spec;
  }
  if (mode == AneQuantMode::kW8A8) {
    spec.cache_root_name = ane_w8a8::kCacheRootName;
    spec.format_version = ane_w8a8::kCacheFormatVersion;
    spec.manifest_profile = ane_w8a8::kManifestProfile;
    spec.blob_extension = ane_w8a8::kBlobExtension;
    spec.weight_precision = ane_w8a8::kWeightPrecision;
    spec.activation_precision = ane_w8a8::kActivationPrecision;
    spec.weight_quantization = ane_w8a8::kWeightQuantization;
    spec.weight_storage = ane_w8a8::kWeightStorage;
    spec.activation_calibration_id = ane_w8a8::kWemmCalibrationId;
    return spec;
  }
  // T28 original and explicit fp16 keep the exact existing cache namespace,
  // format version, profile, blob extension and key formula. Explicit auto
  // fallback keeps requested_quant=auto in the fp16 namespace.
  spec.cache_root_name = "wemm-ane-fp16";
  spec.format_version = "wemm-ane-fp16-repack-v3";
  spec.manifest_profile = "ane-fp16";
  spec.blob_extension = ".fp16";
  spec.weight_precision = "fp16";
  spec.activation_precision = "fp16";
  spec.weight_quantization = "none";
  spec.weight_storage = "fp16-row-major-ane-weight-file";
  return spec;
}

std::string wemm_ane_cache_root(const std::string &cache_dir_option, AneQuantMode mode) {
  const WemmAnECacheSpec spec = wemm_ane_cache_spec(mode);
  return cache_dir_option + "/" + spec.cache_root_name;
}

std::string wemm_ane_index_identity(const std::string &canonical_model_dir, AneQuantMode mode,
                                    const std::string &source_dtype,
                                    const std::string &requested_quant_override) {
  const WemmAnECacheSpec spec = wemm_ane_cache_spec(mode, requested_quant_override);
  std::string identity = canonical_model_dir + "\nrequested_quant=" + spec.requested_quant;
  if (!source_dtype.empty()) identity += "\nsource_dtype=" + source_dtype;
  if (mode == AneQuantMode::kW8A16 || mode == AneQuantMode::kW8A8 || mode == AneQuantMode::kW4A16) {
    identity += "\ncache_format=" + spec.format_version;
  }
  if (!spec.activation_calibration_id.empty()) {
    identity += "\nactivation_calibration=" + spec.activation_calibration_id;
    identity += "\nactivation_precision=" + spec.activation_precision;
  }
  return identity;
}

std::string wemm_ane_index_path(const std::string &cache_dir_option, const std::string &canonical_model_dir,
                                AneQuantMode mode, const std::string &source_dtype,
                                const std::string &requested_quant_override) {
  return wemm_ane_cache_root(cache_dir_option, mode) + "/index-" +
         sha256_bytes(wemm_ane_index_identity(canonical_model_dir, mode, source_dtype,
                                              requested_quant_override)) + ".json";
}

std::string wemm_ane_cache_key(const WemmAnECacheSpec &spec, const std::string &config_sha256,
                               const std::string &weights_sha256, int bucket_tokens,
                               const std::string &source_dtype) {
  validate_mode(spec.mode);
  if (bucket_tokens <= 0) throw std::invalid_argument("WeMM cache key requires a positive bucket size");
  std::string key = spec.format_version + "\nconfig=" + config_sha256 + "\nweights=" + weights_sha256 +
                    "\nbucket=" + std::to_string(bucket_tokens) + "\nprofile=" + spec.manifest_profile +
                    "\nrequested_quant=" + spec.requested_quant;
  if (!source_dtype.empty()) key += "\nsource_dtype=" + source_dtype;
  if (!spec.activation_calibration_id.empty()) {
    key += "\nactivation_calibration=" + spec.activation_calibration_id;
    key += "\nactivation_precision=" + spec.activation_precision;
  }
  key += "\n";
  return sha256_bytes(key);
}

std::size_t wemm_ane_cached_weight_bytes(AneQuantMode mode, int input_features, int output_features) {
  validate_mode(mode);
  if (input_features <= 0 || output_features <= 0) {
    throw std::invalid_argument("cached weight size requires positive features");
  }
  if (mode == AneQuantMode::kW8A16) return ane_w8a16::cache_blob_bytes(input_features, output_features);
  if (mode == AneQuantMode::kW8A8) return ane_w8a8::cache_blob_bytes(input_features, output_features);
  if (mode == AneQuantMode::kW4A16) {
    return ane_w4a16::cache_blob_bytes(input_features, output_features, input_features);
  }
  return static_cast<std::size_t>(input_features) * static_cast<std::size_t>(output_features) *
         sizeof(std::uint16_t);
}

}  // namespace ghostane
