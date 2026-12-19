#pragma once

// T29b/T30b/T31b/T53d: WeMM private-ANE prepared-weight cache identity for
// explicit and T53d auto-selected modes, unit-testable without ANE.

#include <cstddef>
#include <string>

#include "ane_quant.h"

namespace ghostane {

struct WemmAnECacheSpec {
  AneQuantMode mode = AneQuantMode::kOriginal;
  std::string requested_quant;   // original | fp16 | auto | w8a16 | w8a8 | w4a16
  std::string cache_root_name;   // wemm-ane-fp16 | wemm-ane-w8a16 | wemm-ane-w8a8 | wemm-ane-w4a16
  std::string format_version;    // manifest/index/cache-key format identity
  std::string manifest_profile;  // ane-fp16 | ane-w8a16 | ane-w8a8 | ane-w4a16+cpu-fp32
  std::string blob_extension;    // .fp16 | .w8a16 | .w8a8 | .w4a16
  std::string weight_precision;
  std::string activation_precision;
  std::string weight_quantization;
  std::string weight_storage;
  // T30b W8A8 only: pins the embedded official activation calibration table
  // (version + content hash) into the index identity, cache key and manifest.
  std::string activation_calibration_id;
};

// Throws std::invalid_argument for unknown enum values/requested_quant.
// requested_quant_override (optional) separates --ane-quant auto entries from
// explicit modes while keeping the selected actual mode's cache format/root.
WemmAnECacheSpec wemm_ane_cache_spec(AneQuantMode mode,
                                    const std::string &requested_quant_override = "");

std::string wemm_ane_cache_root(const std::string &cache_dir_option, AneQuantMode mode);
// Original/fp16 keep the exact T28 identity string so existing cache entries
// stay valid. W8A16/W8A8/W4A16 name their own cache format (W8A8 also calibration id).
std::string wemm_ane_index_identity(const std::string &canonical_model_dir, AneQuantMode mode,
                                    const std::string &source_dtype = "",
                                    const std::string &requested_quant_override = "");
std::string wemm_ane_index_path(const std::string &cache_dir_option, const std::string &canonical_model_dir,
                                AneQuantMode mode, const std::string &source_dtype = "",
                                const std::string &requested_quant_override = "");
std::string wemm_ane_cache_key(const WemmAnECacheSpec &spec, const std::string &config_sha256,
                               const std::string &weights_sha256, int bucket_tokens,
                               const std::string &source_dtype = "");
// Bytes of the prepared per-kernel cache blob on disk: fp16 raw weight bits for
// original/fp16, int8+scales for w8a16, 32-byte header+int8+scales for w8a8, packed int4+scales for w4a16.
std::size_t wemm_ane_cached_weight_bytes(AneQuantMode mode, int input_features, int output_features);

}  // namespace ghostane
