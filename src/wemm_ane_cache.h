#pragma once

// T29b/T31b: WeMM private-ANE prepared-weight cache identity for explicit
// --ane-quant modes. Pure helpers so cache root/format/key/index separation for
// original/fp16/w8a16/w4a16 is unit-testable without touching the ANE or model files.

#include <cstddef>
#include <string>

#include "ane_quant.h"

namespace ghostane {

struct WemmAnECacheSpec {
  AneQuantMode mode = AneQuantMode::kOriginal;
  std::string requested_quant;   // original | fp16 | w8a16 | w4a16
  std::string cache_root_name;   // wemm-ane-fp16 | wemm-ane-w8a16 | wemm-ane-w4a16 (under --cache-dir)
  std::string format_version;    // manifest/index/cache-key format identity
  std::string manifest_profile;  // ane-fp16 | ane-w8a16 | ane-w4a16+cpu-fp32
  std::string blob_extension;    // .fp16 | .w8a16 | .w4a16
  std::string weight_precision;
  std::string activation_precision;
  std::string weight_quantization;
  std::string weight_storage;
};

// Throws std::invalid_argument for unknown enum values (auto keeps the legacy
// fp16 entry namespace only for the T32 fallback identity).
WemmAnECacheSpec wemm_ane_cache_spec(AneQuantMode mode);

std::string wemm_ane_cache_root(const std::string &cache_dir_option, AneQuantMode mode);
// Original/fp16 keep the exact T28 identity string so existing cache entries
// stay valid. W8A16 and W4A16 additionally name their own cache format.
std::string wemm_ane_index_identity(const std::string &canonical_model_dir, AneQuantMode mode,
                                    const std::string &source_dtype = "");
std::string wemm_ane_index_path(const std::string &cache_dir_option, const std::string &canonical_model_dir,
                                AneQuantMode mode, const std::string &source_dtype = "");
std::string wemm_ane_cache_key(const WemmAnECacheSpec &spec, const std::string &config_sha256,
                               const std::string &weights_sha256, int bucket_tokens,
                               const std::string &source_dtype = "");
// Bytes of the prepared per-kernel cache blob on disk: fp16 raw weight bits for
// original/fp16, int8 qweight + fp16 scales + header for w8a16, packed int4
// qweight + fp16 per-group scales + 24-byte header for w4a16.
std::size_t wemm_ane_cached_weight_bytes(AneQuantMode mode, int input_features, int output_features);

}  // namespace ghostane
