#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "coreai_bridge.h"
#include "coreml_cache.h"
#include "gemma_text_buckets.h"
#include "json_dom.h"

namespace ghostane {

inline constexpr const char *kCoreAiCacheRootName = "coreai_cache";
inline constexpr const char *kCoreAiCacheFormat = "ghostane-embed-coreai-cache-manifest/1";
inline constexpr const char *kCoreAiManifestName = "manifest.json";
inline constexpr const char *kCoreAiComputeUnits = "neuralEngine";
inline constexpr const char *kCoreAiProfile = "fp16-coreai";
inline constexpr const char *kCoreAiFunctionName = "main";
inline constexpr const char *kCoreAiConverterEnv = "GHOSTANE_COREAI_CONVERTER";
inline constexpr const char *kCoreAiDefaultConverterName = "ghost-ane-coreai-convert";
inline constexpr const char *kCoreAiF16GgufSourceDtype = "f16-gguf";

enum class CoreAiCacheAction {
  kStatus,
  kPrepare,
  kRebuild,
  kClear,
};

enum class CoreAiBucketState {
  kCached,
  kMissing,
  kInvalid,
  kUnknown,
};

const char *coreai_bucket_state_name(CoreAiBucketState state);
const char *coreai_cache_action_name(CoreAiCacheAction action);
bool parse_coreai_cache_action(const std::string &value, CoreAiCacheAction *out);

bool coreai_runtime_supported();
std::string coreai_device_architecture();
std::string coreai_current_os_version();

struct CoreAiConverterResolution {
  bool available = false;
  bool explicit_env = false;
  std::string path;
  std::string source;  // env:GHOSTANE_COREAI_CONVERTER | adjacent:<name> | unavailable
  std::string sha256;  // aggregate over converter executable + coreai-converter/*.py
};

bool resolve_coreai_converter(const std::string &env_override,
                              const std::string &executable_dir,
                              CoreAiConverterResolution *out,
                              std::string *error);
bool resolve_coreai_converter(CoreAiConverterResolution *out, std::string *error);

struct CoreAiCachePaths {
  std::string cache_dir;
  std::string root_dir;
  std::string entry_dir;
  std::string lock_path;
  std::string manifest_path;
  std::string package_dir_name;
  std::string package_path;
  std::string aimodel_filename;
  std::string aimodel_path;
  std::string report_path;
  std::string embeddings_table_path;
};

std::string coreai_bucket_graph_version(const GemmaTextBucket &bucket);
std::string coreai_bucket_basename(const GemmaTextBucket &bucket);
std::string compute_coreai_cache_key(const CoreMlSourceFingerprint &source,
                                     const GemmaTextBucket &bucket,
                                     const std::string &source_dtype);
CoreAiCachePaths coreai_cache_paths(const std::string &cache_dir,
                                    const std::string &cache_key,
                                    const GemmaTextBucket &bucket);

// Returns the EmbeddingGemma 2 F16 GGUF text buckets covered by context_limit
// (0 resolves to 8192, covering all 7 buckets: 64/512/768/3072/4096/6144/8192).
bool select_coreai_buckets(std::size_t requested_ctx,
                           std::vector<GemmaTextBucket> *out_buckets,
                           std::size_t *out_limit,
                           std::string *error);

// Builds the exact 4-input / 1-output tensor contract expected for Core AI
// function 'main' (matching the corresponding Core ML bucket description).
bool coreai_build_bucket_tensor_specs(const GemmaTextBucket &bucket,
                                      GhostaneCoreAiTensorSpec inputs[4],
                                      GhostaneCoreAiTensorSpec *output,
                                      std::string *error);

struct CoreAiCacheManifest {
  std::string format = kCoreAiCacheFormat;
  std::string cache_key;
  std::string source_sha256;
  std::string source_dtype;
  std::string model_name = "embeddinggemma-2";
  std::string function_name;
  std::size_t bucket_tokens = 0;
  std::size_t slots = 0;
  std::string graph_version;
  std::string preferred_compute_unit_kind = kCoreAiComputeUnits;
  bool expect_frequent_reshapes = false;
  std::string coreai_function = kCoreAiFunctionName;
  std::string os_version;
  std::string device_arch;
  std::string converter_sha256;
  std::string aimodel_filename;
  bool aimodel_is_directory = false;
  std::uint64_t aimodel_bytes = 0;
  std::string aimodel_sha256;  // single-file SHA-256 or aggregate for bundle
  std::vector<CoreMlFileDigest> aimodel_files;
  std::string compiled_at;  // RFC3339 UTC
  std::int64_t compile_ms = 0;
};

Json coreai_manifest_to_json(const CoreAiCacheManifest &manifest);
bool coreai_manifest_from_json(const Json &doc, CoreAiCacheManifest *out, std::string *error);

struct CoreAiBucketReport {
  std::size_t tokens = 0;
  CoreAiBucketState state = CoreAiBucketState::kUnknown;
  bool has_bytes = false;
  std::uint64_t bytes = 0;
  std::string compiled_at;
  bool has_compile_ms = false;
  std::int64_t compile_ms = 0;
  std::string reason;
};

struct CoreAiCacheCommandReport {
  bool supported = false;
  std::vector<CoreAiBucketReport> buckets;
};

Json coreai_cache_report_to_json(const CoreAiCacheCommandReport &report);

struct CoreAiLoadResult {
  void *handle = nullptr;  // Owned by caller; release with ghostane_coreai_release.
  CoreAiBucketState initial_state = CoreAiBucketState::kMissing;
  std::string decision;  // hit | miss | invalid
  std::string action;    // load | specialize
  std::string reason;
  CoreAiCachePaths paths;
  std::string cache_key;
  std::uint64_t aimodel_bytes = 0;
  std::string compiled_at;
  std::int64_t compile_ms = 0;
  // Per-attempt timings. compile_ms above describes the saved artifact.
  double validation_ms = 0;
  double conversion_ms = 0;
  double load_ms = 0;
  bool converter_invoked = false;
  bool specialize_invoked = false;
};

// Ensures a single F16 GGUF text bucket is present, specialized persistently on
// its stable .aimodel URL, and loaded (loadFunction("main") + descriptor check).
// When force_rebuild is true, deletes any existing entry and rebuilds from GGUF.
// Thread/process-safe via per-bucket flock outside the replaceable entry dir.
bool coreai_prepare_and_load_bucket(const std::string &cache_dir,
                                    const std::string &gguf_path,
                                    const CoreMlSourceFingerprint &source_fingerprint,
                                    const std::string &source_dtype,
                                    const GemmaTextBucket &bucket,
                                    const CoreAiConverterResolution &converter,
                                    bool force_rebuild,
                                    bool keep_handle,
                                    CoreAiLoadResult *out,
                                    std::string *error);

// Read-only probe for a single bucket (never creates dirs, locks, or writes).
CoreAiBucketReport coreai_inspect_bucket(const std::string &cache_dir,
                                         const CoreMlSourceFingerprint &source_fingerprint,
                                         const std::string &source_dtype,
                                         const GemmaTextBucket &bucket,
                                         const CoreAiConverterResolution &converter,
                                         bool check_system_cache);

// Clears only this model's Core AI managed entry and AIModelCache entries for bucket.
bool coreai_clear_bucket(const std::string &cache_dir,
                         const CoreMlSourceFingerprint &source_fingerprint,
                         const std::string &source_dtype,
                         const GemmaTextBucket &bucket,
                         CoreAiBucketReport *out_report,
                         std::string *error);

// CLI command entrypoint for --coreai-cache status|prepare|rebuild|clear.
// Prints sanitized progress to stderr and a single JSON line to stdout.
int run_coreai_cache_command(CoreAiCacheAction action,
                             const std::string &model_path,
                             const std::string &cache_dir,
                             std::size_t requested_ctx);

}  // namespace ghostane
