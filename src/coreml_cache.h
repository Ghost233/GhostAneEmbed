#pragma once

// Content-addressed cache helpers for compiled Core ML model packages (T13a).
// This file deliberately has no Objective-C or Core ML dependency: cache
// directory resolution, weight-source fingerprinting, manifest validation and
// atomic publication are pure C++ and unit-testable against synthetic files.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "json_dom.h"

namespace ghostane {

inline constexpr const char *kCoreMlCacheFormat = "ghostane-embed-coreml-cache-manifest/1";
inline constexpr const char *kCoreMlCacheRootName = "coreml";
inline constexpr const char *kCoreMlManifestName = "manifest.json";
inline constexpr const char *kCoreMlArtifactDirName = "EmbeddingGemma2Text.mlmodelc";

// Cache root precedence: --cache-dir > GHOST_ANE_EMBED_CACHE_DIR > default
// independent user cache ($HOME/Library/Caches/GhostAneEmbed, then passwd home,
// then /tmp/GhostAneEmbed). Inputs are passed explicitly so precedence is unit
// testable without mutating the process environment.
struct CacheDirInputs {
  std::string cli_cache_dir;  // --cache-dir <dir>
  std::string env_cache_dir;  // GHOST_ANE_EMBED_CACHE_DIR
  std::string home;           // $HOME
  std::string passwd_home;    // getpwuid(3) home fallback
};

struct CacheDirResolution {
  std::string path;
  std::string source;  // cli:--cache-dir, env:GHOST_ANE_EMBED_CACHE_DIR, default:...
};

CacheDirResolution resolve_cache_directory(const CacheDirInputs &inputs);

// The configuration that is bound into the cache key and recorded in the
// manifest. Changing any field selects a different compiled cache entry.
struct CoreMlCacheConfig {
  std::string model_name = "embeddinggemma-2";
  std::string function_name = "embed_64";
  std::size_t bucket_tokens = 64;
  std::string compute_units = "cpuAndNeuralEngine";
  std::string profile = "fp16";
  // T28 requested --ane-quant mode (original | fp16). Bound into the cache key
  // and manifest so the two request modes never share compiled entries even
  // when both resolve to the same actual fp16 Core ML execution profile.
  std::string requested_quant = "original";
  // Optional T15/T16a source dtype (f16-gguf, bf16-gguf or q8_0-gguf). Empty for
  // legacy package/safetensors modes to keep their cache keys unchanged; when
  // non-empty it is bound into the key and manifest config.
  std::string source_dtype;
  // Optional converter/graph contract version (T45b audio auto conversion).
  // Empty for legacy text cache keys; when non-empty it is bound into the key
  // and manifest config so incompatible generators never share entries.
  std::string converter_version;
  std::string os_version;
};

struct CoreMlFileDigest {
  std::string path;  // relative path using '/' separators
  std::uint64_t bytes = 0;
  std::string sha256;

  bool operator==(const CoreMlFileDigest &other) const {
    return path == other.path && bytes == other.bytes && sha256 == other.sha256;
  }
};

struct CoreMlSourceFingerprint {
  std::string sha256;  // aggregate over all source files
  std::vector<CoreMlFileDigest> files;
};

struct CoreMlCachePaths {
  std::string cache_dir;
  std::string root_dir;
  std::string entry_dir;
  std::string manifest_path;
  std::string artifact_dir;
};

// Enumerates and hashes every regular file below model_dir read-only, sorted
// by relative path. The model source directory is never modified.
bool compute_coreml_source_fingerprint(const std::string &model_dir,
                                       CoreMlSourceFingerprint *out,
                                       std::string *error);

// Fingerprints an official EmbeddingGemma 2 read-only safetensors source
// directory (config.json, model.safetensors, tokenizer.json and any other
// regular files) using the same sorted-file aggregate scheme.
bool compute_gemma_raw_source_fingerprint(const std::string &model_dir, CoreMlSourceFingerprint *out,
                                          std::string *error);

// Fingerprints one read-only GGUF file (high-precision or Q8_0) by basename, size and
// SHA-256 using the same aggregate scheme as the other source modes.
bool compute_gemma_gguf_source_fingerprint(const std::string &gguf_path, CoreMlSourceFingerprint *out,
                                           std::string *error);

// Fingerprints a read-only MLX affine quantized source directory (config.json,
// model.safetensors, tokenizer.json and any other regular files) using the
// sorted-file aggregate scheme, so any weight/config/tokenizer change selects
// a new cache entry.
bool compute_gemma_mlx_source_fingerprint(const std::string &model_dir, CoreMlSourceFingerprint *out,
                                          std::string *error);

// SHA-256 over format version, source fingerprint, model, function, bucket,
// compute units, actual profile, requested_quant and OS version.
std::string compute_coreml_cache_key(const CoreMlSourceFingerprint &source,
                                     const CoreMlCacheConfig &config);

CoreMlCachePaths coreml_cache_paths(const std::string &cache_dir, const std::string &cache_key);

struct CoreMlCacheManifest {
  std::string format = kCoreMlCacheFormat;
  std::string cache_key;
  std::string created_at;
  CoreMlSourceFingerprint source;
  CoreMlCacheConfig config;
  std::string artifact_directory = kCoreMlArtifactDirName;
  std::vector<CoreMlFileDigest> artifact_files;
  std::uint64_t artifact_bytes = 0;
  // Optional generated source assets (T14 raw conversion): relative paths
  // below entry_dir (EmbeddingGemma2Text.mlpackage/..., embeddings.bf16,
  // tokenizer.json, conversion_report.json). Empty for package-mode caches.
  std::vector<CoreMlFileDigest> generated_files;
};

Json coreml_manifest_to_json(const CoreMlCacheManifest &manifest);
bool coreml_manifest_from_json(const Json &document, CoreMlCacheManifest *out, std::string *error);

// Scans and hashes the regular files of a compiled .mlmodelc directory.
bool scan_coreml_artifact(const std::string &artifact_dir,
                          std::vector<CoreMlFileDigest> *files,
                          std::uint64_t *total_bytes,
                          std::string *error);

bool build_coreml_cache_manifest(const CoreMlSourceFingerprint &source,
                                 const CoreMlCacheConfig &config,
                                 const std::string &artifact_dir,
                                 CoreMlCacheManifest *out,
                                 std::string *error);
// T45b overload used by non-text compiled artifacts (audio .mlmodelc): the
// manifest records the explicit artifact directory name and validation checks
// it against the selected CoreMlCachePaths artifact directory.
bool build_coreml_cache_manifest(const CoreMlSourceFingerprint &source,
                                 const CoreMlCacheConfig &config,
                                 const std::string &artifact_dir,
                                 const std::string &artifact_directory,
                                 CoreMlCacheManifest *out,
                                 std::string *error);

enum class CoreMlCacheValidation { kHit, kMiss, kInvalid };

// Hit only when manifest.json parses, matches the expected source fingerprint
// and cache configuration, and every recorded artifact file exists as a
// regular file with the recorded byte size and SHA-256. A miss means no
// usable entry exists yet; invalid means an existing entry failed validation
// and must be rebuilt rather than reused. `reason` is always informative.
CoreMlCacheValidation validate_coreml_cache_entry(const CoreMlCachePaths &paths,
                                                  const CoreMlSourceFingerprint &source,
                                                  const CoreMlCacheConfig &config,
                                                  std::string *reason);

// Creates the content-addressed entry directory and returns a unique hidden
// staging artifact path inside it. Compilation copies into this staging path;
// nothing is visible at artifact_dir until publish_coreml_cache_entry.
bool prepare_coreml_staging_path(const CoreMlCachePaths &paths,
                                 std::string *staging_artifact_path,
                                 std::string *error);

// Atomically replaces the compiled artifact directory (moving any old
// directory aside briefly, then cleaning it up) and writes manifest.json via a
// temporary file, fsync and rename. On failure the previous entry is restored
// where possible and `error` describes the cache path and cause.
bool publish_coreml_cache_entry(const CoreMlCachePaths &paths,
                                const std::string &staged_artifact_dir,
                                const CoreMlCacheManifest &manifest,
                                std::string *error);

void discard_coreml_staging(const std::string &staging_artifact_path);

// Marks an existing prepared cache entry unusable by removing manifest.json
// first (so an interruption cannot leave it valid) and then the compiled
// artifact directory. Absent entries are a no-op. Used when preparation fails
// or a cached model cannot be loaded so an incomplete pack is never left
// marked valid.
bool invalidate_coreml_cache_entry(const CoreMlCachePaths &paths, std::string *error);

bool write_coreml_manifest_atomic(const std::string &manifest_path,
                                  const CoreMlCacheManifest &manifest,
                                  std::string *error);

}  // namespace ghostane
