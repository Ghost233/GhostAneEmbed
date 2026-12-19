#pragma once

// Content-addressed cache helpers for EmbeddingGemma 2 native audio tower
// conversion (T45b). Pure C++ without Objective-C or Core ML dependencies so
// weight-source keys, generated package manifests and cache invalidation are
// unit-testable against synthetic directories. Runtime conversion itself lives
// in gemma_audio_converter.{h,cpp}; Core ML load/compile orchestration lives in
// gemma_audio.mm.

#include <cstdint>
#include <string>
#include <vector>

#include "coreml_cache.h"

namespace ghostane {

inline constexpr const char *kGemmaAudioConverterVersion = "native-audio-mlprogram-fp16-v1";
inline constexpr const char *kGemmaAudioGeneratedRootName = "audio_generated";
inline constexpr const char *kGemmaAudioCompiledRootName = "coreml_audio";
inline constexpr const char *kGemmaAudioArtifactDirName = "EmbeddingGemma2Audio.mlmodelc";
inline constexpr const char *kGemmaAudioPackageDirName = "EmbeddingGemma2Audio.mlpackage";
inline constexpr const char *kGemmaAudioReportName = "conversion_report.json";

// Cache configuration for both the generated-package layer and the compiled
// Core ML layer. Generation keys pass an empty os_version (the generated
// package is OS-independent); compilation binds the actual OS version through
// compute_coreml_cache_key. converter_version prevents incompatible graph
// encodings from reusing old entries.
CoreMlCacheConfig gemma_audio_cache_config(const std::string &os_version);

// Read-only fingerprint of the official raw safetensors directory (same sorted
// regular-file aggregate scheme as the text raw source). Any change to
// config.json, model.safetensors, tokenizer.json or other source files selects
// a new content-addressed audio cache entry. Never writes to model_dir.
bool compute_gemma_audio_source_fingerprint(const std::string &model_dir, CoreMlSourceFingerprint *out,
                                            std::string *error);

std::string gemma_audio_generated_cache_key(const CoreMlSourceFingerprint &source, const CoreMlCacheConfig &config);
CoreMlCachePaths gemma_audio_generated_cache_paths(const std::string &cache_dir, const std::string &cache_key);
CoreMlCachePaths gemma_audio_compiled_cache_paths(const std::string &cache_dir, const std::string &cache_key);

// Fingerprints the generated EmbeddingGemma2Audio.mlpackage (Manifest.json,
// model.mlmodel, weight.bin) and, when raw_source is non-null, also records the
// raw source file inventory so config/source changes invalidate compiled audio
// entries even if the regenerated package bytes happen to be identical.
bool fingerprint_gemma_audio_compiled_source(const std::string &package_dir,
                                             const CoreMlSourceFingerprint *raw_source,
                                             CoreMlSourceFingerprint *out, std::string *error);

// Unique hidden staging directory below the generated entry directory.
bool prepare_gemma_audio_generation_staging(const CoreMlCachePaths &paths, std::string *staging_dir,
                                            std::string *error);
void discard_gemma_audio_generation_staging(const std::string &staging_dir);

// Publishes a staged generated package + conversion_report.json into the
// content-addressed entry: package assets atomically replace any old files,
// conversion_report.json is recorded as a generated asset, and manifest.json
// is written last via fsync+rename so interrupted/converted artifacts can never
// validate as a hit.
bool publish_gemma_audio_generated_entry(const CoreMlCachePaths &paths, const std::string &staging_dir,
                                         const CoreMlSourceFingerprint &source, const CoreMlCacheConfig &config,
                                         CoreMlCacheManifest *manifest, std::string *error);

// Removes manifest.json first, then generated package/report leftovers.
bool invalidate_gemma_audio_generated_entry(const CoreMlCachePaths &paths, std::string *error);

}  // namespace ghostane
