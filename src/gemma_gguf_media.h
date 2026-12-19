#pragma once

// T54c1: pairing metadata for EmbeddingGemma 2 GGUF text packs with companion
// vision/audio media packages. Pure C++ (no Core ML / Objective-C) so the
// paired weight-source inventory and GGUF multimodal text-bucket cache keys
// are unit-testable without model assets.
//
// - gemma_companion_media_weight_sources appends canonical relative-file
//   digests for each available media tower to the text weight_source_files
//   list. The resulting aggregate IndexSignature covers the GGUF-converted
//   text trunk AND every paired tower, so changing either tower alone changes
//   the signature; labels use stable modality prefixes, never absolute paths.
// - gemma_gguf_media_text_bucket_cache_key isolates lazily generated GGUF
//   embed_512 text-bucket artifacts by GGUF source fingerprint, source dtype,
//   function/bucket and slot layout.

#include <string>
#include <utility>
#include <vector>

#include "coreml_cache.h"
#include "gemma_audio.h"
#include "gemma_vision.h"

namespace ghostane {

inline constexpr const char *kGemmaGgufMediaTextBucketFunction = "embed_512";
inline constexpr int kGemmaGgufMediaTextBucketTokens = 512;
inline constexpr int kGemmaGgufMediaTextBucketSlots = 16;
inline constexpr const char *kGemmaGgufMediaTextBucketPackageName = "EmbeddingGemma2Text512.mlpackage";
inline constexpr const char *kGemmaGgufMediaTextBucketArtifactName = "EmbeddingGemma2Text512.mlmodelc";
inline constexpr const char *kGemmaGgufMediaTextRootName = "gguf_text512";

// Appends sorted (canonical label, SHA-256 hex) pairs for available vision and
// audio companion towers. Vision contributes every regular file of its
// package plus the position table; audio contributes every regular file of
// its package. Unavailable towers contribute nothing. Never writes to any
// source path.
bool gemma_companion_media_weight_sources(const GemmaVisionResources &vision,
                                          const GemmaAudioResources &audio,
                                          std::vector<std::pair<std::string, std::string>> *components,
                                          std::string *error);

// Content-addressed key for the lazily generated GGUF multimodal text bucket.
std::string gemma_gguf_media_text_bucket_cache_key(const CoreMlSourceFingerprint &source,
                                                   const std::string &source_dtype,
                                                   const std::string &function_name,
                                                   int bucket_tokens, int slots);

// Cache directory below cache_dir for one generated GGUF text bucket key.
std::string gemma_gguf_media_text_bucket_dir(const std::string &cache_dir, const std::string &key);

}  // namespace ghostane
