#pragma once

// Native EmbeddingGemma 2 GGUF (F16 / BF16 / F32 high-precision, Q8_0 for T16a,
// K-quant Q2_K/Q3_K/Q4_K/Q5_K/Q6_K for T16b and per-tensor mixed UD sources
// with IQ4_NL/IQ4_XS for T16c) -> Core ML ML
// Program converter. Parses the GGUF tensor namespace read-only through
// gguf::MappedModel, maps llama.cpp gemma-embedding2 tensor names and reversed
// GGUF dimensions to the canonical Hugging Face layout, reuses the shared T14
// graph/writer and emits an embed_64 package + external embeddings.bf16 +
// conversion_report.json without invoking Python.

#include <string>
#include <vector>

#include "coreml_cache.h"
#include "gemma_safetensors_converter.h"

namespace ghostane {

namespace gguf {
class MappedModel;
}

// Maps one canonical EmbeddingGemma 2 tensor name to the GGUF
// gemma-embedding2 namespace. Returns false for names outside the text trunk
// (vision/audio/projector extras are not part of T15).
bool gemma_gguf_map_tensor_name(const std::string &canonical_name, std::string *gguf_name);

// True when path is a regular file beginning with the GGUF magic.
bool looks_like_gemma_gguf_file(const std::string &path);

// Read-only validation before serving: GGUF tensor region/alignment/bounds,
// architecture metadata, full EmbeddingGemma 2 text-trunk inventory (names,
// shapes, allowed source types) and embedded gemma4 tokenizer metadata. Errors
// name the offending tensor/file and expected/actual shape or type.
bool validate_gemma_gguf_file(const std::string &path, std::string *error);

// Reports the actual source dtype. Legacy llama-quantize sources keep the
// embedding-table nominal name ("f16-gguf", "bf16-gguf", "f32-gguf", "q8_0-gguf",
// "q2_k-gguf", "q3_k-gguf", "q4_k-gguf", "q5_k-gguf" or "q6_k-gguf").
// Dynamic importance-matrix (Unsloth UD) recipes report every actual
// non-empty per-tensor type in canonical order as
// "ud-mixed-<types>-gguf" (for example
// "ud-mixed-f32+q4_k+q5_k+q6_k+q8_0-gguf").
bool gemma_gguf_source_dtype(const std::string &path, std::string *source_dtype, std::string *error);

// Pure composition helper used by gemma_gguf_source_dtype and unit tests.
// Returns an empty string when the model has no supported embedding table.
std::string gemma_gguf_compose_source_dtype(const gguf::MappedModel &model);

// Generates EmbeddingGemma2Text.mlpackage/, embeddings.bf16 and
// conversion_report.json into output_dir from a read-only GGUF file.
bool generate_gemma_gguf_coreml_package(const std::string &gguf_path, const std::string &output_dir,
                                        const CoreMlSourceFingerprint *source_fingerprint,
                                        GemmaPackageReport *report, std::string *error);

// T54c1: generates one additional fixed-bucket text function package (for
// example embed_512, 16 slots for paired multimodal rows) from the same
// read-only GGUF source, using the shared graph builder. output_dir receives
// <package_dir_name>/, conversion_report.json; embeddings.bf16 is not needed
// by the text engine (the primary trunck table remains authoritative).
bool generate_gemma_gguf_text_bucket_package(const std::string &gguf_path, const std::string &output_dir,
                                             int bucket_tokens, int slots, const std::string &function_name,
                                             const std::string &package_dir_name,
                                             const CoreMlSourceFingerprint *source_fingerprint,
                                             GemmaPackageReport *report, std::string *error);

}  // namespace ghostane
