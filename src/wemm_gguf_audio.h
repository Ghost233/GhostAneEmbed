#pragma once

// T44b: native read-only importer for WeMM-Embedding-Omni-0.9B audio GGUF
// projection resources (official llama.cpp-style audio.gguf with
// general.architecture="wemm_audio"). The GGUF file is opened read-only by
// gguf::MappedModel; metadata `wemm.audio.config` (JSON) and
// `wemm.audio.protocol` identify the Whisper-30/Q-Former v1 audio tower, and
// exactly 244 tensors under `a.*` (qformer.bert compacted to qf.) decode into
// the canonical model.audio.* FP32 view used by WemmAudioTower. No vision
// resource is read, required or implied.

#include <cstdint>
#include <string>
#include <vector>

#include "gguf.h"
#include "json_dom.h"

namespace ghostane {

struct WemmGgufAudioTensorMapping {
  std::string canonical;                       // canonical model.audio.* name
  std::string gguf;                            // official audio.gguf tensor name (a.*)
  std::vector<std::int64_t> canonical_shape;   // canonical row-major shape
  std::vector<std::uint64_t> gguf_shape;       // GGUF ne order dimensions
  bool auxiliary = false;                      // bias/norm/q_tokens: high precision only
};

const std::vector<WemmGgufAudioTensorMapping> &wemm_gguf_audio_tensor_mappings();
const WemmGgufAudioTensorMapping *wemm_gguf_audio_find_by_canonical(const std::string &canonical);
const WemmGgufAudioTensorMapping *wemm_gguf_audio_find_by_gguf(const std::string &gguf_name);

// True when general.architecture names the official WeMM audio resource.
bool wemm_gguf_audio_metadata_is_candidate(const gguf::Metadata &metadata);

// Validates wemm.audio.protocol + wemm.audio.config geometry (same Whisper
// 12x768 + 2-layer Q-Former 768->1024 contract as the safetensors directory).
// Does not read tensor payloads; mismatched architecture/protocol/config are
// rejected with diagnostics naming the offending field.
bool wemm_gguf_audio_parse_config(const gguf::Metadata &metadata, std::string *error);

// Full read-only validation before loading: metadata/config plus the exact
// 244-tensor audio inventory with per-tensor shapes, allowed dtypes and
// finite decode coverage. Missing, extra/non-audio/vision tensors and shape or
// dtype mismatches are rejected naming the tensor.
bool wemm_gguf_audio_validate_model(const gguf::MappedModel &model, std::string *error);
bool validate_wemm_gguf_audio_file(const std::string &path, std::string *error);

// Actual source dtype summary from mapped tensor types: high-precision packs
// report f16-gguf / bf16-gguf / f32-gguf / f16+bf16-gguf; quantized packs add
// their sorted unique quantized types. F16 weights plus F32 biases/norms
// report f16-gguf (matching the T26 convention).
std::string wemm_gguf_audio_source_dtype(const gguf::MappedModel &model);

// Decodes one mapped audio tensor from the read-only mmap into canonical
// row-major FP32 values. Applies the same dequantization helper as the T26
// text importer and rejects non-finite values naming the tensor.
bool wemm_gguf_audio_decode_tensor(const gguf::MappedModel &model, const WemmGgufAudioTensorMapping &mapping,
                                   std::vector<float> *out, std::string *error);

// Reproducible manifest JSON for evidence: format, architecture, protocol,
// source dtype, tensor type counts and the complete canonical<->GGUF mapping.
Json wemm_gguf_audio_manifest_details(const gguf::MappedModel &model);

}  // namespace ghostane
