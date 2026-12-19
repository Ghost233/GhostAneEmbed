#pragma once

// T44a: native read-only importer for the WeMM-Embedding-Omni-0.9B GGUF vision
// projection resource (llama.cpp mmproj.gguf: general.architecture=clip,
// general.type=mmproj, clip.has_vision_encoder=true, clip.projector_type=
// qwen3vl_merger). The file is memory-mapped O_RDONLY/PROT_READ/MAP_PRIVATE
// by gguf::MappedModel; no Python, llama.cpp runtime or writable source file is
// involved. The 154 raw GGUF vision tensors map onto the same 153 canonical
// Qwen3.5 vision tower + spatial merger tensors used by the safetensors path:
//   v.blk.N.*        -> model.visual.blocks.N.*
//   v.patch_embd.*   -> model.visual.patch_embed.proj.* (temporal slices
//                       v.patch_embd.weight + v.patch_embd.weight.1 interleaved)
//   v.position_embd  -> model.visual.pos_embed.weight
//   v.post_ln.*      -> model.visual.merger.norm.*
//   mm.0.* / mm.2.*  -> model.visual.merger.linear_fc1/linear_fc2.*
// Per-tensor quantization is decoded through the shared gguf::q8_0_dequantize /
// gguf::k_quant_dequantize blocks; high-precision F32/F16/BF16 tensors widen
// directly. Single file, single model: a vision mmproj is only valid paired
// with a separate qwen35 language GGUF text pack.

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "gguf.h"
#include "json_dom.h"

namespace ghostane {

struct WemmGgufVisionTensorMapping {
  enum class Kind {
    kMatrix,     // 2-D linear projection weight; may be Q8_0/K-quant per tensor
    kAuxiliary,  // 1-D bias/norm; high precision only
    kPosition,   // 2-D absolute position table; high precision only
    kPatchConv,  // 4-D Conv3d patch embedding, split into two GGUF temporal tensors
  };
  std::string canonical;                  // canonical safetensors-equivalent name
  std::string gguf;                       // primary llama.cpp clip tensor name
  std::string gguf_secondary;             // second temporal slice for kPatchConv only
  std::vector<std::int64_t> canonical_shape;  // canonical row-major shape
  std::vector<std::uint64_t> gguf_shape;      // GGUF ne order dimensions
  Kind kind = Kind::kAuxiliary;
  bool quantizable = false;
};

const std::vector<WemmGgufVisionTensorMapping> &wemm_vision_gguf_tensor_mappings();
const WemmGgufVisionTensorMapping *wemm_vision_gguf_find_by_canonical(const std::string &canonical);
const WemmGgufVisionTensorMapping *wemm_vision_gguf_find_by_gguf(const std::string &gguf_name);

// True when metadata identifies a llama.cpp clip mmproj container (architecture
// clip + general.type mmproj). An audio.gguf (general.architecture=wemm_audio)
// or a qwen35 text pack is not a vision mmproj candidate.
bool wemm_vision_gguf_metadata_is_candidate(const gguf::Metadata &metadata);

// Validates the clip/qwen3vl_merger WeMM-0.9B vision geometry and preprocessing
// metadata (projection/image/patch/embedding/FFN/block/head sizes, merge size,
// GELU, LayerNorm epsilon, image_mean/std [0.5,0.5,0.5], no deepstack layers).
bool wemm_vision_gguf_validate_metadata(const gguf::Metadata &metadata, std::string *error);

// Full read-only validation before any ANE work: GGUF mmap header/tensors,
// clip metadata, exact 153-mapping/154-GGUF vision inventory (missing, extra
// audio/text tensors, wrong shapes, duplicate names and unsupported types are
// rejected with diagnostics naming the tensor).
bool validate_wemm_vision_gguf_file(const std::string &path, std::string *error);

// Actual source dtype summary derived from every tensor type: quantized types
// first (ascending type code) then high precision types, suffixed -mmproj,
// e.g. "f16+f32-mmproj", "q8_0+f16+f32-mmproj",
// "q4_k+q6_k+f16+f32-mmproj".
std::string wemm_vision_gguf_source_dtype(const gguf::MappedModel &model);

// Per-tensor type/shape validation: 2-D matrix weights allow F32/F16/BF16 plus
// Q8_0/Q2_K..Q6_K; biases/norms, position table and patch Conv3d weights must
// remain high precision F32/F16/BF16.
bool wemm_vision_gguf_validate_tensor(const WemmGgufVisionTensorMapping &mapping,
                                      const gguf::TensorInfo &info, std::string *error);

// Decodes one canonical tensor from the read-only mmap into FP32 values in
// canonical row-major order (dequantizing Q8_0/K blocks per tensor; patch
// Conv3d reads v.patch_embd.weight and .1 and interleaves temporal slices into
// canonical [768,3,2,16,16]). Rejects non-finite decoded values.
bool wemm_vision_gguf_decode_tensor(const gguf::MappedModel &model,
                                    const WemmGgufVisionTensorMapping &mapping,
                                    std::vector<float> *out, std::string *error);

// Reproducible manifest JSON: format, architecture/type, projector_type,
// source_dtype, tensor_type_counts, canonical/GGUF counts and full mapping.
Json wemm_vision_gguf_manifest_details(const gguf::MappedModel &model);

}  // namespace ghostane
