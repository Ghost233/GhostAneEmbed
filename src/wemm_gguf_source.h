#pragma once

// T26: native read-only importer for WeMM-Embedding-Omni-0.9B GGUF text packs
// (llama.cpp qwen35 language files such as language-Q6_K.gguf). The GGUF file
// is memory-mapped O_RDONLY/PROT_READ/MAP_PRIVATE by gguf::MappedModel; no
// Python, llama.cpp runtime or writable source file is involved. Parsed qwen35
// metadata defines the WemmConfig, tokenizer.ggml.* metadata defines the native
// WeMM tokenizer, and each source tensor is exposed through the existing
// WemmWeightSource logical canonical HF-name view. Per-tensor quantized
// tensors (Q8_0/Q2_K..Q6_K) reuse gguf::q8_0_dequantize/
// gguf::k_quant_dequantize; high-precision F16/BF16/F32 tensors (including the
// unquantized attention/GDN tensors of a quantized pack) are widened directly.

#include <cstdint>
#include <string>
#include <vector>

#include "gguf.h"
#include "json_dom.h"

namespace ghostane {

struct WemmConfig;

// Per-tensor llama.cpp qwen35 -> canonical WeMM tensor mapping and semantic
// transform required to recover the values the official checkpoint expresses.
struct WemmGgufTensorMapping {
  enum class Transform {
    kNone,               // direct copy (linear/GDN/attention matrices, aux values)
    kPlusOneSubtract,    // GGUF stores 1 + weight for Qwen3_5RMSNorm; canonical weight = v - 1
    kNegExpALogToLog,    // GGUF ssm_a stores -exp(A_log); canonical A_log = log(-v)
  };
  std::string canonical;                 // model.language_model.* canonical name
  std::string gguf;                      // llama.cpp qwen35 tensor name
  std::vector<std::int64_t> canonical_shape;  // canonical row-major shape
  std::vector<std::uint64_t> gguf_shape;      // GGUF ne order dimensions
  Transform transform = Transform::kNone;
  bool auxiliary = false;  // 1-D norm/bias/A_log or conv1d: high precision only
};

const std::vector<WemmGgufTensorMapping> &wemm_gguf_tensor_mappings();
const WemmGgufTensorMapping *wemm_gguf_find_by_canonical(const std::string &canonical);
const WemmGgufTensorMapping *wemm_gguf_find_by_gguf(const std::string &gguf_name);

// True when metadata identifies a WeMM GGUF language pack candidate
// (general.architecture=="qwen35"; validation then requires wemm.* / geometry /
// tokenizer / exact text-trunk inventory).
bool wemm_gguf_metadata_is_candidate(const gguf::Metadata &metadata);

// True when path names a regular file (a GGUF text-pack source, as opposed to a
// WeMM safetensors model directory).
bool wemm_gguf_path_is_file(const std::string &path);

// Parses qwen35.* + wemm.embedding_token_id metadata into the canonical WeMM
// 0.9B WemmConfig and validates geometry, layer pattern, pooling contract and
// fixed 0.9B serving fields. Does not read tensor payloads.
bool wemm_gguf_parse_config(const gguf::Metadata &metadata, WemmConfig *out, std::string *error);

// Reads and parses the config metadata from a read-only GGUF file.
bool wemm_gguf_load_config(const std::string &path, WemmConfig *out, std::string *error);

// Full read-only validation before serving: GGUF header/tensors (MappedModel),
// qwen35 WeMM config, tokenizer.ggml.* metadata (<embedding> id agreement),
// exact 320-tensor text-trunk inventory, shapes and per-tensor supported types.
// Missing, extra/non-text (vision/audio/media) tensors and invalid layouts are
// rejected with diagnostics naming the tensor.
bool validate_wemm_gguf_file(const std::string &path, std::string *error);

// Actual source dtype summary derived from tensor types:
//   quantized pack: sorted unique quantized types joined with '+', e.g.
//     "q8_0-gguf", "q6_k-gguf", "q4_k+q6_k-gguf";
//   high-precision pack: "f16-gguf" / "bf16-gguf" / "f16+bf16-gguf" / "f32-gguf".
std::string wemm_gguf_source_dtype(const gguf::MappedModel &model);

// Validates one mapped GGUF tensor (shape and per-tensor allowed type:
// high-precision F16/BF16/F32 for aux/norm/conv; plus Q8_0/Q2_K..Q6_K for 2-D weights).
bool wemm_gguf_validate_tensor(const WemmGgufTensorMapping &mapping, const gguf::TensorInfo &info,
                               std::string *error);

// Exact text-trunk inventory: rejects any extra/non-text tensor first, then
// missing, wrong-shape or wrong-type mapped tensors.
bool wemm_gguf_validate_inventory(const gguf::MappedModel &model, std::string *error);

// Decodes one mapped tensor from the read-only mmap into logical canonical FP32
// values (dequantizing Q8_0/K per block and applying the per-tensor transform).
bool wemm_gguf_decode_tensor(const gguf::MappedModel &model, const WemmGgufTensorMapping &mapping,
                             std::vector<float> *out, std::string *error);

// Generic read-only GGUF tensor payload decode into GGUF ne/row-major FP32 for
// one tensor descriptor (F32/F16/BF16 widened, Q8_0/K-quant block decoded). The
// caller has already validated shape and allowed type. Shared by the text-pack
// importer above and the T44b WeMM audio GGUF resource importer.
bool wemm_gguf_decode_raw_tensor(const gguf::TensorInfo &info, const std::uint8_t *data,
                                 std::vector<float> *out, std::string *error);

// Manifest JSON details for reproducible evidence: format, architecture,
// source_dtype, tensor type counts and the complete canonical<->GGUF mapping.
Json wemm_gguf_manifest_details(const gguf::MappedModel &model);

}  // namespace ghostane
