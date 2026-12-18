// Unit tests for T15 high-precision GGUF tensor parsing, namespace mapping and
// cache source-dtype isolation (no model files required).

#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "coreml_cache.h"
#include "gemma_gguf_converter.h"
#include "gguf.h"

namespace fs = std::filesystem;
int g_checks = 0;
int g_failures = 0;

void check(bool condition, const std::string &what) {
  ++g_checks;
  if (condition) {
    std::printf("ok   %s\n", what.c_str());
  } else {
    ++g_failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}

bool has(const std::string &text, const std::string &needle) { return text.find(needle) != std::string::npos; }

void put_u32(std::string &out, std::uint32_t value) {
  for (int shift = 0; shift < 32; shift += 8) out.push_back(static_cast<char>((value >> shift) & 0xFF));
}
void put_u64(std::string &out, std::uint64_t value) {
  for (int shift = 0; shift < 64; shift += 8) out.push_back(static_cast<char>((value >> shift) & 0xFF));
}
void put_string(std::string &out, const std::string &value) {
  put_u64(out, value.size());
  out += value;
}
void put_key_u32(std::string &out, const std::string &key, std::uint32_t value) {
  put_string(out, key);
  put_u32(out, 4);
  put_u32(out, value);
}

struct SyntheticTensor {
  std::string name;
  std::vector<std::uint64_t> dims;
  std::uint32_t type = 1;
  std::uint64_t offset = 0;
};

std::string make_gguf(std::uint64_t tensor_count, const std::string &kv, bool add_tensors,
                      const std::vector<SyntheticTensor> &tensors, std::size_t payload_bytes,
                      const std::string &magic = "GGUF") {
  std::string out = magic;
  put_u32(out, 3);
  put_u64(out, tensor_count);
  put_u64(out, 0);
  (void)kv;
  if (add_tensors) {
    for (const SyntheticTensor &tensor : tensors) {
      put_string(out, tensor.name);
      put_u32(out, static_cast<std::uint32_t>(tensor.dims.size()));
      for (std::uint64_t dim : tensor.dims) put_u64(out, dim);
      put_u32(out, tensor.type);
      put_u64(out, tensor.offset);
    }
  }
  while (out.size() % 32 != 0) out.push_back('\0');
  out.append(payload_bytes, '\0');
  return out;
}

void write_file(const fs::path &path, const std::string &bytes) {
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

void test_namespace_mapping() {
  std::printf("\n[GGUF gemma-embedding2 namespace mapping]\n");
  struct Case { const char *hf; const char *gguf; };
  const Case cases[] = {
      {"language_model.embed_tokens.weight", "token_embd.weight"},
      {"language_model.embedding_projection.weight", "output.weight"},
      {"language_model.norm.weight", "output_norm.weight"},
      {"language_model.ple.per_layer_model_projection.weight", "per_layer_model_proj.weight"},
      {"language_model.ple.per_layer_projection_norm.weight", "per_layer_proj_norm.weight"},
      {"language_model.layers.0.input_layernorm.weight", "blk.0.attn_norm.weight"},
      {"language_model.layers.0.post_attention_layernorm.weight", "blk.0.post_attention_norm.weight"},
      {"language_model.layers.0.pre_feedforward_layernorm.weight", "blk.0.ffn_norm.weight"},
      {"language_model.layers.0.post_feedforward_layernorm.weight", "blk.0.post_ffw_norm.weight"},
      {"language_model.layers.0.ple_block.post_per_layer_input_norm.weight", "blk.0.post_norm.weight"},
      {"language_model.layers.0.ple_block.per_layer_input_gate.weight", "blk.0.inp_gate.weight"},
      {"language_model.layers.0.ple_block.per_layer_projection.weight", "blk.0.proj.weight"},
      {"language_model.layers.0.layer_scalar", "blk.0.layer_output_scale.weight"},
      {"language_model.layers.0.self_attn.q_proj.weight", "blk.0.attn_q.weight"},
      {"language_model.layers.0.self_attn.k_proj.weight", "blk.0.attn_k.weight"},
      {"language_model.layers.0.self_attn.v_proj.weight", "blk.0.attn_v.weight"},
      {"language_model.layers.0.self_attn.o_proj.weight", "blk.0.attn_output.weight"},
      {"language_model.layers.0.self_attn.q_norm.weight", "blk.0.attn_q_norm.weight"},
      {"language_model.layers.0.self_attn.k_norm.weight", "blk.0.attn_k_norm.weight"},
      {"language_model.layers.0.mlp.gate_proj.weight", "blk.0.ffn_gate.weight"},
      {"language_model.layers.0.mlp.up_proj.weight", "blk.0.ffn_up.weight"},
      {"language_model.layers.0.mlp.down_proj.weight", "blk.0.ffn_down.weight"},
      {"language_model.layers.23.layer_scalar", "blk.23.layer_output_scale.weight"},
  };
  bool all = true;
  for (const Case &item : cases) {
    std::string mapped;
    const bool ok = ghostane::gemma_gguf_map_tensor_name(item.hf, &mapped) && mapped == item.gguf;
    if (!ok) std::printf("  mapping mismatch %s -> %s (expected %s)\n", item.hf, mapped.c_str(), item.gguf);
    all = all && ok;
  }
  check(all, "all 23 canonical Gemma tensor patterns map to the observed llama.cpp GGUF names");
  std::string ignored;
  check(!ghostane::gemma_gguf_map_tensor_name("vision_tower.encoder.layers.0.input_layernorm.weight", &ignored) &&
            !ghostane::gemma_gguf_map_tensor_name("language_model.layers.24.layer_scalar", &ignored) &&
            !ghostane::gemma_gguf_map_tensor_name("language_model.layers.00.layer_scalar", &ignored),
        "vision/audio/out-of-range/leading-zero names are not mapped");
}

void test_mmap_parser(const fs::path &temp) {
  std::printf("\n[GGUF read-only mmap tensor region parsing and validation]\n");
  const fs::path valid_path = temp / "valid.gguf";
  std::vector<SyntheticTensor> tensors = {
      {"f32.weight", {4}, 0, 0},
      {"f16.weight", {512, 768}, 1, 32},
      {"bf16.weight", {256}, 30, 8192},
  };
  write_file(valid_path, make_gguf(3, "", true, tensors, 1000000));
  ghostane::gguf::MappedModel model;
  std::string error;
  const bool parsed = ghostane::gguf::read_model(valid_path.string(), &model, &error);
  check(parsed, "valid synthetic GGUF parses read-only: " + error);
  check(model.valid() && model.metadata().version == 3 && model.metadata().tensor_count == 3 &&
            model.tensors().size() == 3 && model.alignment() == 32,
        "header, tensor count and default alignment 32 recorded");
  const auto *f16 = model.find_tensor("f16.weight");
  check(f16 != nullptr && f16->type_name == "F16" && f16->dimensions == std::vector<std::uint64_t>({512, 768}) &&
            f16->byte_size == 512ull * 768ull * 2ull && f16->offset == 32 &&
            f16->absolute_offset == model.tensor_data_offset() + 32,
        "F16 tensor keeps GGUF ne dims, byte size and validated relative/absolute offsets");
  const auto *bf16 = model.find_tensor("bf16.weight");
  check(bf16 != nullptr && bf16->type_name == "BF16" && bf16->byte_size == 512 &&
            model.tensor_bytes(*bf16) != nullptr && model.tensor_bytes(*f16) != nullptr,
        "BF16/F32 high-precision tensor payload pointers resolve inside the read-only mapping");
  {
    ghostane::gguf::MappedModel other;
    check(ghostane::gguf::read_metadata(valid_path.string(), &error).has_value(), "read_metadata remains available");
    ghostane::gguf::MappedModel moved = std::move(model);
    check(moved.valid() && moved.find_tensor("f16.weight") != nullptr, "MappedModel move keeps the mapping alive");
  }

  struct BadCase { const char *label; std::string bytes; std::vector<std::string> needles; };
  std::vector<BadCase> bad;
  bad.push_back({"bad magic", make_gguf(0, "", true, {}, 0, "NOPE"), {"not a GGUF file", "bad magic"}});
  bad.push_back({"truncated header", "GGUF\x03\0\0\0", {"unexpected end of file"}});
  bad.push_back({"misaligned tensor offset",
                 make_gguf(1, "", true, {{"bad_offset.weight", {4}, 0, 4}}, 4096),
                 {"bad_offset.weight", "not aligned"}});
  bad.push_back({"out-of-bounds tensor offset",
                 make_gguf(1, "", true, {{"oob.weight", {4}, 0, 1000000}}, 4096),
                 {"oob.weight", "out of bounds"}});
  bad.push_back({"tensor payload exceeds file",
                 make_gguf(1, "", true, {{"too_big.weight", {512}, 0, 0}}, 1024),
                 {"too_big.weight", "exceeds file size"}});
  bad.push_back({"quantized type rejected",
                 make_gguf(1, "", true, {{"q4.weight", {256}, 12, 0}}, 4096),
                 {"q4.weight", "unsupported ggml type Q4_K", "F32, F16 and BF16"}});
  bad.push_back({"duplicate tensor name",
                 make_gguf(2, "", true, {{"dup.weight", {4}, 0, 0}, {"dup.weight", {4}, 0, 32}}, 4096),
                 {"duplicate GGUF tensor name", "dup.weight"}});
  bad.push_back({"zero dimension",
                 make_gguf(1, "", true, {{"zero.weight", {0}, 0, 0}}, 4096),
                 {"zero.weight", "invalid/overflowing dimension"}});
  int index = 0;
  for (const BadCase &item : bad) {
    const fs::path path = temp / ("bad-" + std::to_string(++index) + ".gguf");
    write_file(path, item.bytes);
    ghostane::gguf::MappedModel bad_model;
    std::string bad_error;
    const bool rejected = !ghostane::gguf::read_model(path.string(), &bad_model, &bad_error);
    bool named = rejected;
    for (const std::string &needle : item.needles) named = named && has(bad_error, needle);
    check(named, std::string(item.label) + " rejected with diagnostic: " + bad_error);
  }

  const fs::path aligned_path = temp / "aligned16.gguf";
  std::string kv;
  put_key_u32(kv, "general.alignment", 16);
  std::string bytes = "GGUF";
  put_u32(bytes, 3);
  put_u64(bytes, 1);
  put_u64(bytes, 1);
  bytes += kv;
  put_string(bytes, "f32.weight");
  put_u32(bytes, 1);
  put_u64(bytes, 4);
  put_u32(bytes, 0);
  put_u64(bytes, 16);
  while (bytes.size() % 16 != 0) bytes.push_back('\0');
  bytes.append(32, '\0');
  write_file(aligned_path, bytes);
  ghostane::gguf::MappedModel aligned;
  error.clear();
  check(ghostane::gguf::read_model(aligned_path.string(), &aligned, &error) && aligned.alignment() == 16 &&
            aligned.tensor_data_offset() % 16 == 0 && aligned.find_tensor("f32.weight") != nullptr,
        "general.alignment=16 is honored for tensor data offset/alignment: " + error);
  struct stat st {};
  check(::stat(valid_path.c_str(), &st) == 0 && st.st_size == static_cast<off_t>(make_gguf(3, "", true, tensors, 1000000).size()),
        "read-only parsing leaves the synthetic GGUF size unchanged");
  check(ghostane::looks_like_gemma_gguf_file(valid_path.string()) && !ghostane::looks_like_gemma_gguf_file(temp.string()) &&
            !ghostane::looks_like_gemma_gguf_file((temp / "absent.gguf").string()),
        "GGUF file detection checks regular file magic and rejects directories/missing paths");
}

void test_cache_isolation(const fs::path &temp) {
  std::printf("\n[GGUF source fingerprint and cache source_dtype isolation]\n");
  const fs::path path = temp / "tiny.gguf";
  write_file(path, "GGUF-ish synthetic bytes");
  ghostane::CoreMlSourceFingerprint first, second;
  std::string error;
  const bool first_ok = ghostane::compute_gemma_gguf_source_fingerprint(path.string(), &first, &error);
  write_file(path, "GGUF-ish synthetic bytes changed");
  const bool second_ok = ghostane::compute_gemma_gguf_source_fingerprint(path.string(), &second, &error);
  check(first_ok && second_ok && first.files.size() == 1 && first.files[0].path == "tiny.gguf" &&
            first.sha256.size() == 64 && first.sha256 != second.sha256 && first.files[0].sha256 != second.files[0].sha256,
        "single-file GGUF fingerprint covers basename/size/SHA-256 and changes with content");
  check(!ghostane::compute_gemma_gguf_source_fingerprint((temp / "missing.gguf").string(), &first, &error) &&
            has(error, "not a regular file"),
        "missing GGUF fingerprint rejected with diagnostic");
  ghostane::CoreMlCacheConfig f16;
  f16.profile = "fp16";
  f16.requested_quant = "original";
  f16.source_dtype = "f16-gguf";
  ghostane::CoreMlCacheConfig bf16 = f16;
  bf16.source_dtype = "bf16-gguf";
  ghostane::CoreMlCacheConfig original = f16;
  original.requested_quant = "fp16";
  const std::string k1 = ghostane::compute_coreml_cache_key(first, f16);
  const std::string k2 = ghostane::compute_coreml_cache_key(first, bf16);
  const std::string k3 = ghostane::compute_coreml_cache_key(first, original);
  check(k1 != k2 && k1 != k3 && k2 != k3, "cache keys isolate source_dtype (f16-gguf/bf16-gguf) and requested_quant");
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const char *tmp = std::getenv("TMPDIR");
  std::string pattern = std::string(tmp ? tmp : "/tmp") + "/ghostane-gguf-unit-XXXXXX";
  std::vector<char> buffer(pattern.begin(), pattern.end());
  buffer.push_back('\0');
  const char *created = ::mkdtemp(buffer.data());
  if (created == nullptr) {
    std::perror("mkdtemp");
    return 2;
  }
  const fs::path temp(created);
  test_namespace_mapping();
  test_mmap_parser(temp);
  test_cache_isolation(temp);
  std::error_code ec;
  fs::remove_all(temp, ec);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
