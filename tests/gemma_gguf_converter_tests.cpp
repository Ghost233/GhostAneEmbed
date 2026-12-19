// Unit tests for T15/T16a/T16b GGUF tensor parsing (high-precision, Q8_0 and
// K-quant Q2_K/Q3_K/Q4_K/Q5_K/Q6_K block decode), namespace mapping and cache
// source-dtype isolation (no model files).

#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include "coreml_cache.h"
#include "gemma_gguf_converter.h"
#include "gguf.h"
#include "t16b_k_quant_golden.h"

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
  bad.push_back({"unknown quantized type Q8_1 rejected",
                 make_gguf(1, "", true, {{"q8_1.weight", {256}, 9, 0}}, 4096),
                 {"q8_1.weight", "unsupported ggml type Q8_1", "code 9",
                  "F32, F16, BF16, Q8_0 and K-quant Q2_K, Q3_K, Q4_K, Q5_K, Q6_K"}});
  bad.push_back({"unsupported quantized type Q8_K rejected",
                 make_gguf(1, "", true, {{"q8_k.weight", {256}, 15, 0}}, 4096),
                 {"q8_k.weight", "unsupported ggml type Q8_K", "code 15",
                  "F32, F16, BF16, Q8_0 and K-quant Q2_K, Q3_K, Q4_K, Q5_K, Q6_K"}});
  bad.push_back({"Q8_0 block alignment (ne[0] not multiple of 32) rejected",
                 make_gguf(1, "", true, {{"q8_align.weight", {48}, 8, 0}}, 4096),
                 {"q8_align.weight", "Q8_0 block alignment", "ne[0]=48", "multiple of 32"}});
  bad.push_back({"Q8_0 byte size overflow rejected",
                 make_gguf(1, "", true, {{"q8_huge.weight", {32, 576460752303423487ull}, 8, 0}}, 4096),
                 {"q8_huge.weight", "Q8_0 byte size overflows"}});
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
  ghostane::CoreMlCacheConfig q8 = f16;
  q8.source_dtype = "q8_0-gguf";
  const std::string k4 = ghostane::compute_coreml_cache_key(first, q8);
  std::vector<std::string> keys = {k1, k2, k3, k4};
  for (const char *dtype : {"f32-gguf", "q2_k-gguf", "q3_k-gguf", "q4_k-gguf", "q5_k-gguf", "q6_k-gguf"}) {
    ghostane::CoreMlCacheConfig config = f16;
    config.source_dtype = dtype;
    keys.push_back(ghostane::compute_coreml_cache_key(first, config));
  }
  std::set<std::string> unique(keys.begin(), keys.end());
  check(unique.size() == keys.size(),
        "cache keys isolate every source_dtype (f16/bf16/f32/q8_0/q2_k/q3_k/q4_k/q5_k/q6_k-gguf) and requested_quant");
}

std::vector<std::uint8_t> make_q8_block(std::uint16_t scale_bits, const std::array<int, 32> &quants) {
  std::vector<std::uint8_t> block(34);
  block[0] = static_cast<std::uint8_t>(scale_bits & 0xffu);
  block[1] = static_cast<std::uint8_t>(scale_bits >> 8);
  for (int i = 0; i < 32; ++i) block[2 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(quants[i]));
  return block;
}

void test_q8_0_block_codec() {
  std::printf("\n[Q8_0 block decode: FP16 scale d + 32 x int8 qs]\n");
  std::array<int, 32> quants{};
  for (int i = 0; i < 32; ++i) quants[i] = (i % 2 == 0 ? 1 : -1) * (i * 4 + 1);
  quants[0] = 0;
  quants[1] = 127;
  quants[2] = -128;
  const std::vector<std::uint8_t> block = make_q8_block(0x3800u, quants);  // d = 0.5
  std::array<float, 32> decoded{};
  std::string error;
  const bool ok = ghostane::gguf::q8_0_decode_block(block.data(), decoded.data(), &error);
  check(ok, "synthetic padded Q8_0 block decodes: " + error);
  bool exact = ok;
  for (int i = 0; i < 32; ++i) {
    const float expected = 0.5f * static_cast<float>(quants[i]);
    if (decoded[static_cast<std::size_t>(i)] != expected) exact = false;
  }
  check(exact, "decoded values equal d * qs exactly for 0, +127, -128 and mixed signs");

  std::vector<std::uint8_t> two_blocks = make_q8_block(0x3c00u, quants);  // d = 1.0
  std::array<int, 32> second{};
  for (int i = 0; i < 32; ++i) second[i] = 31 - i;
  const std::vector<std::uint8_t> block2 = make_q8_block(0x3400u, second);  // d = 0.25
  two_blocks.insert(two_blocks.end(), block2.begin(), block2.end());
  std::vector<float> values;
  error.clear();
  const bool dequant_ok = ghostane::gguf::q8_0_dequantize(two_blocks.data(), two_blocks.size(), 64, &values, &error);
  bool two_exact = dequant_ok && values.size() == 64;
  for (int i = 0; two_exact && i < 32; ++i) {
    if (values[static_cast<std::size_t>(i)] != static_cast<float>(quants[i])) two_exact = false;
    if (values[static_cast<std::size_t>(32 + i)] != 0.25f * static_cast<float>(second[i])) two_exact = false;
  }
  check(two_exact, "two-block Q8_0 payload dequantizes in GGUF row-major order with per-block scales");
  error.clear();
  check(ghostane::gguf::q8_0_validate(two_blocks.data(), two_blocks.size(), 64, &error), "finite scales validate: " + error);

  const std::vector<std::uint8_t> zero_block = make_q8_block(0x0000u, {});  // d = 0, all-zero qs
  error.clear();
  check(ghostane::gguf::q8_0_dequantize(zero_block.data(), zero_block.size(), 32, &values, &error) &&
            values.size() == 32 && values[31] == 0.0f && std::isfinite(values[0]),
        "zero scale block is finite and dequantizes to zeros");

  const std::uint16_t bad_scales[] = {0x7c00u, 0xfc00u, 0x7e00u, 0xfe00u};
  for (const std::uint16_t bits : bad_scales) {
    const std::vector<std::uint8_t> bad_block = make_q8_block(bits, quants);
    std::array<float, 32> raw{};
    error.clear();
    const bool decode_rejected = !ghostane::gguf::q8_0_decode_block(bad_block.data(), raw.data(), &error) &&
                                 has(error, "non-finite Q8_0 scale");
    std::vector<float> raw_values;
    error.clear();
    const bool dequant_rejected = !ghostane::gguf::q8_0_dequantize(bad_block.data(), bad_block.size(), 32, &raw_values, &error) &&
                                  has(error, "non-finite Q8_0 scale") && has(error, "block 0");
    error.clear();
    const bool validate_rejected = !ghostane::gguf::q8_0_validate(bad_block.data(), bad_block.size(), 32, &error) &&
                                   has(error, "non-finite Q8_0 scale");
    char label[96];
    std::snprintf(label, sizeof(label), "non-finite FP16 scale 0x%04x is rejected by decode/dequantize/validate", bits);
    check(decode_rejected && dequant_rejected && validate_rejected, label);
  }
  {
    std::vector<std::uint8_t> bad_second = two_blocks;
    bad_second[34] = 0x01;
    bad_second[35] = 0x7e;
    error.clear();
    check(!ghostane::gguf::q8_0_validate(bad_second.data(), bad_second.size(), 64, &error) &&
              has(error, "block 1"),
          "non-finite scale in a later block names block 1: " + error);
  }
  {
    std::vector<float> out;
    error.clear();
    check(!ghostane::gguf::q8_0_dequantize(two_blocks.data(), two_blocks.size(), 33, &out, &error) &&
              has(error, "multiple of 32"),
          "Q8_0 element count not divisible by 32 is rejected: " + error);
    error.clear();
    check(!ghostane::gguf::q8_0_dequantize(two_blocks.data(), two_blocks.size() - 1, 64, &out, &error) &&
              has(error, "payload"),
          "truncated Q8_0 payload is rejected: " + error);
  }
}

void test_q8_0_gguf_parser(const fs::path &temp) {
  std::printf("\n[Q8_0 read-only mmap tensor parsing, boundaries and rejection]\n");
  std::array<int, 32> quants{};
  for (int i = 0; i < 32; ++i) quants[i] = (i % 2 == 0 ? 1 : -1) * (i + 1);
  const std::vector<std::uint8_t> block0 = make_q8_block(0x3800u, quants);  // 0.5
  std::array<int, 32> q2{};
  for (int i = 0; i < 32; ++i) q2[i] = i - 16;
  const std::vector<std::uint8_t> block1 = make_q8_block(0x3c00u, q2);  // 1.0
  const std::size_t payload_size = 4096;
  std::string bytes = make_gguf(1, "", true, {{"q8.weight", {64}, 8, 0}}, payload_size);
  const std::size_t data_start = bytes.size() - payload_size;
  std::memcpy(bytes.data() + data_start, block0.data(), block0.size());
  std::memcpy(bytes.data() + data_start + 34, block1.data(), block1.size());
  const fs::path valid = temp / "q8-valid.gguf";
  write_file(valid, bytes);
  ghostane::gguf::MappedModel model;
  std::string error;
  const bool parsed = ghostane::gguf::read_model(valid.string(), &model, &error);
  check(parsed, "Q8_0 synthetic GGUF parses read-only: " + error);
  const ghostane::gguf::TensorInfo *info = parsed ? model.find_tensor("q8.weight") : nullptr;
  check(info != nullptr && info->type_name == "Q8_0" && info->byte_size == 68 && info->dimensions == std::vector<std::uint64_t>({64}) &&
            info->absolute_offset == model.tensor_data_offset(),
        "Q8_0 tensor records type, GGUF ne dims, 2 blocks x 34 bytes and validated absolute offset");
  if (info != nullptr) {
    const std::uint8_t *mapped = model.tensor_bytes(*info);
    std::vector<float> values;
    error.clear();
    const bool ok = mapped != nullptr &&
                    ghostane::gguf::q8_0_dequantize(mapped, info->byte_size, 64, &values, &error);
    bool exact = ok && values.size() == 64;
    for (int i = 0; exact && i < 32; ++i) {
      if (values[static_cast<std::size_t>(i)] != 0.5f * static_cast<float>(quants[i])) exact = false;
      if (values[static_cast<std::size_t>(32 + i)] != static_cast<float>(q2[i])) exact = false;
    }
    check(exact, "mmap-backed Q8_0 payload dequantizes exactly from the read-only mapping: " + error);
  }
  {
    std::string bad = bytes;
    bad[data_start + 34] = 0x00;
    bad[data_start + 35] = 0x7c;  // +inf scale in block 1
    const fs::path path = temp / "q8-nonfinite.gguf";
    write_file(path, bad);
    ghostane::gguf::MappedModel rejected;
    error.clear();
    const bool refused = !ghostane::gguf::read_model(path.string(), &rejected, &error);
    check(refused && has(error, "q8.weight") && has(error, "non-finite Q8_0 scale") && has(error, "block 1"),
          "non-finite Q8_0 scale in mapped payload is rejected naming tensor and block: " + error);
  }
  {
    const std::size_t short_payload = 64;  // needs 68 bytes for 64 Q8_0 elements
    const fs::path path = temp / "q8-truncated.gguf";
    write_file(path, make_gguf(1, "", true, {{"q8_trunc.weight", {64}, 8, 0}}, short_payload));
    ghostane::gguf::MappedModel rejected;
    error.clear();
    const bool refused = !ghostane::gguf::read_model(path.string(), &rejected, &error);
    check(refused && has(error, "q8_trunc.weight") && has(error, "exceeds file size"),
          "Q8_0 tensor whose final block is truncated is rejected with bounds diagnostic: " + error);
  }
  {
    const fs::path path = temp / "q8-oob.gguf";
    write_file(path, make_gguf(1, "", true, {{"q8_oob.weight", {32}, 8, 1000000}}, 4096));
    ghostane::gguf::MappedModel rejected;
    error.clear();
    const bool refused = !ghostane::gguf::read_model(path.string(), &rejected, &error);
    check(refused && has(error, "q8_oob.weight") && has(error, "out of bounds"),
          "Q8_0 tensor data offset beyond the file is rejected as out of bounds: " + error);
  }
  {
    const std::size_t before = fs::file_size(valid);
    check(before == bytes.size(), "read-only Q8_0 parsing leaves the synthetic file unchanged");
  }
}

std::vector<std::uint8_t> hex_bytes(const char *hex) {
  auto nibble = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  std::vector<std::uint8_t> out;
  for (std::size_t i = 0; hex[i] != '\0' && hex[i + 1] != '\0'; i += 2) {
    out.push_back(static_cast<std::uint8_t>((nibble(hex[i]) << 4) | nibble(hex[i + 1])));
  }
  return out;
}

struct KGoldenCase {
  std::uint32_t type;
  const char *name;
  std::size_t block_bytes;
  const char *block0_hex;
  const float *expected0;
  const char *block1_hex;
  const float *expected1;
  std::size_t d_offset;
  int dmin_offset;  // -1 when the layout has no dmin super-scale
};

const KGoldenCase kGoldenCases[] = {
    {10, "Q2_K", ghostane::gguf::kQ2KBlockBytes, t16b_golden::kQ2_KBlock0Hex, t16b_golden::kQ2_KExpected0,
     t16b_golden::kQ2_KBlock1Hex, t16b_golden::kQ2_KExpected1, 80, 82},
    {11, "Q3_K", ghostane::gguf::kQ3KBlockBytes, t16b_golden::kQ3_KBlock0Hex, t16b_golden::kQ3_KExpected0,
     t16b_golden::kQ3_KBlock1Hex, t16b_golden::kQ3_KExpected1, 108, -1},
    {12, "Q4_K", ghostane::gguf::kQ4KBlockBytes, t16b_golden::kQ4_KBlock0Hex, t16b_golden::kQ4_KExpected0,
     t16b_golden::kQ4_KBlock1Hex, t16b_golden::kQ4_KExpected1, 0, 2},
    {13, "Q5_K", ghostane::gguf::kQ5KBlockBytes, t16b_golden::kQ5_KBlock0Hex, t16b_golden::kQ5_KExpected0,
     t16b_golden::kQ5_KBlock1Hex, t16b_golden::kQ5_KExpected1, 0, 2},
    {14, "Q6_K", ghostane::gguf::kQ6KBlockBytes, t16b_golden::kQ6_KBlock0Hex, t16b_golden::kQ6_KExpected0,
     t16b_golden::kQ6_KBlock1Hex, t16b_golden::kQ6_KExpected1, 208, -1},
};

void test_k_quant_block_codec() {
  std::printf("\n[K-quant super-block decode: Q2_K/Q3_K/Q4_K/Q5_K/Q6_K, 256 elements per block]\n");
  for (const KGoldenCase &c : kGoldenCases) {
    const std::string name = c.name;
    const std::vector<std::uint8_t> block0 = hex_bytes(c.block0_hex);
    const std::vector<std::uint8_t> block1 = hex_bytes(c.block1_hex);
    check(block0.size() == c.block_bytes && block1.size() == c.block_bytes,
          name + " golden super-block byte sizes match the GGML layout (" + std::to_string(c.block_bytes) + " bytes)");
    std::array<float, 256> decoded{};
    std::string error;
    const bool decoded_ok = ghostane::gguf::k_quant_decode_block(c.type, block0.data(), decoded.data(), &error);
    std::size_t first_bad = 256;
    for (std::size_t i = 0; decoded_ok && i < 256; ++i) {
      if (decoded[i] != c.expected0[i]) {
        first_bad = i;
        break;
      }
    }
    if (!decoded_ok || first_bad != 256) {
      std::printf("  %s first decode problem: ok=%d error=%s first_bad=%zu\n", c.name, decoded_ok, error.c_str(), first_bad);
    }
    check(decoded_ok && first_bad == 256,
          name + " single super-block decodes all 256 values exactly against independent golden vector");

    std::vector<std::uint8_t> payload = block0;
    payload.insert(payload.end(), block1.begin(), block1.end());
    std::vector<float> values;
    error.clear();
    const bool dequant_ok = ghostane::gguf::k_quant_dequantize(c.type, payload.data(), payload.size(), 512, &values, &error);
    bool all_exact = dequant_ok && values.size() == 512;
    for (std::size_t i = 0; all_exact && i < 512; ++i) {
      const float expected = i < 256 ? c.expected0[i] : c.expected1[i - 256];
      if (values[i] != expected) all_exact = false;
    }
    check(all_exact, name + " two-super-block payload dequantizes in row-major order with distinct block scales: " + error);
    error.clear();
    check(ghostane::gguf::k_quant_validate(c.type, payload.data(), payload.size(), 512, &error),
          name + " finite two-block payload validates: " + error);

    std::vector<std::uint8_t> zero(c.block_bytes, 0);
    std::array<float, 256> zero_out{};
    error.clear();
    const bool zero_ok = ghostane::gguf::k_quant_decode_block(c.type, zero.data(), zero_out.data(), &error);
    bool zero_finite = zero_ok;
    for (float v : zero_out) zero_finite = zero_finite && v == 0.0f;
    check(zero_finite, name + " all-zero finite block decodes to 256 finite zeros: " + error);

    zero[c.d_offset] = 0x01;  // FP16 subnormal 0x0001 is finite and must be accepted
    zero[c.d_offset + 1] = 0x00;
    if (c.dmin_offset >= 0) {
      zero[static_cast<std::size_t>(c.dmin_offset)] = 0x01;
      zero[static_cast<std::size_t>(c.dmin_offset) + 1] = 0x00;
    }
    error.clear();
    const bool subnormal_ok = ghostane::gguf::k_quant_decode_block(c.type, zero.data(), zero_out.data(), &error);
    bool subnormal_finite = subnormal_ok;
    for (float v : zero_out) subnormal_finite = subnormal_finite && std::isfinite(v);
    check(subnormal_finite, name + " subnormal finite FP16 super-scales are accepted: " + error);

    const std::uint16_t bad_bits[] = {0x7c00u, 0xfc00u, 0x7e00u, 0xfe00u};
    for (const std::uint16_t bits : bad_bits) {
      std::vector<std::uint8_t> bad = block0;
      bad[c.d_offset] = static_cast<std::uint8_t>(bits & 0xffu);
      bad[c.d_offset + 1] = static_cast<std::uint8_t>(bits >> 8);
      std::array<float, 256> raw{};
      error.clear();
      const bool decode_rejected = !ghostane::gguf::k_quant_decode_block(c.type, bad.data(), raw.data(), &error) &&
                                   has(error, "non-finite " + name + " scale d") && has(error, "raw fp16");
      error.clear();
      const bool validate_rejected =
          !ghostane::gguf::k_quant_validate(c.type, bad.data(), bad.size(), 256, &error) &&
          has(error, "non-finite " + name + " scale d") && has(error, "block 0");
      char label[160];
      std::snprintf(label, sizeof(label), "%s non-finite d scale 0x%04x rejected by block decode/validate", c.name,
                    static_cast<unsigned>(bits));
      check(decode_rejected && validate_rejected, label);
    }
    if (c.dmin_offset >= 0) {
      for (const std::uint16_t bits : bad_bits) {
        std::vector<std::uint8_t> bad = block0;
        bad[static_cast<std::size_t>(c.dmin_offset)] = static_cast<std::uint8_t>(bits & 0xffu);
        bad[static_cast<std::size_t>(c.dmin_offset) + 1] = static_cast<std::uint8_t>(bits >> 8);
        std::array<float, 256> raw{};
        error.clear();
        const bool decode_rejected = !ghostane::gguf::k_quant_decode_block(c.type, bad.data(), raw.data(), &error) &&
                                     has(error, "non-finite " + name + " scale dmin") && has(error, "raw fp16");
        error.clear();
        const bool validate_rejected =
            !ghostane::gguf::k_quant_validate(c.type, bad.data(), bad.size(), 256, &error) &&
            has(error, "non-finite " + name + " scale dmin") && has(error, "block 0");
        char label[160];
        std::snprintf(label, sizeof(label), "%s non-finite dmin scale 0x%04x rejected by block decode/validate", c.name,
                      static_cast<unsigned>(bits));
        check(decode_rejected && validate_rejected, label);
      }
      std::vector<std::uint8_t> second_bad = payload;
      second_bad[c.block_bytes + static_cast<std::size_t>(c.dmin_offset)] = 0x00;
      second_bad[c.block_bytes + static_cast<std::size_t>(c.dmin_offset) + 1] = 0x7c;
      error.clear();
      check(!ghostane::gguf::k_quant_validate(c.type, second_bad.data(), second_bad.size(), 512, &error) &&
                has(error, "non-finite " + name + " scale dmin") && has(error, "block 1"),
            name + " non-finite dmin in a later super-block names block 1: " + error);
    }
    values.clear();
    error.clear();
    check(!ghostane::gguf::k_quant_dequantize(c.type, payload.data(), payload.size(), 255, &values, &error) &&
              has(error, "multiple of 256") && has(error, name),
          name + " element count not divisible by 256 is rejected: " + error);
    error.clear();
    check(!ghostane::gguf::k_quant_dequantize(c.type, block0.data(), c.block_bytes - 1, 256, &values, &error) &&
              has(error, "truncated") && has(error, name),
          name + " payload truncated inside the final super-block is rejected: " + error);
  }
  std::vector<std::uint8_t> scratch_block(34, 0);
  std::array<float, 256> scratch_output{};
  std::string error;
  check(!ghostane::gguf::k_quant_decode_block(8, scratch_block.data(), scratch_output.data(), &error) &&
            has(error, "unsupported") && has(error, "Q8_0"),
        "K-quant decoder rejects a non-K ggml type (Q8_0) explicitly: " + error);
}

void test_k_quant_gguf_parser(const fs::path &temp) {
  std::printf("\n[K-quant read-only mmap tensor parsing, boundaries and rejection]\n");
  for (const KGoldenCase &c : kGoldenCases) {
    const std::string name = c.name;
    const std::string tensor_name = "k_" + name + ".weight";
    const std::vector<std::uint8_t> block0 = hex_bytes(c.block0_hex);
    const std::vector<std::uint8_t> block1 = hex_bytes(c.block1_hex);
    const std::size_t payload_size = 4096;
    std::string bytes = make_gguf(1, "", true, {{tensor_name, {512}, c.type, 0}}, payload_size);
    const std::size_t data_start = bytes.size() - payload_size;
    std::memcpy(bytes.data() + data_start, block0.data(), block0.size());
    std::memcpy(bytes.data() + data_start + c.block_bytes, block1.data(), block1.size());
    const fs::path valid = temp / ("k-valid-" + name + ".gguf");
    write_file(valid, bytes);
    ghostane::gguf::MappedModel model;
    std::string error;
    const bool parsed = ghostane::gguf::read_model(valid.string(), &model, &error);
    check(parsed, name + " synthetic GGUF parses read-only: " + error);
    const ghostane::gguf::TensorInfo *info = parsed ? model.find_tensor(tensor_name) : nullptr;
    check(info != nullptr && info->type_name == name && info->byte_size == 2 * c.block_bytes &&
              info->dimensions == std::vector<std::uint64_t>({512}) && info->absolute_offset == data_start,
          name + " tensor records type, GGUF ne dims, two super-blocks and validated absolute offset");
    if (info != nullptr) {
      const std::uint8_t *mapped = model.tensor_bytes(*info);
      std::vector<float> values;
      error.clear();
      const bool ok = mapped != nullptr &&
                      ghostane::gguf::k_quant_dequantize(c.type, mapped, info->byte_size, 512, &values, &error);
      bool exact = ok && values.size() == 512;
      for (std::size_t i = 0; exact && i < 512; ++i) {
        const float expected = i < 256 ? c.expected0[i] : c.expected1[i - 256];
        if (values[i] != expected) exact = false;
      }
      check(exact, name + " mmap-backed payload dequantizes exactly from the read-only mapping: " + error);
    }

    {
      const fs::path path = temp / ("k-align-" + name + ".gguf");
      write_file(path, make_gguf(1, "", true, {{tensor_name, {128}, c.type, 0}}, payload_size));
      ghostane::gguf::MappedModel rejected;
      error.clear();
      const bool refused = !ghostane::gguf::read_model(path.string(), &rejected, &error);
      check(refused && has(error, tensor_name) && has(error, name) && has(error, "super-block alignment") &&
                has(error, "ne[0]=128") && has(error, "multiple of 256"),
            name + " super-block alignment violation (ne[0] not multiple of 256) is rejected: " + error);
    }
    {
      std::string bad = bytes;
      bad[data_start + c.d_offset] = 0x00;
      bad[data_start + c.d_offset + 1] = 0x7c;  // +inf d in block 0
      const fs::path path = temp / ("k-nonfinite-" + name + ".gguf");
      write_file(path, bad);
      ghostane::gguf::MappedModel rejected;
      error.clear();
      const bool refused = !ghostane::gguf::read_model(path.string(), &rejected, &error);
      check(refused && has(error, tensor_name) && has(error, name) && has(error, "non-finite") &&
                has(error, "scale d") && has(error, "block 0"),
            name + " non-finite mapped d scale is rejected naming tensor, type and block: " + error);
    }
    if (c.dmin_offset >= 0) {
      std::string bad = bytes;
      bad[data_start + c.block_bytes + static_cast<std::size_t>(c.dmin_offset)] = 0x01;
      bad[data_start + c.block_bytes + static_cast<std::size_t>(c.dmin_offset) + 1] = 0x7e;  // NaN dmin in block 1
      const fs::path path = temp / ("k-nonfinite-dmin-" + name + ".gguf");
      write_file(path, bad);
      ghostane::gguf::MappedModel rejected;
      error.clear();
      const bool refused = !ghostane::gguf::read_model(path.string(), &rejected, &error);
      check(refused && has(error, tensor_name) && has(error, name) && has(error, "non-finite") &&
                has(error, "scale dmin") && has(error, "block 1"),
            name + " non-finite mapped dmin scale in block 1 is rejected naming tensor, type and block: " + error);
    }
    {
      const fs::path path = temp / ("k-truncated-" + name + ".gguf");
      write_file(path, make_gguf(1, "", true, {{tensor_name, {256}, c.type, 0}}, c.block_bytes - 1));
      ghostane::gguf::MappedModel rejected;
      error.clear();
      const bool refused = !ghostane::gguf::read_model(path.string(), &rejected, &error);
      check(refused && has(error, tensor_name) && has(error, "exceeds file size"),
            name + " tensor whose final super-block is truncated is rejected with bounds diagnostic: " + error);
    }
    {
      const fs::path path = temp / ("k-oob-" + name + ".gguf");
      write_file(path, make_gguf(1, "", true, {{tensor_name, {256}, c.type, 1000000}}, payload_size));
      ghostane::gguf::MappedModel rejected;
      error.clear();
      const bool refused = !ghostane::gguf::read_model(path.string(), &rejected, &error);
      check(refused && has(error, tensor_name) && has(error, "out of bounds"),
            name + " tensor data offset beyond the file is rejected as out of bounds: " + error);
    }
  }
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
  test_q8_0_block_codec();
  test_q8_0_gguf_parser(temp);
  test_k_quant_block_codec();
  test_k_quant_gguf_parser(temp);
  std::error_code ec;
  fs::remove_all(temp, ec);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
