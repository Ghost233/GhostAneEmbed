// Unit tests for T16c UD mixed-precision GGUF support: native IQ4_NL/IQ4_XS
// non-linear block decode against independent llama.cpp libggml golden
// vectors, per-tensor mixed GGUF parsing, dynamic recipe source_dtype
// composition and cache key / IndexSignature isolation.
#include <sys/stat.h>
#include <unistd.h>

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
#include "model_metadata.h"
#include "t16c_iq4_golden.h"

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

std::vector<std::uint8_t> from_hex(const std::string &hex) {
  std::vector<std::uint8_t> out;
  auto nibble = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    return c - 'a' + 10;
  };
  for (std::size_t i = 0; i + 1 < hex.size(); i += 2) {
    out.push_back(static_cast<std::uint8_t>((nibble(hex[i]) << 4) | nibble(hex[i + 1])));
  }
  return out;
}

bool near(float a, float b) { return std::fabs(a - b) <= 1e-6f || (a == b); }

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

struct SynthTensor {
  std::string name;
  std::vector<std::uint64_t> dims;
  std::uint32_t type = 0;
  std::vector<std::uint8_t> payload;
};
struct SynthKv {
  std::string key;
  bool is_string = false;
  std::string text;
  std::uint32_t integer = 0;
};

std::string build_gguf(const std::vector<SynthTensor> &tensors, const std::vector<SynthKv> &kvs) {
  std::vector<std::uint64_t> offsets;
  std::uint64_t cursor = 0;
  for (const SynthTensor &tensor : tensors) {
    offsets.push_back(cursor);
    cursor += tensor.payload.size();
    cursor = (cursor + 31) / 32 * 32;
  }
  std::string header = "GGUF";
  put_u32(header, 3);
  put_u64(header, tensors.size());
  put_u64(header, kvs.size());
  for (const SynthKv &kv : kvs) {
    put_string(header, kv.key);
    if (kv.is_string) {
      put_u32(header, 8);
      put_string(header, kv.text);
    } else {
      put_u32(header, 4);
      put_u32(header, kv.integer);
    }
  }
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    put_string(header, tensors[i].name);
    put_u32(header, static_cast<std::uint32_t>(tensors[i].dims.size()));
    for (std::uint64_t dim : tensors[i].dims) put_u64(header, dim);
    put_u32(header, tensors[i].type);
    put_u64(header, offsets[i]);
  }
  while (header.size() % 32 != 0) header.push_back('\0');
  std::string out = std::move(header);
  std::uint64_t written = 0;
  for (const SynthTensor &tensor : tensors) {
    const std::uint64_t start = out.size();
    (void)start;
    out.append(reinterpret_cast<const char *>(tensor.payload.data()), tensor.payload.size());
    written += tensor.payload.size();
    while (written % 32 != 0) {
      out.push_back('\0');
      ++written;
    }
  }
  return out;
}

void write_file(const fs::path &path, const std::string &bytes) {
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

void test_iq4_golden() {
  std::printf("\n[IQ4_NL / IQ4_XS native block decode against llama.cpp libggml golden vectors]\n");
  const std::vector<std::uint8_t> nl = from_hex(t16c_golden::kIq4NlHex);
  const std::vector<std::uint8_t> xs = from_hex(t16c_golden::kIq4XsHex);
  check(nl.size() == 2 * ghostane::gguf::kIq4NlBlockBytes && xs.size() == 2 * ghostane::gguf::kIq4XsBlockBytes,
        "golden payload sizes are two 18-byte IQ4_NL blocks and two 136-byte IQ4_XS blocks");
  std::string error;
  bool nl_ok = true;
  for (int block = 0; block < 2; ++block) {
    float out[32] = {};
    nl_ok = nl_ok && ghostane::gguf::iq4_decode_block(20, nl.data() + block * 18, out, &error);
    for (int i = 0; i < 32; ++i) nl_ok = nl_ok && near(out[i], t16c_golden::kIq4NlExpected[block * 32 + i]);
  }
  check(nl_ok, "IQ4_NL block decode matches independent dequantize_row_iq4_nl golden values exactly");
  bool xs_ok = true;
  for (int block = 0; block < 2; ++block) {
    float out[256] = {};
    xs_ok = xs_ok && ghostane::gguf::iq4_decode_block(23, xs.data() + block * 136, out, &error);
    for (int i = 0; i < 256; ++i) xs_ok = xs_ok && near(out[i], t16c_golden::kIq4XsExpected[block * 256 + i]);
  }
  check(xs_ok, "IQ4_XS block decode matches independent dequantize_row_iq4_xs golden values exactly");
  std::vector<float> values;
  check(ghostane::gguf::iq4_dequantize(20, nl.data(), nl.size(), 64, &values, &error) && values.size() == 64 &&
            near(values[0], t16c_golden::kIq4NlExpected[0]) && near(values[63], t16c_golden::kIq4NlExpected[63]),
        "IQ4_NL full payload dequantizes 64 elements in ne/row-major order");
  check(ghostane::gguf::iq4_dequantize(23, xs.data(), xs.size(), 512, &values, &error) && values.size() == 512 &&
            near(values[0], t16c_golden::kIq4XsExpected[0]) && near(values[511], t16c_golden::kIq4XsExpected[511]),
        "IQ4_XS full payload dequantizes 512 elements in ne/row-major order");
  check(ghostane::gguf::is_iq4_type(20) && ghostane::gguf::is_iq4_type(23) && !ghostane::gguf::is_iq4_type(8) &&
            ghostane::gguf::ggml_type_from_name("IQ4_NL") == std::optional<std::uint32_t>(20) &&
            ghostane::gguf::ggml_type_from_name("IQ4_XS") == std::optional<std::uint32_t>(23),
        "IQ4_NL code 20 and IQ4_XS code 23 are registered supported types");
  std::vector<std::uint8_t> bad = nl;
  bad[0] = 0x00; bad[1] = 0x7c;
  float scratch[256] = {};
  check(!ghostane::gguf::iq4_decode_block(20, bad.data(), scratch, &error) && has(error, "IQ4_NL") && has(error, "0x7c00"),
        "IQ4_NL rejects non-finite FP16 d scale naming type and raw bits: " + error);
  bad = xs; bad[1] = 0x7e; bad[0] = 0x01;
  check(!ghostane::gguf::iq4_dequantize(23, bad.data(), bad.size(), 512, &values, &error) && has(error, "IQ4_XS") &&
            has(error, "non-finite"),
        "IQ4_XS rejects NaN FP16 d scale naming type: " + error);
  std::vector<std::uint8_t> zero(18, 0);
  check(ghostane::gguf::iq4_validate(20, zero.data(), zero.size(), 32, &error),
        "zero FP16 scale is finite and accepted: " + error);
  std::vector<std::uint8_t> subnormal(18, 0); subnormal[0] = 0x01;
  check(ghostane::gguf::iq4_decode_block(20, subnormal.data(), scratch, &error) && std::isfinite(scratch[0]) &&
            scratch[0] < 0.0f,
        "subnormal FP16 scale is accepted and decodes finite values");
  check(!ghostane::gguf::iq4_validate(20, nl.data(), nl.size(), 48, &error) && has(error, "multiple of 32"),
        "IQ4_NL rejects element counts not aligned to 32: " + error);
  check(!ghostane::gguf::iq4_validate(23, xs.data(), xs.size(), 128, &error) && has(error, "multiple of 256"),
        "IQ4_XS rejects element counts not aligned to 256: " + error);
  check(!ghostane::gguf::iq4_dequantize(20, nl.data(), nl.size() - 1, 64, &values, &error) && has(error, "truncated"),
        "IQ4_NL rejects truncated payloads: " + error);
  check(!ghostane::gguf::iq4_decode_block(8, nl.data(), scratch, &error) && has(error, "unsupported"),
        "generic IQ4 decoder rejects a non-IQ type code: " + error);
}

void test_mixed_gguf_parser(const fs::path &temp) {
  std::printf("\n[GGUF per-tensor mixed F32/F16/BF16/Q8_0/K/IQ4 parser]\n");
  const std::vector<std::uint8_t> nl = from_hex(t16c_golden::kIq4NlHex);
  const std::vector<std::uint8_t> xs = from_hex(t16c_golden::kIq4XsHex);
  std::vector<SynthTensor> tensors;
  tensors.push_back({"f32.weight", {4}, 0, std::vector<std::uint8_t>(16, 0)});
  tensors.push_back({"f16.weight", {4}, 1, std::vector<std::uint8_t>(8, 0)});
  tensors.push_back({"bf16.weight", {4}, 30, std::vector<std::uint8_t>(8, 0)});
  tensors.push_back({"q8.weight", {64}, 8, std::vector<std::uint8_t>(2 * 34, 0)});
  tensors.push_back({"q2k.weight", {256}, 10, std::vector<std::uint8_t>(84, 0)});
  tensors.push_back({"q3k.weight", {256}, 11, std::vector<std::uint8_t>(110, 0)});
  tensors.push_back({"q4k.weight", {512}, 12, std::vector<std::uint8_t>(2 * 144, 0)});
  tensors.push_back({"q5k.weight", {256}, 13, std::vector<std::uint8_t>(176, 0)});
  tensors.push_back({"q6k.weight", {256}, 14, std::vector<std::uint8_t>(210, 0)});
  tensors.push_back({"iq4nl.weight", {64}, 20, nl});
  tensors.push_back({"iq4xs.weight", {512}, 23, xs});
  const fs::path path = temp / "mixed-types.gguf";
  write_file(path, build_gguf(tensors, {}));
  ghostane::gguf::MappedModel model;
  std::string error;
  const bool parsed = ghostane::gguf::read_model(path.string(), &model, &error);
  check(parsed && model.tensors().size() == 11, "single GGUF with every supported per-tensor type parses: " + error);
  if (parsed) {
    const ghostane::gguf::TensorInfo *nl_t = model.find_tensor("iq4nl.weight");
    const ghostane::gguf::TensorInfo *xs_t = model.find_tensor("iq4xs.weight");
    check(nl_t != nullptr && nl_t->type_name == "IQ4_NL" && nl_t->ggml_type == 20 && nl_t->byte_size == 36 &&
              xs_t != nullptr && xs_t->type_name == "IQ4_XS" && xs_t->ggml_type == 23 && xs_t->byte_size == 272,
          "IQ4_NL/IQ4_XS tensor descriptors record type name, code, 18/136-byte blocks and sizes");
    check(nl_t != nullptr && xs_t != nullptr &&
              std::vector<std::uint8_t>(model.tensor_bytes(*nl_t), model.tensor_bytes(*nl_t) + 36) == nl &&
              std::vector<std::uint8_t>(model.tensor_bytes(*xs_t), model.tensor_bytes(*xs_t) + 272) == xs,
          "mapped read-only payload bytes match the original IQ4 blocks");
    std::vector<float> vals;
    check(nl_t != nullptr && ghostane::gguf::iq4_dequantize(nl_t->ggml_type, model.tensor_bytes(*nl_t), nl_t->byte_size,
                                                           64, &vals, &error) && vals.size() == 64,
          "parsed IQ4_NL tensor dequantizes directly from the read-only mapping");
  }
  struct RejectCase { const char *label; std::vector<SynthTensor> tensors; std::vector<std::string> needles; };
  std::vector<RejectCase> rejects;
  rejects.push_back({"unsupported IQ2_XXS type", {{"blk.bad", {256}, 16, std::vector<std::uint8_t>(256, 0)}},
                     {"blk.bad", "IQ2_XXS", "code 16", "unsupported ggml type", "IQ4_NL", "IQ4_XS"}});
  rejects.push_back({"IQ4_NL ne[0] alignment", {{"blk.nl", {48}, 20, std::vector<std::uint8_t>(54, 0)}},
                     {"blk.nl", "IQ4_NL", "block alignment", "multiple of 32", "ne[0]=48"}});
  rejects.push_back({"IQ4_XS ne[0] alignment", {{"blk.xs", {128}, 23, std::vector<std::uint8_t>(136, 0)}},
                     {"blk.xs", "IQ4_XS", "block alignment", "multiple of 256", "ne[0]=128"}});
  std::vector<std::uint8_t> bad_nl = nl; bad_nl[0] = 0x00; bad_nl[1] = 0x7c;
  rejects.push_back({"IQ4_NL non-finite scale", {{"blk.nan", {64}, 20, bad_nl}},
                     {"blk.nan", "non-finite IQ4_NL scale d", "block 0", "0x7c00"}});
  std::vector<std::uint8_t> bad_xs = xs; bad_xs[0] = 0x01; bad_xs[1] = 0x7e;
  rejects.push_back({"IQ4_XS NaN scale", {{"blk.nanxs", {512}, 23, bad_xs}},
                     {"blk.nanxs", "non-finite IQ4_XS scale d", "block 0", "0x7e01"}});
  int index = 0;
  for (const RejectCase &item : rejects) {
    const fs::path bad_path = temp / ("reject-" + std::to_string(++index) + ".gguf");
    write_file(bad_path, build_gguf(item.tensors, {}));
    ghostane::gguf::MappedModel rejected;
    std::string bad_error;
    const bool refused = !ghostane::gguf::read_model(bad_path.string(), &rejected, &bad_error);
    bool ok = refused;
    for (const std::string &needle : item.needles) ok = ok && has(bad_error, needle);
    check(ok, std::string(item.label) + " rejected naming tensor/type/code: " + bad_error);
  }
}

void test_source_dtype_composition(const fs::path &temp) {
  std::printf("\n[UD mixed source_dtype composition from per-tensor type inventory]\n");
  auto load = [&](const char *name, const std::vector<SynthTensor> &tensors, const std::vector<SynthKv> &kvs,
                  ghostane::gguf::MappedModel *model) -> bool {
    const fs::path path = temp / name;
    write_file(path, build_gguf(tensors, kvs));
    std::string error;
    return ghostane::gguf::read_model(path.string(), model, &error);
  };
  std::vector<std::uint8_t> z4k(4 * 144, 0), z5k(4 * 176, 0), z6k(4 * 210, 0), z8(32 * 34, 0), z16(1024 * 2, 0),
      z32(1024 * 4, 0);
  std::vector<SynthKv> ud_kv = {{"quantize.imatrix.file", true, "outputs/eg2/gguf/work/imatrix.gguf", 0},
                               {"quantize.imatrix.entries_count", false, "", 216}};
  ghostane::gguf::MappedModel q4;
  check(load("ud-q4.gguf", {{"token_embd.weight", {256, 4}, 12, z4k}, {"output.weight", {256, 4}, 14, z6k},
                             {"per_layer_model_proj.weight", {256, 4}, 13, z5k},
                             {"blk.0.inp_gate.weight", {256, 4}, 8, z8}, {"output_norm.weight", {256, 4}, 0, z32}},
                        ud_kv, &q4),
        "synthetic UD Q4 recipe parses");
  check(ghostane::gemma_gguf_compose_source_dtype(q4) == "ud-mixed-f32+q4_k+q5_k+q6_k+q8_0-gguf",
        "UD Q4_K_XL layout reports all actual tensor types: " + ghostane::gemma_gguf_compose_source_dtype(q4));
  ghostane::gguf::MappedModel q6;
  check(load("ud-q6.gguf", {{"token_embd.weight", {256, 4}, 14, z6k}, {"per_layer_model_proj.weight", {256, 4}, 30, z16},
                             {"blk.0.inp_gate.weight", {256, 4}, 8, z8}, {"output_norm.weight", {256, 4}, 0, z32}},
                        ud_kv, &q6),
        "synthetic UD Q6 recipe with BF16 graph weight parses");
  check(ghostane::gemma_gguf_compose_source_dtype(q6) == "ud-mixed-f32+bf16+q6_k+q8_0-gguf",
        "UD Q6_K_XL layout includes BF16, F32, Q6_K and Q8_0: " + ghostane::gemma_gguf_compose_source_dtype(q6));
  ghostane::gguf::MappedModel legacy;
  check(load("legacy-q4.gguf", {{"token_embd.weight", {256, 4}, 12, z4k}, {"output.weight", {256, 4}, 14, z6k},
                                {"blk.0.inp_gate.weight", {256, 4}, 8, z8}, {"output_norm.weight", {256, 4}, 0, z32}},
                           {}, &legacy),
        "legacy llama-quantize style source without imatrix recipe parses");
  check(ghostane::gemma_gguf_compose_source_dtype(legacy) == "q4_k-gguf",
        "legacy non-UD source keeps the T16a/T16b embedding-table nominal source_dtype: " +
            ghostane::gemma_gguf_compose_source_dtype(legacy));
}

void test_cache_and_signature_isolation() {
  std::printf("\n[UD mixed source_dtype cache key and Gemma GGUF IndexSignature isolation]\n");
  ghostane::CoreMlSourceFingerprint source;
  source.sha256 = std::string(64, 'a');
  source.files.push_back(ghostane::CoreMlFileDigest{"embeddinggemma-2-UD-Q4_K_XL.gguf", 175673856, source.sha256});
  ghostane::CoreMlCacheConfig base;
  base.model_name = "embeddinggemma-2";
  base.function_name = "embed_64";
  base.bucket_tokens = 64;
  base.compute_units = "cpuAndNeuralEngine";
  base.profile = "fp16";
  base.requested_quant = "original";
  base.os_version = "fixture";
  const char *dtypes[] = {
      "f16-gguf",
      "q4_k-gguf",
      "ud-mixed-f32+q4_k+q5_k+q6_k+q8_0-gguf",
      "ud-mixed-f32+q5_k+q6_k+q8_0-gguf",
      "ud-mixed-f32+bf16+q6_k+q8_0-gguf",
  };
  std::set<std::string> keys;
  for (const char *dtype : dtypes) {
    ghostane::CoreMlCacheConfig config = base;
    config.source_dtype = dtype;
    keys.insert(ghostane::compute_coreml_cache_key(source, config));
  }
  check(keys.size() == 5, "identical source fingerprint still yields distinct cache keys for legacy and three UD recipes");
  ghostane::CoreMlCacheConfig fp16 = base;
  fp16.source_dtype = "ud-mixed-f32+q4_k+q5_k+q6_k+q8_0-gguf";
  fp16.requested_quant = "fp16";
  keys.insert(ghostane::compute_coreml_cache_key(source, fp16));
  check(keys.size() == 6, "requested_quant fp16 on a UD recipe gets its own cache key");
  ghostane::ModelMetadata metadata;
  metadata.model = "embeddinggemma-2";
  metadata.default_dimensions = 768;
  metadata.mrl_dimensions = {128, 256, 512, 768};
  metadata.normalization = "l2";
  metadata.profile = "fp16";
  metadata.compute_units = "cpuAndNeuralEngine";
  metadata.weight_source_sha256 = "same-converted-weight-artifact-sha";
  metadata.source_dtype = "fp16-mlprogram+bf16-embedding-table";
  const std::string legacy_prefix = ghostane::index_signature_preimage(metadata, 768);
  check(!has(legacy_prefix, "|source_dtype="), "default prebuilt Gemma package keeps the legacy v1 preimage");
  ghostane::ModelMetadata gguf = metadata;
  gguf.source_dtype = "ud-mixed-f32+q4_k+q5_k+q6_k+q8_0-gguf";
  check(ghostane::index_signature_preimage(gguf, 768) == legacy_prefix + "|source_dtype=" + gguf.source_dtype,
        "Gemma GGUF source appends its actual source_dtype to the IndexSignature preimage");
  std::set<std::string> signatures;
  bool all_dims_isolated = true;
  for (const char *dtype : dtypes) {
    ghostane::ModelMetadata candidate = metadata;
    candidate.source_dtype = dtype;
    std::set<std::string> per_dim;
    for (std::size_t dim : metadata.mrl_dimensions) {
      const std::string signature = ghostane::compute_index_signature(candidate, dim);
      per_dim.insert(signature);
      signatures.insert(signature);
    }
    all_dims_isolated = all_dims_isolated && per_dim.size() == metadata.mrl_dimensions.size();
  }
  check(signatures.size() == 5 * 4 && all_dims_isolated,
        "same weight_source_sha256 still yields 20 distinct signatures across five roles and four MRL dimensions");
  ghostane::ModelMetadata ud_fp16 = gguf;
  ud_fp16.requested_quant = "fp16";
  check(ghostane::index_signature_preimage(ud_fp16, 768) ==
            ghostane::index_signature_preimage(gguf, 768) + "|requested_quant=fp16",
        "explicit fp16 appends requested_quant after the UD source_dtype");
}

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc > 1) {
    // Optional read-only smoke mode: validate external GGUF files and print
    // their composed actual source_dtype without starting any service process.
    bool ok = true;
    for (int i = 1; i < argc; ++i) {
      std::string dtype;
      std::string error;
      const bool validated = ghostane::validate_gemma_gguf_file(argv[i], &error);
      const bool typed = ghostane::gemma_gguf_source_dtype(argv[i], &dtype, &error);
      std::printf("%s validate=%s source_dtype=%s %s\n", argv[i], validated ? "PASS" : "FAIL",
                  typed ? dtype.c_str() : "<error>", validated ? "" : error.c_str());
      ok = ok && validated && typed && !dtype.empty();
    }
    return ok ? 0 : 1;
  }
  const char *tmp = std::getenv("TMPDIR");
  std::string pattern = std::string(tmp ? tmp : "/tmp") + "/ghostane-t16c-unit-XXXXXX";
  std::vector<char> buffer(pattern.begin(), pattern.end());
  buffer.push_back('\0');
  char *created = ::mkdtemp(buffer.data());
  if (created == nullptr) {
    std::perror("mkdtemp");
    return 2;
  }
  const fs::path temp = created;
  test_iq4_golden();
  test_mixed_gguf_parser(temp);
  test_source_dtype_composition(temp);
  test_cache_and_signature_isolation();
  std::error_code ec;
  fs::remove_all(temp, ec);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
