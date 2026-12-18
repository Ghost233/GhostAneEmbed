// Unit tests for T14 native EmbeddingGemma 2 safetensors conversion helpers.
// Synthetic tensors and directories only; no real model or Core ML needed.

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <unistd.h>

#include "coreml_cache.h"
#include "gemma_safetensors_converter.h"
#include "json_dom.h"
#include "wemm_weights.h"

namespace fs = std::filesystem;

namespace {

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

bool contains(const std::string &text, const std::string &needle) {
  return text.find(needle) != std::string::npos;
}

fs::path make_temp_dir(const std::string &prefix) {
  const char *tmpdir = std::getenv("TMPDIR");
  std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/" + prefix + "-XXXXXX";
  std::vector<char> buffer(pattern.begin(), pattern.end());
  buffer.push_back('\0');
  char *created = ::mkdtemp(buffer.data());
  if (created == nullptr) {
    std::perror("mkdtemp");
    std::exit(2);
  }
  return fs::path(created);
}

void write_bytes(const fs::path &path, const std::string &bytes) {
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  if (!out) {
    std::fprintf(stderr, "cannot write %s\n", path.c_str());
    std::exit(2);
  }
}

struct SyntheticTensor {
  std::string name;
  std::string dtype;
  std::vector<std::int64_t> shape;
  std::string raw;
};

void write_safetensors(const fs::path &path, const std::vector<SyntheticTensor> &tensors) {
  ghostane::Json header = ghostane::Json::object();
  std::string data;
  for (const auto &tensor : tensors) {
    ghostane::Json entry = ghostane::Json::object();
    entry.set("dtype", ghostane::Json(tensor.dtype));
    ghostane::Json shape = ghostane::Json::array();
    for (const std::int64_t dim : tensor.shape) shape.push(ghostane::Json(dim));
    entry.set("shape", std::move(shape));
    ghostane::Json offsets = ghostane::Json::array();
    offsets.push(ghostane::Json(static_cast<long long>(data.size())));
    data += tensor.raw;
    offsets.push(ghostane::Json(static_cast<long long>(data.size())));
    entry.set("data_offsets", std::move(offsets));
    header.set(tensor.name, std::move(entry));
  }
  const std::string text = header.dump(-1);
  std::string file;
  const std::uint64_t header_length = static_cast<std::uint64_t>(text.size());
  file.append(reinterpret_cast<const char *>(&header_length), sizeof(header_length));
  file += text;
  file += data;
  write_bytes(path, file);
}

std::string f32_bytes(const std::vector<float> &values) {
  std::string out;
  out.resize(values.size() * sizeof(float));
  std::memcpy(out.data(), values.data(), out.size());
  return out;
}

std::string bf16_bytes(const std::vector<std::uint16_t> &bits) {
  std::string out;
  out.resize(bits.size() * sizeof(std::uint16_t));
  std::memcpy(out.data(), bits.data(), out.size());
  return out;
}

void test_float_conversions() {
  std::printf("\n[float32 -> float16/bfloat16 round-to-nearest-even]\n");
  check(ghostane::float32_to_float16_bits(1.0f) == 0x3c00, "f32 1.0 -> fp16 0x3c00");
  check(ghostane::float32_to_float16_bits(-2.5f) == 0xc100, "f32 -2.5 -> fp16 0xc100");
  check(ghostane::float32_to_float16_bits(0.1f) == 0x2e66, "f32 0.1 -> fp16 0x2e66 (RNE)");
  check(ghostane::float32_to_float16_bits(65504.0f) == 0x7bff, "f32 65504 -> fp16 max finite");
  check(ghostane::float32_to_float16_bits(65520.0f) == 0x7c00, "f32 65520 rounds to +inf");
  check(ghostane::float32_to_float16_bits(-70000.0f) == 0xfc00, "f32 -70000 rounds to -inf");
  check(ghostane::float32_to_float16_bits(0.0f) == 0x0000, "f32 +0 -> fp16 +0");
  check(ghostane::float32_to_bfloat16_bits(1.0f) == 0x3f80, "f32 1.0 -> bf16 0x3f80");
  const float tie_even_down = std::bit_cast<float>(0x3f808000u);
  const float tie_even_up = std::bit_cast<float>(0x3f818000u);
  check(ghostane::float32_to_bfloat16_bits(tie_even_down) == 0x3f80, "bf16 tie rounds to even (down)");
  check(ghostane::float32_to_bfloat16_bits(tie_even_up) == 0x3f82, "bf16 tie rounds to even (up)");
}

void test_tensor_conversion(const fs::path &temp) {
  std::printf("\n[safetensors tensor -> fp16 conversion, overflow and rejection]\n");
  const fs::path file = temp / "conv.safetensors";
  write_safetensors(file, {
      {"f32_ok", "F32", {3}, f32_bytes({1.0f, -2.5f, 0.1f})},
      {"bf16_ok", "BF16", {2}, bf16_bytes({0x3f80, 0xc020})},
      {"f32_huge", "F32", {2}, f32_bytes({1.0f, 70000.0f})},
      {"f32_nan", "F32", {2}, f32_bytes({1.0f, std::nanf("")})},
      {"bf16_inf", "BF16", {1}, bf16_bytes({0x7f80})},
      {"i8_bad", "I8", {2}, std::string(2, '\x01')},
  });
  const ghostane::SafetensorsFile tensors = ghostane::SafetensorsFile::open_readonly(file.string());

  {
    std::vector<std::uint16_t> bits;
    ghostane::GemmaWeightStats stats;
    std::string error;
    const bool ok = ghostane::convert_safetensors_tensor_to_fp16(tensors, "f32_ok", {3}, &bits, &stats, &error);
    check(ok, "F32 tensor converts: " + error);
    check(ok && bits == std::vector<std::uint16_t>({0x3c00, 0xc100, 0x2e66}), "F32 bits are RNE FP16");
    check(stats.weight_tensors == 1 && stats.weight_elements == 3 && stats.f32_tensors == 1,
          "F32 tensor stats record count/elements/dtype");
    check(stats.overflow_count == 0 && stats.nonfinite_count == 0 && std::fabs(stats.max_abs - 2.5) < 1e-6,
          "F32 tensor stats record clean range");
  }
  {
    std::vector<std::uint16_t> bits;
    ghostane::GemmaWeightStats stats;
    std::string error;
    const bool ok = ghostane::convert_safetensors_tensor_to_fp16(tensors, "bf16_ok", {2}, &bits, &stats, &error);
    check(ok && bits == std::vector<std::uint16_t>({0x3c00, 0xc100}), "BF16 tensor widens then converts exactly");
    check(stats.bf16_tensors == 1 && stats.bf16_tensors + stats.f32_tensors == stats.weight_tensors,
          "BF16 tensor stats record dtype");
  }
  {
    std::vector<std::uint16_t> bits;
    ghostane::GemmaWeightStats stats;
    std::string error;
    const bool ok = ghostane::convert_safetensors_tensor_to_fp16(tensors, "f32_huge", {2}, &bits, &stats, &error);
    check(!ok && contains(error, "overflow") && contains(error, "f32_huge"), "FP16 overflow rejected with tensor diagnostic");
    check(stats.overflow_count == 1 && stats.first_problem_tensor == "f32_huge", "overflow count/stat recorded");
  }
  {
    std::vector<std::uint16_t> bits;
    ghostane::GemmaWeightStats stats;
    std::string error;
    const bool ok = ghostane::convert_safetensors_tensor_to_fp16(tensors, "f32_nan", {2}, &bits, &stats, &error);
    check(!ok && contains(error, "non-finite") && contains(error, "f32_nan"), "NaN rejected with non-finite diagnostic");
    check(stats.nonfinite_count == 1, "non-finite count recorded");
  }
  {
    std::vector<std::uint16_t> bits;
    ghostane::GemmaWeightStats stats;
    std::string error;
    const bool ok = ghostane::convert_safetensors_tensor_to_fp16(tensors, "bf16_inf", {1}, &bits, &stats, &error);
    check(!ok && contains(error, "non-finite") && stats.nonfinite_count == 1, "BF16 infinity rejected");
  }
  {
    std::vector<std::uint16_t> bits;
    ghostane::GemmaWeightStats stats;
    std::string error;
    check(!ghostane::convert_safetensors_tensor_to_fp16(tensors, "i8_bad", {2}, &bits, &stats, &error) &&
              contains(error, "dtype") && contains(error, "i8_bad"),
          "unsupported tensor dtype rejected with diagnostic");
    error.clear();
    check(!ghostane::convert_safetensors_tensor_to_fp16(tensors, "f32_ok", {2}, &bits, &stats, &error) &&
              contains(error, "shape") && contains(error, "f32_ok"),
          "tensor shape mismatch rejected with diagnostic");
    error.clear();
    check(!ghostane::convert_safetensors_tensor_to_fp16(tensors, "absent", {1}, &bits, &stats, &error) &&
              contains(error, "missing") && contains(error, "absent"),
          "missing tensor rejected with diagnostic");
  }
}

void test_raw_directory_detection_and_fingerprint(const fs::path &temp) {
  std::printf("\n[raw safetensors directory detection and fingerprint]\n");
  const fs::path raw = temp / "gemma-raw";
  write_bytes(raw / "config.json", "{\"architectures\":[\"EmbeddingGemma2Model\"],\"model_type\":\"embeddinggemma2\"}\n");
  write_bytes(raw / "model.safetensors", "not-yet-a-real-safetensors-file");
  write_bytes(raw / "tokenizer.json", "{\"version\":\"1.0\"}\n");
  write_bytes(raw / "README.md", "readme\n");
  check(ghostane::looks_like_gemma_safetensors_directory(raw.string()), "Gemma raw checkpoint detected");
  const fs::path wemm = temp / "wemm-like";
  write_bytes(wemm / "config.json", "{\"architectures\":[\"WeMMEmbeddingOmniModel\"]}\n");
  check(!ghostane::looks_like_gemma_safetensors_directory(wemm.string()), "WeMM checkpoint is not mistaken for Gemma");
  check(!ghostane::looks_like_gemma_safetensors_directory((temp / "absent").string()), "missing directory is not detected");

  ghostane::CoreMlSourceFingerprint first;
  std::string error;
  check(ghostane::compute_gemma_raw_source_fingerprint(raw.string(), &first, &error), "raw fingerprint succeeds: " + error);
  check(first.files.size() == 4 && first.sha256.size() == 64, "raw fingerprint covers every regular file");
  ghostane::CoreMlSourceFingerprint second;
  error.clear();
  check(ghostane::compute_gemma_raw_source_fingerprint(raw.string(), &second, &error) && second.files == first.files &&
            second.sha256 == first.sha256,
        "raw fingerprint is deterministic");
  ghostane::CoreMlSourceFingerprint changed;
  write_bytes(raw / "README.md", "changed\n");
  error.clear();
  check(ghostane::compute_gemma_raw_source_fingerprint(raw.string(), &changed, &error) && changed.sha256 != first.sha256,
        "changing any source file changes the raw fingerprint");
  write_bytes(raw / "README.md", "readme\n");
  fs::remove(raw / "tokenizer.json");
  ghostane::CoreMlSourceFingerprint missing;
  error.clear();
  check(!ghostane::compute_gemma_raw_source_fingerprint(raw.string(), &missing, &error) && contains(error, "tokenizer.json"),
        "missing raw tokenizer.json rejected with clear diagnostic");

  write_bytes(raw / "config.json", "{\"model_type\":\"other\"}\n");
  write_bytes(raw / "tokenizer.json", "{}\n");
  write_bytes(raw / "model.safetensors", "bad");
  error.clear();
  check(!ghostane::validate_gemma_safetensors_directory(raw.string(), &error) && !error.empty(),
        "non-EmbeddingGemma config rejected by validation");
}

void test_manifest_generated_files(const fs::path &temp) {
  std::printf("\n[manifest generated asset inventory]\n");
  const fs::path model = temp / "pkg";
  write_bytes(model / "EmbeddingGemma2Text.mlpackage/Manifest.json", "{}\n");
  write_bytes(model / "EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel", "m");
  write_bytes(model / "EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/weights/weight.bin", "w");
  write_bytes(model / "embeddings.bf16", "e");
  write_bytes(model / "tokenizer.json", "t");
  ghostane::CoreMlSourceFingerprint source;
  std::string error;
  check(ghostane::compute_coreml_source_fingerprint(model.string(), &source, &error), "fixture fingerprint");
  ghostane::CoreMlCacheConfig config;
  config.os_version = "TestOS";
  const std::string key = ghostane::compute_coreml_cache_key(source, config);
  const ghostane::CoreMlCachePaths paths = ghostane::coreml_cache_paths((temp / "cache").string(), key);
  fs::create_directories(paths.artifact_dir);
  write_bytes(fs::path(paths.artifact_dir) / "model.mil", "compiled");
  ghostane::CoreMlCacheManifest manifest;
  error.clear();
  check(ghostane::build_coreml_cache_manifest(source, config, paths.artifact_dir, &manifest, &error),
        "manifest built for fixture artifact");
  const fs::path generated = paths.entry_dir + "/generated-stage";
  write_bytes(generated / "embeddings.bf16", "generated-table");
  write_bytes(generated / "EmbeddingGemma2Text.mlpackage/Manifest.json", "generated-manifest");
  std::uint64_t generated_bytes = 0;
  error.clear();
  check(ghostane::scan_coreml_artifact(generated.string(), &manifest.generated_files, &generated_bytes, &error),
        "generated asset inventory scanned: " + error);
  check(manifest.generated_files.size() == 2, "generated inventory records all assets");
  const std::string json = ghostane::coreml_manifest_to_json(manifest).dump(2);
  ghostane::CoreMlCacheManifest parsed;
  error.clear();
  check(ghostane::coreml_manifest_from_json(ghostane::Json::parse(json), &parsed, &error) &&
            parsed.generated_files == manifest.generated_files,
        "generated inventory survives manifest JSON roundtrip");
  // Publish-style final paths: generated assets live directly below entry_dir.
  write_bytes(paths.entry_dir + "/embeddings.bf16", "generated-table");
  write_bytes(paths.entry_dir + "/EmbeddingGemma2Text.mlpackage/Manifest.json", "generated-manifest");
  error.clear();
  check(ghostane::write_coreml_manifest_atomic(paths.manifest_path, manifest, &error), "generated manifest written");
  std::string reason;
  check(ghostane::validate_coreml_cache_entry(paths, source, config, &reason) == ghostane::CoreMlCacheValidation::kHit,
        "entry with verified generated assets is a hit: " + reason);
  write_bytes(paths.entry_dir + "/embeddings.bf16", "tampered-table");
  error.clear();
  const ghostane::CoreMlCacheValidation tampered =
      ghostane::validate_coreml_cache_entry(paths, source, config, &reason);
  check(tampered == ghostane::CoreMlCacheValidation::kInvalid && contains(reason, "generated asset"),
        "tampered generated asset invalidates cache entry: " + reason);
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const fs::path temp = make_temp_dir("ghostane-gemma-converter-tests");
  test_float_conversions();
  test_tensor_conversion(temp);
  test_raw_directory_detection_and_fingerprint(temp);
  test_manifest_generated_files(temp);
  std::error_code ec;
  fs::remove_all(temp, ec);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}