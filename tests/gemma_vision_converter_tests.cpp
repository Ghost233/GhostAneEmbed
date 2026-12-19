// Pure unit tests for T45a native EmbeddingGemma 2 vision conversion:
// config/tensor detection, graph/MIL construction via a synthetic tensor
// source, and content-addressed cache-key isolation. No real model, Core ML
// compile, or network access is required.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
#include <unistd.h>

#include "coreml_cache.h"
#include "gemma_vision.h"
#include "gemma_vision_converter.h"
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

std::string vision_config_json(bool with_vision = true, int hidden = 768) {
  std::string text = "{\"architectures\":[\"EmbeddingGemma2Model\"],\"model_type\":\"embedding_gemma2\",\"text_config\":{\"hidden_size\":512}";
  if (with_vision) {
    text += ",\"vision_config\":{";
    text += "\"hidden_size\":" + std::to_string(hidden) + ",";
    text += "\"num_hidden_layers\":16,\"num_attention_heads\":12,\"num_key_value_heads\":12,";
    text += "\"head_dim\":64,\"intermediate_size\":3072,\"patch_size\":16,\"pooling_kernel_size\":3,";
    text += "\"position_embedding_size\":10240,\"rms_norm_eps\":1e-06,\"standardize\":false,";
    text += "\"rope_parameters\":{\"rope_theta\":100.0,\"rope_type\":\"axial\"}}";
  }
  text += "}";
  return text;
}

std::string tiny_safetensors_header() {
  // Valid empty safetensors file: 8-byte little-endian header length + "{}".
  std::string bytes(8, '\0');
  const std::uint64_t header_length = 2;
  std::memcpy(bytes.data(), &header_length, sizeof(header_length));
  bytes += "{}";
  return bytes;
}

void test_detection_and_validation(const fs::path &temp) {
  std::printf("\n[vision source detection and rejection]\n");
  {
    const fs::path dir = temp / "text-only-raw";
    write_bytes(dir / "config.json", vision_config_json(false));
    write_bytes(dir / "model.safetensors", tiny_safetensors_header());
    std::string error;
    check(!ghostane::looks_like_gemma_vision_safetensors_directory(dir.string()),
          "text-only official config without vision_config is not a convertible vision source");
    check(!ghostane::validate_gemma_vision_safetensors_source(dir.string(), &error) &&
              contains(error, "no vision_config"),
          "text-only source rejection names the missing vision_config");
    ghostane::GemmaVisionOptions options;
    options.model_dir = dir.string();
    options.raw_safetensors = true;
    ghostane::GemmaVisionResources resources;
    check(ghostane::resolve_gemma_vision_resources(options, &resources, &error) && !resources.available &&
              !resources.needs_conversion && contains(resources.detail, "no convertible vision weights"),
          "raw text-only directory resolves vision unavailable with an explicit reason");
    check(ghostane::looks_like_gemma_safetensors_directory(dir.string()),
          "raw text-only directory is still recognised as an EmbeddingGemma 2 safetensors text source");
  }
  {
    const fs::path dir = temp / "missing-tensors";
    write_bytes(dir / "config.json", vision_config_json(true));
    write_bytes(dir / "model.safetensors", tiny_safetensors_header());
    std::string error;
    check(!ghostane::looks_like_gemma_vision_safetensors_directory(dir.string()),
          "vision config without vision weights is not detectable as convertible");
    check(!ghostane::validate_gemma_vision_safetensors_source(dir.string(), &error) &&
              contains(error, "vision_tower.patch_embedder.input_proj.weight"),
          "missing vision tensor rejection names the first absent tensor");
  }
  {
    const fs::path dir = temp / "wrong-hidden";
    write_bytes(dir / "config.json", vision_config_json(true, 1024));
    write_bytes(dir / "model.safetensors", tiny_safetensors_header());
    std::string error;
    check(!ghostane::validate_gemma_vision_safetensors_source(dir.string(), &error) &&
              contains(error, "vision_config"),
          "unsupported vision hidden size is rejected with a vision_config diagnostic");
  }
  {
    const fs::path dir = temp / "missing-config";
    fs::create_directories(dir);
    std::string error;
    check(!ghostane::validate_gemma_vision_safetensors_source(dir.string(), &error) &&
              contains(error, "config.json"),
          "missing config.json is rejected without crashing");
  }
}

class FakeVisionSource final : public ghostane::GemmaVisionTensorSource {
 public:
  explicit FakeVisionSource(int fail_on_call = 0) : fail_on_call_(fail_on_call) {}

  mutable int calls = 0;

  bool read_fp16(const std::string &name, const std::vector<std::int64_t> &expected_shape,
                 std::vector<std::uint16_t> *bits, ghostane::GemmaWeightStats *stats,
                 std::string *error) const override {
    ++calls;
    if (fail_on_call_ > 0 && calls == fail_on_call_) {
      if (error) *error = "injected failure for tensor '" + name + "'";
      return false;
    }
    std::size_t count = 1;
    for (std::int64_t d : expected_shape) count *= static_cast<std::size_t>(d);
    std::uint32_t seed = 2166136261u;
    for (const unsigned char c : name) seed = (seed ^ c) * 16777619u;
    bits->resize(count);
    // Distinct finite FP16 values in [1, 2) so different tensor names never
    // collide in the shared weight blob store.
    for (std::size_t i = 0; i < count; ++i) {
      (*bits)[i] = static_cast<std::uint16_t>(0x3c00u | ((seed + i * 17u) & 0x3ffu));
    }
    // Encode the name hash in the first four values so distinct tensors with
    // the same shape never produce identical blobs.
    for (std::size_t j = 0; j < 4 && j < count; ++j) {
      (*bits)[j] = static_cast<std::uint16_t>(0x3c00u | ((seed >> (j * 8)) & 0xffu));
    }
    if (stats != nullptr) {
      ++stats->weight_tensors;
      stats->weight_elements += count;
      ++stats->bf16_tensors;
    }
    return true;
  }

  bool read_position_table_fp16(const std::vector<std::int64_t> &expected_shape,
                                std::vector<std::uint16_t> *bits, std::string *error) const override {
    if (expected_shape != std::vector<std::int64_t>({2, 10240, 768})) {
      if (error) *error = "unexpected position table shape";
      return false;
    }
    const std::size_t rows = 1024;
    const std::size_t count = 2 * rows * 768;
    bits->resize(count);
    for (std::size_t i = 0; i < count; ++i) {
      (*bits)[i] = static_cast<std::uint16_t>(0x3c00u | ((i * 131u + 257u) & 0x3ffu));
    }
    return true;
  }

 private:
  int fail_on_call_;
};

void test_graph_build() {
  std::printf("\n[synthetic vision graph/MIL build]\n");
  FakeVisionSource source;
  std::string model_bytes;
  std::string weight_bytes;
  std::vector<std::uint8_t> position_bytes;
  ghostane::GemmaVisionConversionReport report;
  std::string error;
  const bool ok = ghostane::build_gemma_vision_model_from_source(source, &model_bytes, &weight_bytes,
                                                                 &position_bytes, &report, &error);
  check(ok, "synthetic vision source builds a multi-function model: " + error);
  if (!ok) return;
  check(report.function_names == std::vector<std::string>({"vision_140", "vision_280"}) &&
            report.budgets == std::vector<int>({140, 280}),
        "package declares vision_140 and vision_280 functions in deterministic order");
  check(report.layers == 16 && report.hidden_size == 768 && report.heads == 12 &&
            report.head_dim == 64 && report.intermediate_size == 3072 && report.text_hidden_size == 512,
        "report records the official Gemma4 vision tower architecture (16 layers/768 hidden/12x64 heads)");
  check(report.function_operations.size() == 2 && report.function_operations[0] > 500 &&
            report.function_operations[1] > 500 &&
            report.operation_count == report.function_operations[0] + report.function_operations[1],
        "each function emits a complete graph and total operation count sums both functions");
  check(report.weights.weight_tensors == 210 && report.weights.weight_elements == 152029184ULL &&
            report.weights.bf16_tensors == 210 && report.weights.overflow_count == 0 &&
            report.weights.nonfinite_count == 0,
        "all 210 official vision/embedding-projection tensors are converted once with no overflow/non-finite values");
  check(report.weight_blob_count == 213,
        "shared blob store holds 210 distinct weights plus 3 shared zero biases across both functions");
  check(report.position_table_bytes == ghostane::kGemmaVisionConvPositionBytes &&
            report.position_table_sha256.size() == 64 && position_bytes.size() == report.position_table_bytes,
        "position table retains 2x1024x768 FP16 values with a recorded digest");
  check(report.model_bytes == model_bytes.size() && report.weight_bytes == weight_bytes.size() &&
            report.model_bytes > 100000 && report.weight_bytes > 300000000ULL &&
            report.model_sha256.size() == 64 && report.weight_sha256.size() == 64,
        "model/weight payload sizes and SHA-256 digests are reported");
  check(contains(model_bytes, "vision_140") && contains(model_bytes, "vision_280") &&
            contains(model_bytes, "image_tokens"),
        "serialized model.mlmodel carries both function names and the image_tokens output");
  std::size_t blob_references = 0;
  for (std::size_t at = model_bytes.find("@model_path/weights/weight.bin"); at != std::string::npos;
       at = model_bytes.find("@model_path/weights/weight.bin", at + 1)) {
    ++blob_references;
  }
  check(blob_references == 2 * report.weight_blob_count,
        "each function body re-emits its own const blob operations (no cross-function dangling constants)");
  // Confirm two function bodies exist in the MIL program by counting the
  // serialized function map entries for our two names.
  const std::size_t first = model_bytes.find("vision_140");
  const std::size_t second = model_bytes.find("vision_280", first + 1);
  check(first != std::string::npos && second != std::string::npos && second > first,
        "both function entries are serialized in the ML Program map");
  const std::string model_sha = report.model_sha256;
  const std::string weight_sha = report.weight_sha256;
  const std::string position_sha = report.position_table_sha256;

  // Second build with identical source values is deterministic.
  model_bytes.clear();
  weight_bytes.clear();
  position_bytes.clear();
  ghostane::GemmaVisionConversionReport second_report;
  check(ghostane::build_gemma_vision_model_from_source(source, &model_bytes, &weight_bytes, &position_bytes,
                                                       &second_report, &error) &&
            second_report.model_sha256 == model_sha && second_report.weight_sha256 == weight_sha &&
            second_report.position_table_sha256 == position_sha,
        "identical tensor values produce identical model/weight/position digests");

  FakeVisionSource failing(5);
  ghostane::GemmaVisionConversionReport failed_report;
  std::string failure;
  check(!ghostane::build_gemma_vision_model_from_source(failing, nullptr, nullptr, nullptr, &failed_report,
                                                       &failure) &&
            contains(failure, "injected failure for tensor"),
        "a tensor read failure aborts the build with the failing tensor diagnostic");
}

void test_cache_key_isolation(const fs::path &temp) {
  std::printf("\n[content-addressed cache key isolation and source invalidation]\n");
  ghostane::CoreMlSourceFingerprint source;
  source.sha256 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
  ghostane::CoreMlCacheConfig image;
  image.model_name = "embeddinggemma-2-vision";
  image.function_name = "vision_280";
  image.bucket_tokens = 280;
  image.compute_units = "cpuAndNeuralEngine";
  image.profile = "fp16";
  image.requested_quant = "original";
  image.os_version = "test-os";
  ghostane::CoreMlCacheConfig video = image;
  video.function_name = "vision_140";
  video.bucket_tokens = 140;
  const std::string image_key = ghostane::compute_coreml_cache_key(source, image);
  const std::string video_key = ghostane::compute_coreml_cache_key(source, video);
  check(image_key != video_key, "vision_280 and vision_140 select distinct compiled cache keys");
  ghostane::CoreMlCacheConfig quant = image;
  quant.requested_quant = "fp16";
  check(ghostane::compute_coreml_cache_key(source, quant) != image_key,
        "requested_quant participates in the vision cache key");
  ghostane::CoreMlCacheConfig other_model = image;
  other_model.model_name = "embeddinggemma-2-audio";
  check(ghostane::compute_coreml_cache_key(source, other_model) != image_key,
        "model name keeps vision cache entries disjoint from other towers");
  check(ghostane::compute_coreml_cache_key(source, image) == image_key, "cache key is deterministic");
  ghostane::CoreMlSourceFingerprint changed = source;
  changed.sha256 = "1123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
  check(ghostane::compute_coreml_cache_key(changed, image) != image_key,
        "changed source fingerprint invalidates the vision cache key");

  const fs::path model_dir = temp / "fingerprint-source";
  write_bytes(model_dir / "config.json", vision_config_json(true));
  write_bytes(model_dir / "model.safetensors", "weights-v1");
  write_bytes(model_dir / "tokenizer.json", "tok-v1");
  ghostane::CoreMlSourceFingerprint first;
  ghostane::CoreMlSourceFingerprint again;
  std::string error;
  check(ghostane::compute_gemma_raw_source_fingerprint(model_dir.string(), &first, &error) &&
            ghostane::compute_gemma_raw_source_fingerprint(model_dir.string(), &again, &error) &&
            first.sha256 == again.sha256 && first.files.size() == 3,
        "raw source fingerprint is stable across repeated read-only scans");
  write_bytes(model_dir / "model.safetensors", "weights-v2");
  ghostane::CoreMlSourceFingerprint modified_weight;
  check(ghostane::compute_gemma_raw_source_fingerprint(model_dir.string(), &modified_weight, &error) &&
            modified_weight.sha256 != first.sha256,
        "modifying model.safetensors changes the raw source fingerprint (cache invalidation)");
  write_bytes(model_dir / "model.safetensors", "weights-v1");
  write_bytes(model_dir / "config.json", vision_config_json(true, 768) + "\n");
  ghostane::CoreMlSourceFingerprint modified_config;
  check(ghostane::compute_gemma_raw_source_fingerprint(model_dir.string(), &modified_config, &error) &&
            modified_config.sha256 != first.sha256,
        "modifying config.json also invalidates the raw source fingerprint");
  write_bytes(model_dir / "config.json", vision_config_json(true));
  ghostane::CoreMlSourceFingerprint restored;
  check(ghostane::compute_gemma_raw_source_fingerprint(model_dir.string(), &restored, &error) &&
            restored.sha256 == first.sha256,
        "restoring original source content selects the original content-addressed entry again");
}

}  // namespace

int main(int argc, char **argv) {
  if (argc >= 4 && std::string(argv[1]) == "convert") {
    ghostane::GemmaVisionConversionReport report;
    std::string error;
    const std::string fingerprint = argc >= 5 ? argv[4] : "";
    if (!ghostane::generate_gemma_vision_coreml_package(argv[2], argv[3], fingerprint, &report, &error)) {
      std::fprintf(stderr, "conversion failed: %s\n", error.c_str());
      return 1;
    }
    std::printf("converted functions=vision_140,vision_280 ops=%zu blobs=%zu model_bytes=%llu weight_bytes=%llu "
                "model_sha256=%s weight_sha256=%s position_bytes=%llu position_sha256=%s weight_tensors=%llu "
                "weight_elements=%llu max_abs=%.9g report=%s\n",
                report.operation_count, report.weight_blob_count,
                static_cast<unsigned long long>(report.model_bytes),
                static_cast<unsigned long long>(report.weight_bytes), report.model_sha256.c_str(),
                report.weight_sha256.c_str(), static_cast<unsigned long long>(report.position_table_bytes),
                report.position_table_sha256.c_str(),
                static_cast<unsigned long long>(report.weights.weight_tensors),
                static_cast<unsigned long long>(report.weights.weight_elements), report.weights.max_abs,
                report.report_path.c_str());
    return 0;
  }
  const fs::path temp = make_temp_dir("ghostane-t45a-conv");
  test_detection_and_validation(temp);
  test_graph_build();
  test_cache_key_isolation(temp);
  std::error_code ec;
  fs::remove_all(temp, ec);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
