#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <vector>
#include <unistd.h>

#include "audio_decode.h"
#include "coreml_cache.h"
#include "gemma_audio.h"
#include "gemma_audio_cache.h"
#include "gemma_audio_converter.h"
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
  const std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/" + prefix + "-XXXXXX";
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

std::string read_bytes(const fs::path &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

struct SyntheticTensor {
  std::string name;
  std::string dtype = "BF16";
  std::vector<std::int64_t> shape;
};

void write_safetensors_header(const fs::path &path, const std::vector<SyntheticTensor> &tensors) {
  ghostane::Json header = ghostane::Json::object();
  for (const auto &tensor : tensors) {
    ghostane::Json entry = ghostane::Json::object();
    entry.set("dtype", ghostane::Json(tensor.dtype));
    ghostane::Json shape = ghostane::Json::array();
    for (const std::int64_t dim : tensor.shape) shape.push(ghostane::Json(dim));
    entry.set("shape", std::move(shape));
    ghostane::Json offsets = ghostane::Json::array();
    offsets.push(ghostane::Json(0));
    offsets.push(ghostane::Json(0));
    entry.set("data_offsets", std::move(offsets));
    header.set(tensor.name, std::move(entry));
  }
  const std::string text = header.dump(-1);
  std::string file;
  const std::uint64_t header_length = static_cast<std::uint64_t>(text.size());
  file.append(reinterpret_cast<const char *>(&header_length), sizeof(header_length));
  file += text;
  write_bytes(path, file);
}

std::vector<SyntheticTensor> full_audio_tensors() {
  std::vector<SyntheticTensor> out;
  for (const auto &spec : ghostane::gemma_audio_required_tensor_specs()) {
    out.push_back({spec.name, "BF16", spec.shape});
  }
  return out;
}

std::string raw_config(bool with_audio) {
  if (!with_audio) {
    return "{\"architectures\":[\"EmbeddingGemma2Model\"],\"model_type\":\"embedding_gemma2\"}\n";
  }
  return "{\"architectures\":[\"EmbeddingGemma2Model\"],\"model_type\":\"embedding_gemma2\","
         "\"audio_config\":{\"hidden_size\":1024,\"num_hidden_layers\":12}}\n";
}

void make_raw_fixture(const fs::path &dir, bool with_audio_config, const std::vector<SyntheticTensor> &tensors) {
  write_bytes(dir / "config.json", raw_config(with_audio_config));
  write_bytes(dir / "tokenizer.json", "{\"version\":\"1.0\",\"fixture\":\"synthetic\"}\n");
  write_safetensors_header(dir / "model.safetensors", tensors);
}

// Synthetic weight provider for MIL graph construction: validates that the
// graph asks for exactly the canonical inventory and returns shape-only
// placeholder weights instead of materializing 293M elements.
class SyntheticAudioWeightProvider final : public ghostane::GemmaAudioWeightProvider {
 public:
  SyntheticAudioWeightProvider() {
    int scalar_index = 0;
    for (const auto &spec : ghostane::gemma_audio_required_tensor_specs()) {
      shapes_[spec.name] = spec.shape;
      used_[spec.name] = 0;
      if (spec.shape.empty()) scalar_values_[spec.name] = 1.0f + static_cast<float>(++scalar_index) / 1024.0f;
    }
  }

  bool tensor(const std::string &name, const std::vector<std::int64_t> &shape,
              ghostane::GemmaAudioWeightTensor *out, ghostane::GemmaWeightStats *,
              std::string *error) const override {
    auto it = shapes_.find(name);
    if (it == shapes_.end()) {
      if (error) *error = "graph requested unknown tensor " + name;
      return false;
    }
    if (it->second != shape) {
      if (error) *error = "graph requested wrong shape for " + name;
      return false;
    }
    ++used_[name];
    ++tensor_calls_;
    out->bits.clear();
    out->placeholder = true;
    return true;
  }

  bool scalar(const std::string &name, float *out, std::string *error) const override {
    auto it = shapes_.find(name);
    if (it == shapes_.end() || !it->second.empty()) {
      if (error) *error = "graph requested unknown/non-scalar tensor " + name;
      return false;
    }
    ++used_[name];
    ++scalar_calls_;
    const float magnitude = scalar_values_.at(name);
    const bool negative = name.size() >= 3 && name.compare(name.size() - 3, 3, "min") == 0;
    *out = negative ? -magnitude : magnitude;
    return true;
  }

  bool floats(const std::string &name, std::vector<float> *out, std::string *error) const override {
    auto it = shapes_.find(name);
    if (it == shapes_.end()) {
      if (error) *error = "graph requested unknown vector tensor " + name;
      return false;
    }
    ++used_[name];
    ++floats_calls_;
    std::size_t count = 1;
    for (const std::int64_t dim : it->second) count *= static_cast<std::size_t>(dim);
    out->assign(count, 0.0f);
    // Give each layer's relative_k_proj/per_dim_scale a distinct value so
    // derived blob/const dedup matches the real converter's op inventory.
    const std::size_t layer_pos = name.find("layers.");
    const float layer_value = 1.0f;
    if (layer_pos != std::string::npos && !out->empty()) {
      const std::size_t dot = name.find('.', layer_pos + 7);
      const int layer = dot == std::string::npos ? 0 : std::atoi(name.substr(layer_pos + 7, dot - layer_pos - 7).c_str());
      (*out)[0] = layer_value + static_cast<float>(layer + 1) * 0.125f;
      if (contains(name, "relative_k_proj")) {
        for (std::size_t i = 0; i < out->size(); ++i) (*out)[i] = static_cast<float>((i + static_cast<std::size_t>(layer) + 1) % 17) * 0.001f;
      }
    }
    return true;
  }

  bool all_used_once(std::string *problem) const {
    for (const auto &[name, count] : used_) {
      if (count != 1) {
        if (problem) *problem = name + " used " + std::to_string(count) + " times";
        return false;
      }
    }
    return true;
  }

  int tensor_calls() const { return tensor_calls_; }
  int scalar_calls() const { return scalar_calls_; }
  int floats_calls() const { return floats_calls_; }

 private:
  std::map<std::string, std::vector<std::int64_t>> shapes_;
  std::map<std::string, float> scalar_values_;
  mutable std::map<std::string, int> used_;
  mutable int tensor_calls_ = 0;
  mutable int scalar_calls_ = 0;
  mutable int floats_calls_ = 0;
};

void test_audio_weight_inventory_and_degradation(const fs::path &temp) {
  std::printf("\n[audio weight inventory, missing-weight degradation, MIL build]\n");
  const auto specs = ghostane::gemma_audio_required_tensor_specs();
  check(specs.size() == 752, "canonical audio inventory has 752 tensors");
  std::size_t clipped_scalars = 0;
  std::size_t relative_k = 0;
  std::size_t per_dim = 0;
  for (const auto &spec : specs) {
    if (spec.shape.empty()) ++clipped_scalars;
    if (contains(spec.name, "relative_k_proj.weight")) ++relative_k;
    if (contains(spec.name, "per_dim_scale")) ++per_dim;
  }
  check(clipped_scalars == 480 && relative_k == 12 && per_dim == 12,
        "inventory partitions 480 clipped-linear scalars, 12 relative_k_proj and 12 per_dim_scale");
  check(specs.size() - clipped_scalars - relative_k - per_dim == 248, "inventory leaves 248 real weight tensors");

  const fs::path full = temp / "raw-full";
  make_raw_fixture(full, true, full_audio_tensors());
  ghostane::GemmaAudioWeightReport report;
  std::string error;
  check(ghostane::inspect_gemma_audio_safetensors_weights(full.string(), &report, &error) ==
            ghostane::GemmaAudioWeightInspection::kPresent &&
            error.empty() && report.observed_audio_tensors == 752 && report.required_tensors == 752 &&
            report.problems.empty(),
        "complete official audio inventory is accepted with no read-only payload access err=" + error + " problem=" + report.first_problem);
  check(ghostane::looks_like_gemma_audio_safetensors_directory(full.string()),
        "complete audio safetensors directory recognized");

  ghostane::GemmaAudioOptions options;
  options.model_dir = full.string();
  options.cache_dir = (temp / "cache").string();
  options.raw_safetensors = true;
  ghostane::GemmaAudioResources resources;
  error.clear();
  check(ghostane::resolve_gemma_audio_resources(options, &resources, &error) && resources.available &&
            resources.needs_conversion && resources.source == "raw-safetensors",
        "raw audio-capable source resolves to auto conversion without --mmproj");

  const fs::path pure_no_config = temp / "pure-no-audio-config";
  make_raw_fixture(pure_no_config, false, full_audio_tensors());
  report = {};
  error.clear();
  check(ghostane::inspect_gemma_audio_safetensors_weights(pure_no_config.string(), &report, &error) ==
                ghostane::GemmaAudioWeightInspection::kAbsent &&
            error.empty() && contains(report.first_problem, "audio_config"),
        "config without audio_config is honestly absent (no error) err=" + error + " problem=" + report.first_problem + " state=" + std::to_string(static_cast<int>(ghostane::inspect_gemma_audio_safetensors_weights(pure_no_config.string(), &report, &error))));
  check(!ghostane::looks_like_gemma_audio_safetensors_directory(pure_no_config.string()),
        "config without audio_config is not treated as audio-capable");
  options.model_dir = pure_no_config.string();
  ghostane::GemmaAudioResources pure_resources;
  error.clear();
  check(ghostane::resolve_gemma_audio_resources(options, &pure_resources, &error) && !pure_resources.available &&
            pure_resources.source == "unavailable" && contains(pure_resources.detail, "no audio weights"),
        "text-only config resolves unavailable honestly");

  const fs::path pure_no_weights = temp / "pure-no-audio-weights";
  std::vector<SyntheticTensor> text_only = {{"model.embed_tokens.weight", "BF16", {4, 4}},
                                             {"model.layers.0.input_layernorm.weight", "BF16", {4}}};
  make_raw_fixture(pure_no_weights, true, text_only);
  report = {};
  error.clear();
  check(ghostane::inspect_gemma_audio_safetensors_weights(pure_no_weights.string(), &report, &error) ==
                ghostane::GemmaAudioWeightInspection::kAbsent &&
            error.empty() && report.observed_audio_tensors == 0 && contains(report.first_problem, "no audio_tower"),
        "audio_config with zero audio_tower/embed_audio tensors is honestly absent");
  options.model_dir = pure_no_weights.string();
  ghostane::GemmaAudioResources missing_resources;
  error.clear();
  check(ghostane::resolve_gemma_audio_resources(options, &missing_resources, &error) &&
            !missing_resources.available && missing_resources.source == "unavailable" &&
            contains(missing_resources.detail, "no audio weights"),
        "pure-text raw directory resolves unavailable without claiming audio");
  std::string create_error;
  check(ghostane::GemmaAudioTower::create(options, missing_resources, &create_error) == nullptr &&
            contains(create_error, "not available"),
        "audio tower creation refuses unavailable resources (HTTP layer maps to 501)");

  // Pure text source without raw flag (compatible package directory) stays unavailable.
  options.raw_safetensors = false;
  ghostane::GemmaAudioResources package_mode_resources;
  error.clear();
  check(ghostane::resolve_gemma_audio_resources(options, &package_mode_resources, &error) &&
            !package_mode_resources.available && package_mode_resources.source == "unavailable",
        "package-mode text directory without audio package stays unavailable");

  const fs::path partial_dir = temp / "partial-audio-weights";
  auto partial = full_audio_tensors();
  const std::string missing_name = partial.back().name;
  partial.pop_back();
  make_raw_fixture(partial_dir, true, partial);
  report = {};
  error.clear();
  check(ghostane::inspect_gemma_audio_safetensors_weights(partial_dir.string(), &report, &error) ==
                ghostane::GemmaAudioWeightInspection::kIncomplete &&
            contains(report.first_problem, missing_name),
        "partial audio inventory rejected as incomplete, naming the missing tensor");
  check(!ghostane::looks_like_gemma_audio_safetensors_directory(partial_dir.string()),
        "partial audio inventory is not advertised as audio-capable");
  options.model_dir = partial_dir.string();
  options.raw_safetensors = true;
  ghostane::GemmaAudioResources partial_resources;
  error.clear();
  check(ghostane::resolve_gemma_audio_resources(options, &partial_resources, &error) &&
            !partial_resources.available && contains(partial_resources.detail, "incomplete audio resources"),
        "partial audio weights resolve to incomplete unavailable diagnostic");

  const fs::path bad_dtype_dir = temp / "bad-dtype-audio";
  auto bad_dtype = full_audio_tensors();
  bad_dtype.front().dtype = "F16";
  make_raw_fixture(bad_dtype_dir, true, bad_dtype);
  report = {};
  error.clear();
  check(ghostane::inspect_gemma_audio_safetensors_weights(bad_dtype_dir.string(), &report, &error) ==
                ghostane::GemmaAudioWeightInspection::kIncomplete &&
            contains(report.first_problem, "unsupported dtype") && contains(report.first_problem, bad_dtype.front().name),
        "unsupported audio tensor dtype is rejected with tensor diagnostic");

  const fs::path bad_shape_dir = temp / "bad-shape-audio";
  auto bad_shape = full_audio_tensors();
  bad_shape.front().shape = {7};
  make_raw_fixture(bad_shape_dir, true, bad_shape);
  report = {};
  error.clear();
  check(ghostane::inspect_gemma_audio_safetensors_weights(bad_shape_dir.string(), &report, &error) ==
                ghostane::GemmaAudioWeightInspection::kIncomplete &&
            contains(report.first_problem, "unexpected shape"),
        "wrong audio tensor shape is rejected with tensor diagnostic");

  const fs::path corrupt_dir = temp / "corrupt-audio";
  write_bytes(corrupt_dir / "config.json", raw_config(true));
  write_bytes(corrupt_dir / "tokenizer.json", "{}\n");
  write_bytes(corrupt_dir / "model.safetensors", "not a safetensors header");
  report = {};
  error.clear();
  check(ghostane::inspect_gemma_audio_safetensors_weights(corrupt_dir.string(), &report, &error) ==
                ghostane::GemmaAudioWeightInspection::kIncomplete &&
            !error.empty(),
        "corrupt audio safetensors is not advertised as available");

  // MIL graph construction with the synthetic provider.
  SyntheticAudioWeightProvider provider;
  ghostane::GemmaAudioProgramBuild build;
  error.clear();
  const bool built = ghostane::build_gemma_audio_mlprogram(provider, 512, &build, &error);
  check(built, "audio_512 MIL program builds from provider interface: " + error);
  std::string usage_problem;
  check(provider.all_used_once(&usage_problem), "graph consumes every canonical audio tensor exactly once: " + usage_problem);
  check(provider.tensor_calls() == 248 && provider.scalar_calls() == 480 && provider.floats_calls() == 24,
        "graph requests 248 weights, 480 scalar clamps and 24 float vectors");
  // With 480 distinct synthetic clip bounds (no const dedup) the graph emits
  // 3239 MIL ops: official T36 conversion is 3069 because 170 repeated bound
  // constants are deduplicated by make_const.
  check(build.bucket_tokens == 512 && build.bucket_frames == 2048 && build.operation_count == 3239 &&
            build.weight_blob_count == 29,
        "audio_512 graph serializes 3239 MIL ops with 29 derived blobs for distinct clip bounds");
  check(contains(build.model_bytes, "audio_512") && contains(build.model_bytes, "input_features") &&
            contains(build.model_bytes, "conv_mask0") && contains(build.model_bytes, "attention_bias") &&
            contains(build.model_bytes, "audio_tokens"),
        "serialized ML Program declares audio_512 inputs/outputs");
  check(!build.weight_bytes.empty() && build.weight_blob_count > 0,
        "derived relative-key/query-scale blobs are serialized");
  error.clear();
  check(!ghostane::build_gemma_audio_mlprogram(provider, 0, &build, &error) && contains(error, "multiple of 32"),
        "zero bucket size rejected by MIL builder");
  error.clear();
  check(!ghostane::build_gemma_audio_mlprogram(provider, 33, &build, &error) && contains(error, "multiple of 32"),
        "non-multiple-of-32 bucket rejected by MIL builder");
}

void test_audio_cache_keys_and_entries(const fs::path &temp) {
  std::printf("\n[audio content-addressed cache keys, manifests, invalidation and tamper recovery]\n");
  const fs::path source = temp / "cache-source";
  make_raw_fixture(source, true, {{"text.weight", "BF16", {2, 2}}});
  ghostane::CoreMlSourceFingerprint source_a;
  std::string error;
  check(ghostane::compute_gemma_audio_source_fingerprint(source.string(), &source_a, &error),
        "raw audio source fingerprint succeeds: " + error);
  const ghostane::CoreMlCacheConfig generation_config = ghostane::gemma_audio_cache_config("");
  const std::string key_a = ghostane::gemma_audio_generated_cache_key(source_a, generation_config);
  ghostane::CoreMlSourceFingerprint source_b;
  check(ghostane::compute_gemma_audio_source_fingerprint(source.string(), &source_b, &error) &&
            source_b.sha256 == source_a.sha256 && source_b.files == source_a.files && key_a.size() == 64,
        "same source + config yields deterministic content-addressed key");

  const ghostane::CoreMlCachePaths generated_paths =
      ghostane::gemma_audio_generated_cache_paths((temp / "cache").string(), key_a);
  check(contains(generated_paths.entry_dir, "/audio_generated/" + key_a) &&
            generated_paths.artifact_dir == generated_paths.entry_dir + "/EmbeddingGemma2Audio.mlpackage",
        "generated package cache path is content-addressed under audio_generated");

  write_bytes(source / "config.json", raw_config(true) + "\n");
  ghostane::CoreMlSourceFingerprint source_config_changed;
  check(ghostane::compute_gemma_audio_source_fingerprint(source.string(), &source_config_changed, &error) &&
            ghostane::gemma_audio_generated_cache_key(source_config_changed, generation_config) != key_a,
        "config.json change invalidates generated audio cache key");
  const std::string changed_key = ghostane::gemma_audio_generated_cache_key(source_config_changed, generation_config);
  write_bytes(source / "config.json", raw_config(true));
  write_bytes(source / "model.safetensors", read_bytes(source / "model.safetensors") + "x");
  ghostane::CoreMlSourceFingerprint source_weights_changed;
  check(ghostane::compute_gemma_audio_source_fingerprint(source.string(), &source_weights_changed, &error) &&
            ghostane::gemma_audio_generated_cache_key(source_weights_changed, generation_config) != key_a &&
            ghostane::gemma_audio_generated_cache_key(source_weights_changed, generation_config) != changed_key,
        "model.safetensors change invalidates generated audio cache key");
  write_bytes(source / "model.safetensors", read_bytes(source / "model.safetensors").substr(0, read_bytes(source / "model.safetensors").size() - 1));
  ghostane::CoreMlSourceFingerprint source_restored;
  check(ghostane::compute_gemma_audio_source_fingerprint(source.string(), &source_restored, &error) &&
            ghostane::gemma_audio_generated_cache_key(source_restored, generation_config) == key_a,
        "restoring source restores original key");

  ghostane::CoreMlCacheConfig other_version = generation_config;
  other_version.converter_version = "future-graph-v2";
  check(ghostane::gemma_audio_generated_cache_key(source_a, other_version) != key_a,
        "converter version isolates incompatible generated graph entries");
  ghostane::CoreMlCacheConfig other_profile = generation_config;
  other_profile.profile = "fp16-other";
  check(ghostane::gemma_audio_generated_cache_key(source_a, other_profile) != key_a,
        "profile isolates generated audio cache entries");
  ghostane::CoreMlCacheConfig other_bucket = generation_config;
  other_bucket.bucket_tokens = 64;
  check(ghostane::gemma_audio_generated_cache_key(source_a, other_bucket) != key_a,
        "bucket tokens isolate generated audio cache entries");

  std::string reason;
  check(ghostane::validate_coreml_cache_entry(generated_paths, source_a, generation_config, &reason) ==
            ghostane::CoreMlCacheValidation::kMiss,
        "absent generated audio entry is a miss");

  auto write_generated_fixture = [&](const fs::path &staging) {
    write_bytes(staging / "EmbeddingGemma2Audio.mlpackage/Manifest.json", "{\"fixture\":\"audio\"}\n");
    write_bytes(staging / "EmbeddingGemma2Audio.mlpackage/Data/com.apple.CoreML/model.mlmodel", "synthetic-audio-model");
    write_bytes(staging / "EmbeddingGemma2Audio.mlpackage/Data/com.apple.CoreML/weights/weight.bin", "synthetic-audio-weight");
    write_bytes(staging / "conversion_report.json", "{\"format\":\"synthetic-audio-report\"}\n");
  };

  std::string staging;
  check(ghostane::prepare_gemma_audio_generation_staging(generated_paths, &staging, &error),
        "unique generated audio staging directory prepared: " + error);
  write_generated_fixture(staging);
  ghostane::CoreMlCacheManifest manifest;
  error.clear();
  check(ghostane::publish_gemma_audio_generated_entry(generated_paths, staging, source_a, generation_config, &manifest,
                                                     &error),
        "generated audio entry published atomically: " + error);
  ghostane::discard_gemma_audio_generation_staging(staging);
  check(manifest.cache_key == key_a && manifest.artifact_directory == "EmbeddingGemma2Audio.mlpackage" &&
            manifest.generated_files.size() == 1 && manifest.generated_files.front().path == "conversion_report.json" &&
            manifest.config.converter_version == ghostane::kGemmaAudioConverterVersion,
        "generated manifest records key, package directory, report inventory and converter version");
  reason.clear();
  check(ghostane::validate_coreml_cache_entry(generated_paths, source_a, generation_config, &reason) ==
            ghostane::CoreMlCacheValidation::kHit &&
            contains(reason, "3 compiled files") && contains(reason, "1 generated assets"),
        "published generated audio entry verifies manifest/package/report checksums: " + reason);

  write_bytes(generated_paths.entry_dir + "/conversion_report.json", "tampered-report");
  reason.clear();
  check(ghostane::validate_coreml_cache_entry(generated_paths, source_a, generation_config, &reason) ==
            ghostane::CoreMlCacheValidation::kInvalid && contains(reason, "generated asset"),
        "tampered conversion report invalidates generated entry: " + reason);
  error.clear();
  check(ghostane::invalidate_gemma_audio_generated_entry(generated_paths, &error) &&
            !fs::exists(generated_paths.manifest_path) && !fs::exists(generated_paths.artifact_dir),
        "invalid generated entry removes manifest and package assets for recovery");
  check(ghostane::prepare_gemma_audio_generation_staging(generated_paths, &staging, &error),
        "staging available after invalidation");
  write_generated_fixture(staging);
  error.clear();
  check(ghostane::publish_gemma_audio_generated_entry(generated_paths, staging, source_a, generation_config, &manifest,
                                                     &error),
        "regenerated audio entry republishes after invalidation: " + error);
  ghostane::discard_gemma_audio_generation_staging(staging);
  check(ghostane::validate_coreml_cache_entry(generated_paths, source_a, generation_config, &reason) ==
            ghostane::CoreMlCacheValidation::kHit,
        "recovered generated audio entry validates as a hit");

  write_bytes(generated_paths.artifact_dir + "/Data/com.apple.CoreML/weights/weight.bin", "tampered-weight");
  reason.clear();
  check(ghostane::validate_coreml_cache_entry(generated_paths, source_a, generation_config, &reason) ==
            ghostane::CoreMlCacheValidation::kInvalid &&
                (contains(reason, "artifact size mismatch") || contains(reason, "artifact checksum")),
        "tampered generated package weight invalidates generated entry: " + reason);
  error.clear();
  check(ghostane::invalidate_gemma_audio_generated_entry(generated_paths, &error), "tampered generated package invalidated");
  check(ghostane::prepare_gemma_audio_generation_staging(generated_paths, &staging, &error),
        "staging after weight tamper");
  write_generated_fixture(staging);
  check(ghostane::publish_gemma_audio_generated_entry(generated_paths, staging, source_a, generation_config, &manifest,
                                                      &error),
        "republish after weight tamper");
  ghostane::discard_gemma_audio_generation_staging(staging);

  // Compiled artifact cache: key binds generated package + raw source + runtime config.
  ghostane::CoreMlSourceFingerprint compile_source;
  error.clear();
  check(ghostane::fingerprint_gemma_audio_compiled_source(generated_paths.artifact_dir, &source_a, &compile_source,
                                                           &error) &&
            compile_source.files.size() == 6 && compile_source.sha256.size() == 64,
        "compiled source fingerprint covers 3 package files + 3 raw source files: " + error);
  const ghostane::CoreMlCacheConfig compile_config = ghostane::gemma_audio_cache_config("TestOS 1.0");
  const std::string compile_key = ghostane::compute_coreml_cache_key(compile_source, compile_config);
  const ghostane::CoreMlCachePaths compiled_paths = ghostane::gemma_audio_compiled_cache_paths((temp / "cache").string(), compile_key);
  check(contains(compiled_paths.entry_dir, "/coreml_audio/" + compile_key) &&
            compiled_paths.artifact_dir == compiled_paths.entry_dir + "/EmbeddingGemma2Audio.mlmodelc",
        "compiled audio cache path uses coreml_audio/<key>/EmbeddingGemma2Audio.mlmodelc");
  ghostane::CoreMlSourceFingerprint compile_source_config;
  check(ghostane::fingerprint_gemma_audio_compiled_source(generated_paths.artifact_dir, &source_config_changed,
                                                           &compile_source_config, &error) &&
            ghostane::compute_coreml_cache_key(compile_source_config, compile_config) != compile_key,
        "raw config change invalidates compiled audio cache key even with identical package bytes");
  ghostane::CoreMlCacheConfig compile_os_changed = compile_config;
  compile_os_changed.os_version = "TestOS 2.0";
  check(ghostane::compute_coreml_cache_key(compile_source, compile_os_changed) != compile_key,
        "OS version isolates compiled audio cache entries");
  ghostane::CoreMlCacheConfig compile_version_changed = compile_config;
  compile_version_changed.converter_version = "future-graph-v2";
  check(ghostane::compute_coreml_cache_key(compile_source, compile_version_changed) != compile_key,
        "converter version isolates compiled audio cache entries");

  reason.clear();
  check(ghostane::validate_coreml_cache_entry(compiled_paths, compile_source, compile_config, &reason) ==
            ghostane::CoreMlCacheValidation::kMiss,
        "absent compiled audio entry is a miss");
  std::string artifact_staging;
  error.clear();
  check(ghostane::prepare_coreml_staging_path(compiled_paths, &artifact_staging, &error),
        "compiled audio staging path prepared");
  write_bytes(fs::path(artifact_staging) / "model.mil", "compiled-audio-model");
  write_bytes(fs::path(artifact_staging) / "weights/weight.bin", "compiled-audio-weight");
  ghostane::CoreMlCacheManifest compile_manifest;
  error.clear();
  check(ghostane::build_coreml_cache_manifest(compile_source, compile_config, artifact_staging,
                                              ghostane::kGemmaAudioArtifactDirName, &compile_manifest, &error),
        "compiled audio manifest built with audio artifact directory: " + error);
  check(compile_manifest.artifact_directory == "EmbeddingGemma2Audio.mlmodelc" &&
            compile_manifest.config.converter_version == ghostane::kGemmaAudioConverterVersion,
        "compiled audio manifest records audio artifact name and converter version");
  error.clear();
  check(ghostane::publish_coreml_cache_entry(compiled_paths, artifact_staging, compile_manifest, &error),
        "compiled audio cache entry published: " + error);
  reason.clear();
  check(ghostane::validate_coreml_cache_entry(compiled_paths, compile_source, compile_config, &reason) ==
            ghostane::CoreMlCacheValidation::kHit &&
            contains(reason, "2 compiled files"),
        "compiled audio cache validates checksum manifest: " + reason);
  write_bytes(compiled_paths.artifact_dir + "/weights/weight.bin", "tampered-compiled-weight");
  reason.clear();
  check(ghostane::validate_coreml_cache_entry(compiled_paths, compile_source, compile_config, &reason) ==
            ghostane::CoreMlCacheValidation::kInvalid &&
                (contains(reason, "artifact size mismatch") || contains(reason, "artifact checksum")),
        "tampered compiled audio artifact invalidates compiled cache: " + reason);
  error.clear();
  check(ghostane::invalidate_coreml_cache_entry(compiled_paths, &error) && !fs::exists(compiled_paths.manifest_path) &&
            !fs::exists(compiled_paths.artifact_dir),
        "invalid compiled audio entry is removed before recompilation");
}

}  // namespace

int main(int argc, char **argv) {
  if (argc >= 3 && std::string(argv[1]) == "convert") {
    if (argc < 5) {
      std::fprintf(stderr, "usage: gemma_audio_tests convert <official-model-dir> <out-parent-dir> <bucket-tokens>\n");
      return 2;
    }
    ghostane::GemmaAudioConversionReport report;
    std::string error;
    const bool ok = ghostane::generate_gemma_audio_coreml_package(argv[2], argv[3], std::atoi(argv[4]), &report, &error);
    if (!ok) {
      std::fprintf(stderr, "conversion failed: %s\n", error.c_str());
      return 1;
    }
    std::printf("converted bucket=%d model_bytes=%llu weight_bytes=%llu ops=%zu blobs=%zu report=%s\n",
                report.bucket_tokens, static_cast<unsigned long long>(report.model_bytes),
                static_cast<unsigned long long>(report.weight_bytes), report.operation_count, report.weight_blob_count,
                report.report_path.c_str());
    return 0;
  }
  if (argc >= 4 && std::string(argv[1]) == "mel") {
    ghostane::DecodedAudio decoded;
    std::string error;
    if (!ghostane::decode_audio_source(argv[2], &decoded, &error)) {
      std::fprintf(stderr, "decode failed: %s\n", error.c_str());
      return 1;
    }
    std::vector<float> mel;
    int frames = 0;
    if (!ghostane::compute_gemma_mel_spectrogram(decoded.samples, &mel, &frames, &error)) {
      std::fprintf(stderr, "mel failed: %s\n", error.c_str());
      return 1;
    }
    FILE *out = std::fopen(argv[3], "wb");
    if (out == nullptr) return 1;
    std::fwrite(mel.data(), sizeof(float), mel.size(), out);
    std::fclose(out);
    std::printf("mel frames=%d values=%zu\n", frames, mel.size());
    return 0;
  }
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const fs::path temp = make_temp_dir("ghostane-gemma-audio-tests");
  test_audio_weight_inventory_and_degradation(temp);
  test_audio_cache_keys_and_entries(temp);

  int failures = g_failures;
  auto check_audio = [&](bool condition, const char *message) {
    if (!condition) {
      std::fprintf(stderr, "FAIL: %s\n", message);
      ++failures;
    }
  };
  std::string error;
  check_audio(!ghostane::validate_audio_source_reference("http://example.com/a.wav", &error),
              "remote http audio URL must be rejected");
  check_audio(error.find("never downloads") != std::string::npos, "remote rejection diagnostic");
  check_audio(!ghostane::validate_audio_source_reference("https://example.com/a.wav", &error),
              "remote https audio URL must be rejected");
  check_audio(!ghostane::validate_audio_source_reference("file:///tmp/a.wav", &error), "file URI scheme must be rejected");
  check_audio(ghostane::validate_audio_source_reference("data:audio/wav;base64,UklGRg==", &error),
              "data audio URI must be accepted");
  check_audio(!ghostane::validate_audio_source_reference("data:image/png;base64,AAAA", &error),
              "non-audio data URI must be rejected");
  if (argc >= 2) {
    const std::string audio_dir = argv[1];
    for (const char *name : {"tone440_0.8s.wav", "chirp_0.5s.wav", "tone1k_1.6s.wav", "speech.wav"}) {
      ghostane::DecodedAudio decoded;
      const bool ok = ghostane::decode_audio_source(audio_dir + "/" + name, &decoded, &error);
      if (!ok) {
        std::fprintf(stderr, "FAIL: decode %s: %s\n", name, error.c_str());
        ++failures;
        continue;
      }
      ghostane::GemmaAudioFeatures features;
      if (!ghostane::compute_gemma_audio_features(decoded, 512, &features, &error)) {
        std::fprintf(stderr, "FAIL: features %s: %s\n", name, error.c_str());
        ++failures;
        continue;
      }
      bool finite = true;
      for (float v : features.input_features) finite = finite && std::isfinite(v);
      check_audio(finite && features.real_frames > 0 && features.valid_tokens > 0 && features.valid_tokens <= 512,
                  "audio features finite and bounded");
      std::printf("audio %s samples=%zu frames=%d valid_tokens=%d\n", name, decoded.samples.size(), features.real_frames,
                  features.valid_tokens);
    }
  }
  std::error_code ec;
  fs::remove_all(temp, ec);
  std::printf("\n%d checks, %d failures\n", g_checks, failures);
  if (failures == 0) std::printf("gemma_audio_tests: PASS\n");
  return failures == 0 ? 0 : 1;
}
