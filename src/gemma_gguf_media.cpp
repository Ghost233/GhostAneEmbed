#include "gemma_gguf_media.h"

#include <algorithm>
#include <filesystem>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "wemm_weights.h"

namespace ghostane {
namespace {

namespace fs = std::filesystem;

bool collect_package_files(const std::string &package_path, const std::string &label_prefix,
                           std::vector<std::pair<std::string, std::string>> *out, std::string *error) {
  std::error_code ec;
  const fs::path package(package_path);
  if (!fs::is_directory(package, ec)) {
    if (error != nullptr) *error = "missing companion media package '" + package_path + "'";
    return false;
  }
  std::vector<std::pair<std::string, fs::path>> found;
  fs::recursive_directory_iterator it(package, fs::directory_options::none, ec);
  const fs::recursive_directory_iterator end;
  if (ec) {
    if (error != nullptr) *error = "cannot scan companion media package '" + package_path + "': " + ec.message();
    return false;
  }
  for (; it != end; it.increment(ec)) {
    if (ec) {
      if (error != nullptr) *error = "cannot scan companion media package '" + package_path + "': " + ec.message();
      return false;
    }
    std::error_code status_ec;
    const fs::file_status status = it->symlink_status(status_ec);
    if (status_ec) {
      if (error != nullptr) {
        *error = "cannot stat companion media source '" + it->path().string() + "': " + status_ec.message();
      }
      return false;
    }
    if (!fs::is_regular_file(status)) continue;
    const fs::path relative = it->path().lexically_relative(package);
    found.emplace_back(label_prefix + relative.generic_string(), it->path());
  }
  std::sort(found.begin(), found.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
  for (const auto &[label, path] : found) {
    std::string digest;
    try {
      digest = sha256_file(path.string());
    } catch (const std::exception &exception) {
      if (error != nullptr) {
        *error = "cannot hash companion media source '" + path.string() + "': " + exception.what();
      }
      return false;
    }
    out->emplace_back(label, digest);
  }
  return true;
}

}  // namespace

bool gemma_companion_media_weight_sources(const GemmaVisionResources &vision, const GemmaAudioResources &audio,
                                          std::vector<std::pair<std::string, std::string>> *components,
                                          std::string *error) {
  if (components == nullptr) {
    if (error != nullptr) *error = "companion media weight source output is null";
    return false;
  }
  std::vector<std::pair<std::string, std::string>> appended;
  if (vision.available) {
    if (!collect_package_files(vision.package_path, "media/vision/EmbeddingGemma2Vision.mlpackage/", &appended,
                               error)) {
      return false;
    }
    if (vision.position_embeddings_path.empty()) {
      if (error != nullptr) *error = "vision companion resources have no position_embeddings.f16 path";
      return false;
    }
    std::error_code ec;
    if (!fs::is_regular_file(vision.position_embeddings_path, ec)) {
      if (error != nullptr) *error = "missing companion vision position table '" + vision.position_embeddings_path + "'";
      return false;
    }
    std::string digest;
    try {
      digest = sha256_file(vision.position_embeddings_path);
    } catch (const std::exception &exception) {
      if (error != nullptr) {
        *error = "cannot hash companion vision position table '" + vision.position_embeddings_path + "': " +
                 exception.what();
      }
      return false;
    }
    appended.emplace_back("media/vision/position_embeddings.f16", digest);
  }
  if (audio.available) {
    if (!collect_package_files(audio.package_path, "media/audio/EmbeddingGemma2Audio.mlpackage/", &appended,
                               error)) {
      return false;
    }
  }
  std::sort(appended.begin(), appended.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
  for (const auto &entry : appended) components->push_back(entry);
  if (error != nullptr) error->clear();
  return true;
}

std::string gemma_gguf_media_text_bucket_cache_key(const CoreMlSourceFingerprint &source,
                                                   const std::string &source_dtype,
                                                   const std::string &function_name,
                                                   int bucket_tokens, int slots) {
  CoreMlCacheConfig config;
  config.model_name = "embeddinggemma-2";
  config.function_name = function_name;
  config.bucket_tokens = static_cast<std::size_t>(bucket_tokens < 0 ? 0 : bucket_tokens);
  config.compute_units = "cpuAndNeuralEngine";
  config.profile = "fp16";
  config.requested_quant = "original";
  config.source_dtype = source_dtype;
  // Generated package is OS-independent; slots are bound explicitly because
  // the function name alone does not encode the packed slot layout.
  config.os_version = "";
  config.converter_version = "native-gguf-multimodal-text-bucket-v1-slots" + std::to_string(slots);
  return compute_coreml_cache_key(source, config);
}

std::string gemma_gguf_media_text_bucket_dir(const std::string &cache_dir, const std::string &key) {
  return cache_dir + "/" + kGemmaGgufMediaTextRootName + "/" + key;
}

}  // namespace ghostane
