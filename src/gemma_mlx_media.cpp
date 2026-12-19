#include "gemma_mlx_media.h"

#include <algorithm>
#include <exception>
#include <filesystem>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "gemma_audio_converter.h"
#include "gemma_mlx_converter.h"
#include "gemma_vision_converter.h"
#include "wemm_weights.h"

namespace ghostane {
namespace {

namespace fs = std::filesystem;

bool is_vision_tensor(const std::string &name) {
  return name.rfind("vision_tower.", 0) == 0 || name.rfind("embed_vision.", 0) == 0;
}

bool is_audio_tensor(const std::string &name) {
  return name.rfind("audio_tower.", 0) == 0 || name.rfind("embed_audio.", 0) == 0;
}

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

bool inspect_gemma_mlx_media(const std::string &model_dir, GemmaMlxMediaInspection *out, std::string *error) {
  if (out == nullptr) {
    if (error != nullptr) *error = "MLX media inspection output is null";
    return false;
  }
  *out = GemmaMlxMediaInspection{};
  try {
    Json config;
    GemmaMlxQuantizationPlan plan;
    if (!gemma_mlx_load_media_plan(model_dir, &config, &plan, error)) return false;
    const SafetensorsFile file = SafetensorsFile::open_readonly(model_dir + "/model.safetensors");
    const std::vector<std::string> names = file.tensor_names();
    std::size_t vision_observed = 0;
    std::size_t audio_observed = 0;
    for (const std::string &name : names) {
      if (is_vision_tensor(name)) ++vision_observed;
      if (is_audio_tensor(name)) ++audio_observed;
    }
    out->vision.present = vision_observed != 0;
    out->vision.observed_tensors = vision_observed;
    out->vision.source_dtype = plan.vision_tower.present ? plan.vision_tower.source_dtype : std::string();
    out->vision.quantized_modules = plan.vision_tower.quantized_modules();
    out->vision.high_precision_modules = plan.vision_tower.high_precision_modules();
    out->audio.present = audio_observed != 0;
    out->audio.observed_tensors = audio_observed;
    out->audio.source_dtype = plan.audio_tower.present ? plan.audio_tower.source_dtype : std::string();
    out->audio.quantized_modules = plan.audio_tower.quantized_modules();
    out->audio.high_precision_modules = plan.audio_tower.high_precision_modules();

    if (out->vision.present) {
      std::string problem;
      if (validate_gemma_vision_mlx_source(model_dir, plan, &problem)) {
        out->vision.valid = true;
        out->vision.detail = "valid MLX vision tower (" + std::to_string(out->vision.observed_tensors) +
                             " tensors, source_dtype=" + out->vision.source_dtype + ", quantized_modules=" +
                             std::to_string(out->vision.quantized_modules) + ", high_precision_modules=" +
                             std::to_string(out->vision.high_precision_modules) + ")";
      } else {
        out->vision.valid = false;
        out->vision.first_problem = problem;
        out->vision.detail = problem;
      }
    } else {
      out->vision.detail = "model.safetensors contains no vision_tower/embed_vision tensors";
    }

    if (out->audio.present) {
      std::string problem;
      if (validate_gemma_audio_mlx_source(model_dir, plan, &problem)) {
        out->audio.valid = true;
        out->audio.detail = "valid MLX audio tower (" + std::to_string(out->audio.observed_tensors) +
                            " tensors, source_dtype=" + out->audio.source_dtype + ", quantized_modules=" +
                            std::to_string(out->audio.quantized_modules) + ", high_precision_modules=" +
                            std::to_string(out->audio.high_precision_modules) + ")";
      } else {
        out->audio.valid = false;
        out->audio.first_problem = problem;
        out->audio.detail = problem;
      }
    } else {
      out->audio.detail = "model.safetensors contains no audio_tower/embed_audio tensors";
    }
    if (error != nullptr) error->clear();
    return true;
  } catch (const std::exception &e) {
    if (error != nullptr) *error = "cannot inspect MLX media towers: " + std::string(e.what());
    return false;
  }
}

bool generate_gemma_mlx_vision_package(const std::string &model_dir, const std::string &output_dir,
                                       const std::string &raw_source_fingerprint,
                                       GemmaVisionConversionReport *report, std::string *error) {
  try {
    Json config;
    GemmaMlxQuantizationPlan plan;
    if (!gemma_mlx_load_media_plan(model_dir, &config, &plan, error)) return false;
    if (!plan.vision_tower.present) {
      if (error != nullptr) *error = "Gemma vision conversion failed: MLX source has no vision_tower/embed_vision tensors";
      return false;
    }
    return generate_gemma_vision_mlx_coreml_package(model_dir, plan, output_dir, raw_source_fingerprint, report,
                                                   error);
  } catch (const std::exception &e) {
    if (error != nullptr) *error = "Gemma vision conversion failed: " + std::string(e.what());
    return false;
  }
}

bool generate_gemma_mlx_audio_package(const std::string &model_dir, const std::string &output_dir,
                                      int bucket_tokens, GemmaAudioConversionReport *report, std::string *error) {
  try {
    Json config;
    GemmaMlxQuantizationPlan plan;
    if (!gemma_mlx_load_media_plan(model_dir, &config, &plan, error)) return false;
    if (!plan.audio_tower.present) {
      if (error != nullptr) *error = "Gemma audio conversion failed: MLX source has no audio_tower/embed_audio tensors";
      return false;
    }
    return generate_gemma_audio_mlx_coreml_package(model_dir, plan, output_dir, bucket_tokens, report, error);
  } catch (const std::exception &e) {
    if (error != nullptr) *error = "Gemma audio conversion failed: " + std::string(e.what());
    return false;
  }
}

bool gemma_mlx_media_weight_sources(const GemmaVisionResources &vision, const GemmaAudioResources &audio,
                                    const CoreMlSourceFingerprint &mlx_source,
                                    std::vector<std::pair<std::string, std::string>> *components,
                                    std::string *error) {
  if (components == nullptr) {
    if (error != nullptr) *error = "MLX media weight source output is null";
    return false;
  }
  auto source_digest = [&](const std::string &relative, std::string *digest) {
    for (const CoreMlFileDigest &entry : mlx_source.files) {
      if (entry.path == relative) {
        *digest = entry.sha256;
        return true;
      }
    }
    return false;
  };
  std::vector<std::pair<std::string, std::string>> appended;
  if (vision.available) {
    if (vision.source == "mlx-native") {
      for (const char *relative : {"config.json", "model.safetensors"}) {
        std::string digest;
        if (!source_digest(relative, &digest)) {
          if (error != nullptr) {
            *error = std::string("MLX vision tower source digest is missing '") + relative + "'";
          }
          return false;
        }
        appended.emplace_back(std::string("media/vision/mlx/") + relative, digest);
      }
    } else {
      if (!collect_package_files(vision.package_path, "media/vision/EmbeddingGemma2Vision.mlpackage/", &appended,
                                 error)) {
        return false;
      }
      std::error_code ec;
      if (vision.position_embeddings_path.empty() ||
          !fs::is_regular_file(vision.position_embeddings_path, ec)) {
        if (error != nullptr) {
          *error = "missing companion vision position table '" + vision.position_embeddings_path + "'";
        }
        return false;
      }
      try {
        appended.emplace_back("media/vision/position_embeddings.f16",
                              sha256_file(vision.position_embeddings_path));
      } catch (const std::exception &exception) {
        if (error != nullptr) {
          *error = "cannot hash companion vision position table '" + vision.position_embeddings_path + "': " +
                   exception.what();
        }
        return false;
      }
    }
  }
  if (audio.available) {
    if (audio.source == "mlx-native") {
      for (const char *relative : {"config.json", "model.safetensors"}) {
        std::string digest;
        if (!source_digest(relative, &digest)) {
          if (error != nullptr) {
            *error = std::string("MLX audio tower source digest is missing '") + relative + "'";
          }
          return false;
        }
        appended.emplace_back(std::string("media/audio/mlx/") + relative, digest);
      }
    } else if (!collect_package_files(audio.package_path, "media/audio/EmbeddingGemma2Audio.mlpackage/",
                                      &appended, error)) {
      return false;
    }
  }
  std::sort(appended.begin(), appended.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
  for (const auto &entry : appended) components->push_back(entry);
  if (error != nullptr) error->clear();
  return true;
}

}  // namespace ghostane
