#include "gemma_audio_cache.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <unistd.h>

#include "wemm_weights.h"

namespace ghostane {
namespace {

namespace fs = std::filesystem;

std::string trim_trailing_slashes(std::string value) {
  while (value.size() > 1 && value.back() == '/') value.pop_back();
  return value;
}

std::string join_path(const std::string &base, const std::string &child) {
  const std::string trimmed = trim_trailing_slashes(base);
  if (trimmed.empty()) return child;
  if (trimmed == "/") return "/" + child;
  return trimmed + "/" + child;
}

std::string aggregate_source_fingerprint(const std::vector<CoreMlFileDigest> &files) {
  std::string material = "ghostane-embed-coreml-source-fingerprint/1\n";
  for (const CoreMlFileDigest &file : files) {
    material += file.path;
    material.push_back('\0');
    material += std::to_string(file.bytes);
    material.push_back('\0');
    material += file.sha256;
    material.push_back('\n');
  }
  return sha256_bytes(material);
}

bool digest_regular_file(const fs::path &path, const std::string &relative, CoreMlFileDigest *out,
                         std::string *error) {
  std::error_code ec;
  if (!fs::is_regular_file(path, ec) || ec) {
    if (error != nullptr) *error = "required cache asset is missing or not a regular file: '" + path.string() + "'";
    return false;
  }
  const std::uint64_t bytes = static_cast<std::uint64_t>(fs::file_size(path, ec));
  if (ec) {
    if (error != nullptr) *error = "cannot stat cache asset '" + path.string() + "': " + ec.message();
    return false;
  }
  std::string sha256;
  try {
    sha256 = sha256_file(path.string());
  } catch (const std::exception &exception) {
    if (error != nullptr) *error = "cannot hash cache asset '" + path.string() + "': " + exception.what();
    return false;
  }
  *out = CoreMlFileDigest{relative, bytes, sha256};
  return true;
}

}  // namespace

CoreMlCacheConfig gemma_audio_cache_config(const std::string &os_version) {
  CoreMlCacheConfig config;
  config.model_name = "embeddinggemma-2-audio";
  config.function_name = "audio_512";
  config.bucket_tokens = 512;
  config.compute_units = "cpuAndNeuralEngine";
  config.profile = "fp16";
  config.requested_quant = "original";
  config.converter_version = kGemmaAudioConverterVersion;
  config.os_version = os_version;
  return config;
}

bool compute_gemma_audio_source_fingerprint(const std::string &model_dir, CoreMlSourceFingerprint *out,
                                            std::string *error) {
  if (out == nullptr) {
    if (error != nullptr) *error = "audio source fingerprint output is null";
    return false;
  }
  // Reuse the raw safetensors aggregate over every regular file (config.json,
  // model.safetensors, tokenizer.json, extras), sorted by relative path. This
  // keeps audio and text source identity consistent and makes any source
  // config/weights change select a new audio cache entry.
  return compute_gemma_raw_source_fingerprint(model_dir, out, error);
}

std::string gemma_audio_generated_cache_key(const CoreMlSourceFingerprint &source, const CoreMlCacheConfig &config) {
  return compute_coreml_cache_key(source, config);
}

CoreMlCachePaths gemma_audio_generated_cache_paths(const std::string &cache_dir, const std::string &cache_key) {
  CoreMlCachePaths paths;
  paths.cache_dir = cache_dir;
  paths.root_dir = join_path(cache_dir, kGemmaAudioGeneratedRootName);
  paths.entry_dir = join_path(paths.root_dir, cache_key);
  paths.manifest_path = join_path(paths.entry_dir, kCoreMlManifestName);
  paths.artifact_dir = join_path(paths.entry_dir, kGemmaAudioPackageDirName);
  return paths;
}

CoreMlCachePaths gemma_audio_compiled_cache_paths(const std::string &cache_dir, const std::string &cache_key) {
  CoreMlCachePaths paths;
  paths.cache_dir = cache_dir;
  paths.root_dir = join_path(cache_dir, kGemmaAudioCompiledRootName);
  paths.entry_dir = join_path(paths.root_dir, cache_key);
  paths.manifest_path = join_path(paths.entry_dir, kCoreMlManifestName);
  paths.artifact_dir = join_path(paths.entry_dir, kGemmaAudioArtifactDirName);
  return paths;
}

bool fingerprint_gemma_audio_compiled_source(const std::string &package_dir,
                                             const CoreMlSourceFingerprint *raw_source,
                                             CoreMlSourceFingerprint *out, std::string *error) {
  if (out == nullptr) {
    if (error != nullptr) *error = "compiled audio source fingerprint output is null";
    return false;
  }
  std::vector<CoreMlFileDigest> files;
  const fs::path package(package_dir);
  for (const char *relative : {"Manifest.json", "Data/com.apple.CoreML/model.mlmodel",
                               "Data/com.apple.CoreML/weights/weight.bin"}) {
    CoreMlFileDigest digest;
    const std::string relative_path = std::string(kGemmaAudioPackageDirName) + "/" + relative;
    if (!digest_regular_file(package / relative, relative_path, &digest, error)) return false;
    files.push_back(std::move(digest));
  }
  if (raw_source != nullptr) {
    for (const CoreMlFileDigest &entry : raw_source->files) {
      CoreMlFileDigest digest = entry;
      digest.path = "source/" + entry.path;
      files.push_back(std::move(digest));
    }
  }
  std::sort(files.begin(), files.end(),
            [](const CoreMlFileDigest &left, const CoreMlFileDigest &right) { return left.path < right.path; });
  CoreMlSourceFingerprint fingerprint;
  fingerprint.sha256 = aggregate_source_fingerprint(files);
  fingerprint.files = std::move(files);
  *out = std::move(fingerprint);
  if (error != nullptr) error->clear();
  return true;
}

bool prepare_gemma_audio_generation_staging(const CoreMlCachePaths &paths, std::string *staging_dir,
                                            std::string *error) {
  std::error_code ec;
  fs::create_directories(paths.entry_dir, ec);
  if (ec) {
    if (error != nullptr) {
      *error = "cannot create audio cache directory '" + paths.entry_dir + "' under cache root '" + paths.cache_dir +
               "': " + ec.message() + " (check --cache-dir / GHOST_ANE_EMBED_CACHE_DIR writability)";
    }
    return false;
  }
  static std::atomic<unsigned long long> sequence{0};
  for (int attempt = 0; attempt < 100; ++attempt) {
    const std::string candidate = join_path(
        paths.entry_dir, ".staging-audio-generated-" + std::to_string(static_cast<long long>(::getpid())) + "-" +
                              std::to_string(++sequence));
    std::error_code exists_ec;
    if (!fs::exists(candidate, exists_ec)) {
      std::error_code mkdir_ec;
      fs::create_directory(candidate, mkdir_ec);
      if (mkdir_ec) {
        if (error != nullptr) *error = "cannot create audio conversion staging directory '" + candidate + "': " + mkdir_ec.message();
        return false;
      }
      if (staging_dir != nullptr) *staging_dir = candidate;
      return true;
    }
  }
  if (error != nullptr) *error = "cannot allocate a unique audio conversion staging directory below '" + paths.entry_dir + "'";
  return false;
}

void discard_gemma_audio_generation_staging(const std::string &staging_dir) {
  if (staging_dir.find("/.staging-audio-generated-") == std::string::npos) return;
  std::error_code ec;
  fs::remove_all(staging_dir, ec);
}

bool publish_gemma_audio_generated_entry(const CoreMlCachePaths &paths, const std::string &staging_dir,
                                         const CoreMlSourceFingerprint &source, const CoreMlCacheConfig &config,
                                         CoreMlCacheManifest *manifest_out, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    return false;
  };
  const fs::path staged(staging_dir);
  const fs::path staged_package = staged / kGemmaAudioPackageDirName;
  const fs::path staged_report = staged / kGemmaAudioReportName;
  std::error_code ec;
  if (!fs::is_directory(staged_package, ec)) return fail("staged audio package is missing: '" + staged_package.string() + "'");
  CoreMlFileDigest report_digest;
  std::string report_error;
  if (!digest_regular_file(staged_report, kGemmaAudioReportName, &report_digest, &report_error)) return fail(report_error);
  if (report_digest.bytes == 0) return fail("staged audio conversion report is empty");
  CoreMlCacheManifest manifest;
  std::string manifest_error;
  if (!build_coreml_cache_manifest(source, config, staged_package.string(), kGemmaAudioPackageDirName, &manifest,
                                   &manifest_error)) {
    return fail("cannot record generated audio cache manifest: " + manifest_error);
  }
  manifest.generated_files = {report_digest};
  fs::create_directories(paths.entry_dir, ec);
  if (ec) return fail("cannot create audio cache entry directory '" + paths.entry_dir + "': " + ec.message());
  // Publish the conversion report before the manifest-writing package publish;
  // a partial failure leaves no manifest, so the entry can only be a miss.
  const std::string target_report = join_path(paths.entry_dir, kGemmaAudioReportName);
  ec.clear();
  fs::remove(target_report, ec);
  ec.clear();
  fs::rename(staged_report, target_report, ec);
  if (ec) return fail("cannot publish audio conversion report '" + target_report + "': " + ec.message());
  std::string publish_error;
  if (!publish_coreml_cache_entry(paths, staged_package.string(), manifest, &publish_error)) {
    std::error_code cleanup_ec;
    fs::remove(target_report, cleanup_ec);
    return fail(publish_error);
  }
  if (manifest_out != nullptr) *manifest_out = std::move(manifest);
  if (error != nullptr) error->clear();
  return true;
}

bool invalidate_gemma_audio_generated_entry(const CoreMlCachePaths &paths, std::string *error) {
  std::string detail;
  const bool ok = invalidate_coreml_cache_entry(paths, &detail);
  std::error_code ec;
  const fs::path report = fs::path(paths.entry_dir) / kGemmaAudioReportName;
  if (fs::exists(report, ec) || fs::is_symlink(report, ec)) {
    ec.clear();
    fs::remove(report, ec);
    if (ec) detail += "cannot remove generated audio report '" + report.string() + "': " + ec.message() + "; ";
  }
  if (!detail.empty()) {
    if (error != nullptr) *error = detail;
    return false;
  }
  if (error != nullptr) error->clear();
  return ok;
}

}  // namespace ghostane
