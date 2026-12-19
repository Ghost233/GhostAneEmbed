#include "gemma_audio.h"

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "coreml_cache.h"
#include "metrics.h"
#include "gemma_audio_converter.h"
#include "gemma_audio_cache.h"
#include "gemma_mlx_media.h"
#include "json_dom.h"
#include "wemm_weights.h"

@interface GAEGemmaAudioCoreMlHolder : NSObject
@property(nonatomic, strong) MLModel *model;
@end
@implementation GAEGemmaAudioCoreMlHolder
@end

namespace ghostane {
namespace {

namespace fs = std::filesystem;
constexpr const char *kAudioBucketFunction = kGemmaAudioFunctionName;
constexpr const char *kAudioPackageName = kGemmaAudioPackageName;
constexpr int kBucketTokens = kGemmaAudioBucketTokens;
constexpr int kBucketFrames = kGemmaAudioBucketFrames;
constexpr int kChunk = 12;
constexpr int kContext = 24;
constexpr int kBlocks = (kBucketTokens + kChunk - 1) / kChunk;
constexpr int kSoftDim = 512;

std::string ns_error(NSError *error) {
  if (error == nil) return "unknown Core ML error";
  const char *description = error.localizedDescription.UTF8String;
  const char *domain = error.domain.UTF8String;
  char suffix[96];
  std::snprintf(suffix, sizeof(suffix), " (%s code %ld)", domain ? domain : "?", static_cast<long>(error.code));
  return std::string(description ? description : "Core ML error") + suffix;
}

std::string device_name(id<MLComputeDeviceProtocol> device) {
  if (device == nil) return "unassigned";
  if ([device isKindOfClass:[MLNeuralEngineComputeDevice class]]) return "neural_engine";
  if ([device isKindOfClass:[MLCPUComputeDevice class]]) return "cpu";
  if ([device isKindOfClass:[MLGPUComputeDevice class]]) return "gpu";
  return std::string(NSStringFromClass([device class]).UTF8String);
}

bool regular_nonempty(const fs::path &path) {
  std::error_code ec;
  return fs::is_regular_file(path, ec) && fs::file_size(path, ec) > 0 && !ec;
}

bool validate_package(const fs::path &package, std::string *reason) {
  auto fail = [&](const std::string &message) {
    if (reason) *reason = message;
    return false;
  };
  std::error_code ec;
  if (!fs::is_directory(package, ec)) return fail("missing audio package directory '" + package.string() + "'");
  for (const char *relative : {"Manifest.json", "Data/com.apple.CoreML/model.mlmodel",
                               "Data/com.apple.CoreML/weights/weight.bin"}) {
    if (!regular_nonempty(package / relative)) {
      return fail("audio package '" + package.string() + "' is missing or has empty '" + relative + "'");
    }
  }
  // T54c1/T54c2: identify the actual tower from the ML Program function marker so a
  // vision/text package cannot be misread as companion audio media.
  auto read_text = [](const fs::path &path) {
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  };
  try {
    const Json manifest = Json::parse(read_text(package / "Manifest.json"));
    if (!manifest.is_object()) {
      return fail("audio package '" + package.string() + "' has a non-object Manifest.json");
    }
  } catch (const std::exception &exception) {
    return fail("audio package '" + package.string() + "' has invalid Manifest.json: " + exception.what());
  }
  const std::string model_bytes = read_text(package / "Data/com.apple.CoreML/model.mlmodel");
  if (model_bytes.find("audio_512") == std::string::npos) {
    return fail("audio package '" + package.string() +
                "' model.mlmodel does not declare the audio_512 function (wrong or corrupted companion media "
                "package; expected EmbeddingGemma2Audio.mlpackage)");
  }
  return true;
}

MLModel *load_model_from_compiled(NSString *compiled_path, MLModelConfiguration *configuration,
                                  std::string *error) {
  __block MLModel *model = nil;
  __block NSError *load_error = nil;
  dispatch_semaphore_t sem = dispatch_semaphore_create(0);
  [MLModel loadContentsOfURL:[NSURL fileURLWithPath:compiled_path]
                configuration:configuration
           completionHandler:^(MLModel *loaded, NSError *failure) {
             model = loaded;
             load_error = failure;
             dispatch_semaphore_signal(sem);
           }];
  dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
  if (model == nil && error != nullptr) *error = ns_error(load_error);
  return model;
}

bool compile_package_into(NSString *package_path, const std::string &staging_destination, std::string *error) {
  __block NSURL *compiled_url = nil;
  __block NSError *compile_error = nil;
  dispatch_semaphore_t sem = dispatch_semaphore_create(0);
  [MLModel compileModelAtURL:[NSURL fileURLWithPath:package_path]
           completionHandler:^(NSURL *url, NSError *failure) {
             compiled_url = url;
             compile_error = failure;
             dispatch_semaphore_signal(sem);
           }];
  dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
  if (compiled_url == nil) {
    if (error) *error = "audio Core ML package compilation failed: " + ns_error(compile_error);
    return false;
  }
  std::error_code ec;
  fs::remove_all(staging_destination, ec);
  NSError *copy_error = nil;
  if (![[NSFileManager defaultManager] copyItemAtURL:compiled_url
              toURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:staging_destination.c_str()]]
              error:&copy_error]) {
    if (error) *error = "cannot stage compiled audio Core ML model: " + ns_error(copy_error);
    fs::remove_all(staging_destination, ec);
    return false;
  }
  return true;
}

bool check_feature(MLFeatureDescription *feature, const char *name, const std::vector<NSInteger> &shape,
                   MLMultiArrayDataType dtype, std::string *error) {
  if (feature == nil || feature.type != MLFeatureTypeMultiArray || feature.multiArrayConstraint == nil) {
    if (error) *error = std::string("incompatible audio Core ML package: missing multi-array feature '") + name + "'";
    return false;
  }
  MLMultiArrayConstraint *constraint = feature.multiArrayConstraint;
  bool ok = constraint.dataType == dtype && constraint.shape.count == shape.size();
  for (std::size_t i = 0; ok && i < shape.size(); ++i) ok = constraint.shape[i].integerValue == shape[i];
  if (!ok) {
    if (error) *error = std::string("incompatible audio Core ML package: feature '") + name +
                        "' has an unexpected data type or shape";
  }
  return ok;
}

bool inspect_compute_plan(NSURL *compiled_url, MLModelConfiguration *configuration, GemmaAudioInfo *info,
                          std::string *error) {
  __block MLComputePlan *plan = nil;
  __block NSError *plan_error = nil;
  dispatch_semaphore_t sem = dispatch_semaphore_create(0);
  [MLComputePlan loadContentsOfURL:compiled_url
                     configuration:configuration
                 completionHandler:^(MLComputePlan *loaded, NSError *failure) {
                   plan = loaded;
                   plan_error = failure;
                   dispatch_semaphore_signal(sem);
                 }];
  dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
  if (plan == nil) {
    if (error) *error = "cannot inspect audio Core ML compute plan: " + ns_error(plan_error);
    return false;
  }
  MLModelStructureProgram *program = plan.modelStructure.program;
  if (program == nil) {
    if (error) *error = "audio Core ML package is not an ML Program";
    return false;
  }
  MLModelStructureProgramFunction *function = program.functions[@"audio_512"];
  if (function == nil) {
    if (error) *error = "audio Core ML package does not provide the audio_512 function";
    return false;
  }
  MLComputePlan *the_plan = plan;
  std::map<std::string, std::pair<std::size_t, double>> devices;
  std::size_t total_ops = 0;
  std::function<void(MLModelStructureProgramBlock *)> walk = [&](MLModelStructureProgramBlock *block) {
    for (MLModelStructureProgramOperation *operation in block.operations) {
      MLComputePlanDeviceUsage *usage = [the_plan computeDeviceUsageForMLProgramOperation:operation];
      MLComputePlanCost *cost = [the_plan estimatedCostOfMLProgramOperation:operation];
      const std::string name = usage == nil ? "unassigned" : device_name(usage.preferredComputeDevice);
      auto &entry = devices[name];
      ++entry.first;
      entry.second += cost == nil ? 0.0 : cost.weight;
      ++total_ops;
      for (MLModelStructureProgramBlock *nested in operation.blocks) walk(nested);
    }
  };
  walk(function.block);
  info->compute_plan_ops = total_ops;
  const auto neural = devices.find("neural_engine");
  info->compute_plan_neural_engine_ops = neural == devices.end() ? 0 : neural->second.first;
  info->compute_plan_neural_engine_weight = neural == devices.end() ? 0.0 : neural->second.second;
  const auto unassigned = devices.find("unassigned");
  info->compute_plan_unassigned_ops = unassigned == devices.end() ? 0 : unassigned->second.first;
  info->compute_plan_unassigned_weight = unassigned == devices.end() ? 0.0 : unassigned->second.second;
  std::string summary = "compute plan: function=audio_512 ops=" + std::to_string(total_ops);
  for (const auto &entry : devices) {
    char buffer[96];
    std::snprintf(buffer, sizeof(buffer), " ops=%zu weight=%.6f", entry.second.first, entry.second.second);
    summary += "; " + entry.first + buffer;
  }
  info->compute_plan_summary = std::move(summary);
  return true;
}

// T39a/T39b: Apple CoreML can transiently fail MLComputePlan construction with
// an internal failure under host contention (documented in T39a evidence).
// Retry only that explicit transient diagnostic a bounded number of times so
// an on-demand media reload does not turn a transient plan failure into a
// request error; persistent failures still report the real diagnostic.
bool inspect_compute_plan_with_retry(NSURL *compiled_url, MLModelConfiguration *configuration, GemmaAudioInfo *info,
                                     std::string *error) {
  for (int attempt = 1; attempt <= 3; ++attempt) {
    std::string attempt_error;
    if (inspect_compute_plan(compiled_url, configuration, info, &attempt_error)) return true;
    const bool transient =
        attempt_error.find("Failed to construct compute plan, internal failure") != std::string::npos;
    std::fprintf(stderr,
                 "%s: gemma audio tower compute plan inspection failed: attempt=%d/3 transient=%s error=%s\n",
                 "ghost-ane-embed", attempt, transient ? "yes" : "no", attempt_error.c_str());
    if (!transient || attempt == 3) {
      if (error) *error = attempt_error;
      return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
  }
  return false;
}

}  // namespace

bool resolve_gemma_audio_resources(const GemmaAudioOptions &options, GemmaAudioResources *out, std::string *error) {
  if (out == nullptr) {
    if (error) *error = "audio resources output is null";
    return false;
  }
  *out = GemmaAudioResources{};
  out->source = "unavailable";
  std::error_code ec;
  const fs::path model_dir(options.model_dir);
  // T54c1: GGUF text packs are regular files; companion audio packages are
  // auto-discovered in the containing directory. Directory sources unchanged.
  const fs::path search_dir = fs::is_regular_file(model_dir, ec) ? model_dir.parent_path() : model_dir;
  const fs::path auto_package = search_dir / kAudioPackageName;
  fs::path explicit_package;
  if (!options.mmproj.empty()) {
    const fs::path input(options.mmproj);
    if (fs::is_directory(input, ec)) {
      if (fs::is_directory(input / kAudioPackageName, ec)) explicit_package = input / kAudioPackageName;
      else if (input.filename() == kAudioPackageName) explicit_package = input;
    }
  }
  if (!explicit_package.empty()) {
    std::string reason;
    if (!validate_package(explicit_package, &reason)) {
      if (error) *error = "--mmproj audio package is invalid: " + reason;
      return false;
    }
    out->available = true;
    out->package_path = explicit_package.string();
    out->source = "explicit";
    out->detail = "explicit --mmproj audio package";
    return true;
  }
  if (fs::exists(auto_package, ec)) {
    std::string reason;
    if (validate_package(auto_package, &reason)) {
      out->available = true;
      out->package_path = auto_package.string();
      out->source = "auto";
      out->detail = "auto-discovered in model directory";
      return true;
    }
    if (options.mlx_source) {
      if (error) *error = "incomplete companion audio package in MLX source directory: " + reason;
      return false;
    }
    out->detail = "incomplete audio package: " + reason;
  }
  if (options.mlx_source) {
    GemmaMlxMediaInspection inspection;
    std::string inspection_error;
    if (!inspect_gemma_mlx_media(options.model_dir, &inspection, &inspection_error)) {
      if (error) *error = "MLX audio source inspection failed: " + inspection_error;
      return false;
    }
    if (inspection.audio.present) {
      if (!inspection.audio.valid) {
        if (error) *error = "MLX audio tower is invalid: " + inspection.audio.first_problem;
        return false;
      }
      out->available = true;
      out->needs_conversion = true;
      out->source = "mlx-native";
      out->detail = inspection.audio.detail;
      out->source_dtype = inspection.audio.source_dtype;
      out->quantized_modules = inspection.audio.quantized_modules;
      out->high_precision_modules = inspection.audio.high_precision_modules;
      return true;
    }
    out->available = false;
    out->source = "unavailable";
    out->detail = "MLX source contains no audio_tower/embed_audio weights and no companion " +
                  std::string(kAudioPackageName);
    return true;
  }
  if (options.raw_safetensors) {
    GemmaAudioWeightReport inspection;
    std::string inspection_error;
    const GemmaAudioWeightInspection state =
        inspect_gemma_audio_safetensors_weights(options.model_dir, &inspection, &inspection_error);
    if (state == GemmaAudioWeightInspection::kPresent) {
      out->available = true;
      out->needs_conversion = true;
      out->source = "raw-safetensors";
      out->detail = "native conversion from read-only official model.safetensors on first audio request";
      return true;
    }
    if (state == GemmaAudioWeightInspection::kAbsent) {
      out->available = false;
      out->source = "unavailable";
      out->detail = "raw safetensors directory has no audio weights: " +
                     (inspection.first_problem.empty() ? std::string("text-only source") : inspection.first_problem);
      return true;
    }
    out->available = false;
    out->source = "unavailable";
    out->detail = "incomplete audio resources: " +
                   (inspection.first_problem.empty() ?
                        (inspection_error.empty() ? std::string("audio weight validation failed") : inspection_error)
                        : inspection.first_problem);
    return true;
  }
  if (out->detail.empty()) {
    out->detail = "no " + std::string(kAudioPackageName) + " in model directory and no convertible audio_tower/embed_audio weights";
  }
  return true;
}

struct GemmaAudioTower::Impl {
  GemmaAudioOptions options;
  GemmaAudioResources resources;
  mutable std::mutex mutex;
  bool loaded = false;
  std::string load_error;
  void *model_handle = nullptr;
  GemmaAudioInfo info;

  // Requires mutex held by caller. Prepares/loads the Core ML audio tower on first call.
  bool ensure_loaded_locked(bool preload, std::string *error);

  ~Impl() {
    if (model_handle != nullptr) {
      GAEGemmaAudioCoreMlHolder *holder = (__bridge_transfer GAEGemmaAudioCoreMlHolder *)model_handle;
      (void)holder;
      model_handle = nullptr;
    }
  }
};

GemmaAudioTower::GemmaAudioTower() : impl_(std::make_unique<Impl>()) {}
GemmaAudioTower::~GemmaAudioTower() = default;

bool GemmaAudioTower::Impl::ensure_loaded_locked(bool preload, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    load_error = message;
    if (options.metrics != nullptr) options.metrics->set_modality_tower("audio", "unloaded", true);
    return false;
  };
  if (loaded) return true;
  using Clock = std::chrono::steady_clock;
  auto elapsed_ms = [](Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  };
    const auto total_start = Clock::now();
    constexpr const char *kLog = "ghost-ane-embed";
    std::fprintf(stderr, "%s: gemma audio tower %s: state=unloaded -> loading function=%s source=%s\n",
                 kLog, preload ? "preload requested" : "lazy load requested", kAudioBucketFunction,
                 resources.source.c_str());
    if (options.metrics != nullptr) options.metrics->set_modality_tower("audio", "loading", true);
    std::string package_path = resources.package_path;
    CoreMlSourceFingerprint raw_source;
    bool has_raw_source = false;
    if (resources.needs_conversion) {
      std::string fingerprint_error;
      const bool fingerprinted =
          options.mlx_source ? compute_gemma_mlx_source_fingerprint(options.model_dir, &raw_source, &fingerprint_error)
                             : compute_gemma_audio_source_fingerprint(options.model_dir, &raw_source,
                                                                      &fingerprint_error);
      if (!fingerprinted) {
        load_error = std::string("cannot fingerprint read-only ") +
                     (options.mlx_source ? "MLX multi-tower" : "audio") + " source: " + fingerprint_error;
        return fail(load_error);
      }
      has_raw_source = true;
      CoreMlCacheConfig generation_config = gemma_audio_cache_config("");
      if (options.mlx_source) generation_config.converter_version = "native-audio-mlprogram-fp16-v1-mlx-multitower";
      const std::string generation_key = gemma_audio_generated_cache_key(raw_source, generation_config);
      const CoreMlCachePaths generation_paths =
          gemma_audio_generated_cache_paths(options.cache_dir, generation_key);
      info.conversion_key = generation_key;
      const auto validate_start = Clock::now();
      std::string generation_reason;
      const CoreMlCacheValidation generation_validation =
          validate_coreml_cache_entry(generation_paths, raw_source, generation_config, &generation_reason);
      info.conversion_validate_ms = elapsed_ms(validate_start);
      package_path = generation_paths.artifact_dir;
      if (generation_validation == CoreMlCacheValidation::kInvalid) {
        std::fprintf(stderr,
                     "%s: gemma audio generated cache invalid: key=%s manifest=%s reason=\"%s\" -> rebuilding\n",
                     kLog, generation_key.c_str(), generation_paths.manifest_path.c_str(), generation_reason.c_str());
        std::string invalidate_error;
        if (!invalidate_gemma_audio_generated_entry(generation_paths, &invalidate_error)) {
          load_error = "cannot invalidate invalid generated audio cache entry: " + invalidate_error;
          return fail(load_error);
        }
      }
      if (generation_validation == CoreMlCacheValidation::kHit) {
        info.conversion_decision = "cache-hit";
        info.conversion_report_path =
            (fs::path(generation_paths.entry_dir) / kGemmaAudioReportName).string();
        info.conversion_ms = 0.0;
        std::fprintf(stderr,
                     "%s: gemma audio native conversion ready: decision=cache-hit bucket_tokens=%d key=%s "
                     "package=%s manifest=%s validate_ms=%.3f conversion_ms=0.000 reason=\"%s\"\n",
                     kLog, kBucketTokens, generation_key.c_str(), generation_paths.artifact_dir.c_str(),
                     generation_paths.manifest_path.c_str(), info.conversion_validate_ms,
                     generation_reason.c_str());
      } else {
        std::string staging_dir;
        std::string staging_error;
        if (!prepare_gemma_audio_generation_staging(generation_paths, &staging_dir, &staging_error)) {
          load_error = staging_error;
          return fail(load_error);
        }
        const auto convert_start = Clock::now();
        GemmaAudioConversionReport report;
        std::string convert_error;
        std::fprintf(stderr, "%s: gemma audio native conversion requested: source=%s bucket_tokens=%d key=%s\n",
                     kLog, options.model_dir.c_str(), kBucketTokens, generation_key.c_str());
        const bool converted =
            options.mlx_source ? generate_gemma_mlx_audio_package(options.model_dir, staging_dir, kBucketTokens,
                                                                   &report, &convert_error)
                               : generate_gemma_audio_coreml_package(options.model_dir, staging_dir, kBucketTokens,
                                                                     &report, &convert_error);
        if (!converted) {
          discard_gemma_audio_generation_staging(staging_dir);
          load_error = convert_error;
          return fail(convert_error);
        }
        CoreMlCacheManifest manifest;
        std::string publish_error;
        if (!publish_gemma_audio_generated_entry(generation_paths, staging_dir, raw_source, generation_config,
                                                 &manifest, &publish_error)) {
          discard_gemma_audio_generation_staging(staging_dir);
          load_error = publish_error;
          return fail(publish_error);
        }
        discard_gemma_audio_generation_staging(staging_dir);
        info.conversion_decision = "generated";
        info.conversion_report_path =
            (fs::path(generation_paths.entry_dir) / kGemmaAudioReportName).string();
        info.conversion_ms = elapsed_ms(convert_start);
        std::fprintf(stderr,
                     "%s: gemma audio native conversion ready: decision=generated bucket_tokens=%d layers=%d "
                     "ops=%zu blobs=%zu model_bytes=%llu weight_bytes=%llu conversion_ms=%.3f key=%s package=%s "
                     "manifest=%s report=%s%s\n",
                     kLog, kBucketTokens, report.layers, report.operation_count, report.weight_blob_count,
                     static_cast<unsigned long long>(report.model_bytes),
                     static_cast<unsigned long long>(report.weight_bytes), info.conversion_ms,
                     generation_key.c_str(), generation_paths.artifact_dir.c_str(),
                     generation_paths.manifest_path.c_str(), info.conversion_report_path.c_str(),
                     options.mlx_source
                         ? (" source_mode=" + report.source_mode + " source_dtype=" + report.source_dtype +
                            " quantized_modules=" + std::to_string(report.quantized_modules) +
                            " high_precision_modules=" + std::to_string(report.high_precision_modules)).c_str()
                         : "");
      }
    } else {
      info.conversion_decision = "not-applicable";
    }
    info.package_path = package_path;

    CoreMlSourceFingerprint compile_source;
    std::string fingerprint_error;
    if (!fingerprint_gemma_audio_compiled_source(package_path, has_raw_source ? &raw_source : nullptr, &compile_source,
                                                 &fingerprint_error)) {
      load_error = fingerprint_error;
      return fail(fingerprint_error);
    }
    NSString *os_version = [[NSProcessInfo processInfo] operatingSystemVersionString];
    const CoreMlCacheConfig compile_config =
        gemma_audio_cache_config(os_version != nil ? std::string(os_version.UTF8String) : "");
    const std::string cache_key = compute_coreml_cache_key(compile_source, compile_config);
    const CoreMlCachePaths compile_paths = gemma_audio_compiled_cache_paths(options.cache_dir, cache_key);
    const fs::path artifact_dir(compile_paths.artifact_dir);
    info.cache_key = cache_key;
    info.cache_artifact_path = artifact_dir.string();
    info.cache_manifest_path = compile_paths.manifest_path;
    MLModelConfiguration *configuration = [[MLModelConfiguration alloc] init];
    configuration.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    configuration.functionName = @"audio_512";
    configuration.modelDisplayName = @"GhostAneEmbed Gemma audio_512";
    NSString *compiled_ns = [NSString stringWithUTF8String:artifact_dir.string().c_str()];
    const auto validate_start = Clock::now();
    std::string validation_reason;
    CoreMlCacheValidation validation =
        validate_coreml_cache_entry(compile_paths, compile_source, compile_config, &validation_reason);
    info.cache_validate_ms = elapsed_ms(validate_start);
    std::string decision = validation == CoreMlCacheValidation::kHit
                               ? "hit"
                               : (validation == CoreMlCacheValidation::kMiss ? "miss" : "invalid");
    std::string action = validation == CoreMlCacheValidation::kHit ? "load" : "compile";
    std::string reason = validation_reason;
    std::error_code ec;
    if (validation == CoreMlCacheValidation::kInvalid) {
      std::string invalidate_error;
      if (!invalidate_coreml_cache_entry(compile_paths, &invalidate_error)) {
        std::fprintf(stderr, "%s: warning: cannot invalidate invalid compiled audio cache entry '%s': %s\n", kLog,
                     compile_paths.entry_dir.c_str(), invalidate_error.c_str());
      }
    }
    double compile_ms = 0.0;
    double load_ms = 0.0;
    int compile_calls = 0;
    MLModel *model = nil;
    std::string cached_error;
    if (validation == CoreMlCacheValidation::kHit) {
      const auto load_start = Clock::now();
      model = load_model_from_compiled(compiled_ns, configuration, &cached_error);
      load_ms = elapsed_ms(load_start);
      if (model == nil) {
        decision = "invalid";
        action = "compile";
        reason = "cached compiled audio artifact failed to load: " + cached_error;
        std::string invalidate_error;
        invalidate_coreml_cache_entry(compile_paths, &invalidate_error);
      }
    }
    if (model == nil) {
      std::string staging;
      if (!prepare_coreml_staging_path(compile_paths, &staging, &fingerprint_error)) {
        load_error = fingerprint_error;
        return fail(fingerprint_error);
      }
      const auto compile_start = Clock::now();
      ++compile_calls;
      std::string compile_error;
      if (!compile_package_into([NSString stringWithUTF8String:package_path.c_str()], staging, &compile_error)) {
        discard_coreml_staging(staging);
        load_error = compile_error;
        return fail(compile_error);
      }
      compile_ms = elapsed_ms(compile_start);
      CoreMlCacheManifest manifest;
      std::string manifest_error;
      if (!build_coreml_cache_manifest(compile_source, compile_config, staging, kGemmaAudioArtifactDirName, &manifest,
                                       &manifest_error)) {
        discard_coreml_staging(staging);
        load_error = "cannot record compiled audio cache manifest: " + manifest_error;
        return fail(load_error);
      }
      if (!publish_coreml_cache_entry(compile_paths, staging, manifest, &manifest_error)) {
        discard_coreml_staging(staging);
        load_error = manifest_error;
        return fail(load_error);
      }
      const auto load_start = Clock::now();
      model = load_model_from_compiled(compiled_ns, configuration, &cached_error);
      load_ms = elapsed_ms(load_start);
      if (model == nil) {
        std::string invalidate_error;
        invalidate_coreml_cache_entry(compile_paths, &invalidate_error);
        load_error = "failed to load audio_512 after compiling: " + cached_error;
        return fail(load_error);
      }
    }
    GAEGemmaAudioCoreMlHolder *holder = [[GAEGemmaAudioCoreMlHolder alloc] init];
    holder.model = model;
    model_handle = (__bridge_retained void *)holder;
    auto discard_loaded_model = [this]() {
      if (model_handle == nullptr) return;
      @autoreleasepool {
        GAEGemmaAudioCoreMlHolder *loaded_holder =
            (__bridge_transfer GAEGemmaAudioCoreMlHolder *)model_handle;
        model_handle = nullptr;
        loaded_holder.model = nil;
      }
    };
    MLModelDescription *description = model.modelDescription;
    std::string description_error;
    if (!check_feature(description.inputDescriptionsByName[@"input_features"], "input_features",
                       {1, 1, kBucketFrames, 128}, MLMultiArrayDataTypeFloat16, &description_error) ||
        !check_feature(description.inputDescriptionsByName[@"conv_mask0"], "conv_mask0",
                       {1, kBucketFrames / 2, 1, 1}, MLMultiArrayDataTypeFloat16, &description_error) ||
        !check_feature(description.inputDescriptionsByName[@"attention_bias"], "attention_bias",
                       {1, 1, kBlocks, kChunk, kContext}, MLMultiArrayDataTypeFloat16, &description_error) ||
        !check_feature(description.outputDescriptionsByName[@"audio_tokens"], "audio_tokens",
                       {1, kBucketTokens, kSoftDim}, MLMultiArrayDataTypeFloat32, &description_error)) {
      load_error = description_error;
      discard_loaded_model();
      return fail(description_error);
    }
    std::string plan_error;
    if (!inspect_compute_plan_with_retry([NSURL fileURLWithPath:compiled_ns], configuration, &info, &plan_error)) {
      load_error = plan_error;
      discard_loaded_model();
      return fail(plan_error);
    }
    info.cache_decision = decision;
    info.cache_action = action;
    info.cache_reason = reason;
    info.cache_compile_ms = compile_ms;
    info.cache_load_ms = load_ms;
    info.cache_total_ms = elapsed_ms(total_start);
    info.cache_compile_calls = compile_calls;
    info.loaded = true;
    loaded = true;
    if (options.metrics != nullptr) options.metrics->set_modality_tower("audio", "loaded", true);
    std::fprintf(stderr,
                 "%s: gemma audio tower ready: state=%s function=audio_512 profile=fp16 "
                 "compute_units=cpuAndNeuralEngine bucket_tokens=512 cache_decision=%s cache_action=%s key=%s "
                 "manifest=%s artifact=%s validate_ms=%.3f compile_ms=%.3f load_ms=%.3f total_ms=%.3f "
                 "compile_calls=%d reason=\"%s\"\n",
                 kLog, preload ? "preloaded" : "lazy-loaded", decision.c_str(), action.c_str(), cache_key.c_str(),
                 compile_paths.manifest_path.c_str(), artifact_dir.string().c_str(), info.cache_validate_ms,
                 compile_ms, load_ms, info.cache_total_ms, compile_calls, reason.c_str());
    std::fprintf(stderr, "%s: %s\n", kLog, info.compute_plan_summary.c_str());
  return true;
}

std::unique_ptr<GemmaAudioTower> GemmaAudioTower::create(const GemmaAudioOptions &options,
                                                        const GemmaAudioResources &resources, std::string *error) {
  if (!resources.available) {
    if (error) *error = "audio resources are not available";
    return nullptr;
  }
  if (options.cache_dir.empty()) {
    if (error) *error = "audio tower requires a cache directory";
    return nullptr;
  }
  auto tower = std::unique_ptr<GemmaAudioTower>(new GemmaAudioTower());
  tower->impl_->options = options;
  tower->impl_->resources = resources;
  tower->impl_->info.package_path = resources.package_path;
  return tower;
}

bool GemmaAudioTower::loaded() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->loaded;
}

bool GemmaAudioTower::preload(std::string *error) {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->ensure_loaded_locked(true, error);
}

bool GemmaAudioTower::unload(std::string *error) {
  (void)error;
  std::lock_guard<std::mutex> lock(impl_->mutex);
  @autoreleasepool {
    if (impl_->model_handle != nullptr) {
      GAEGemmaAudioCoreMlHolder *holder =
          (__bridge_transfer GAEGemmaAudioCoreMlHolder *)impl_->model_handle;
      impl_->model_handle = nullptr;
      holder.model = nil;
      impl_->loaded = false;
      impl_->info.loaded = false;
    }
  }
  return true;
}

const GemmaAudioInfo &GemmaAudioTower::info() const { return impl_->info; }

bool GemmaAudioTower::encode_audio(const GemmaAudioFeatures &features, std::vector<float> *out_tokens,
                                   int *out_soft_tokens, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  if (features.bucket_tokens != kBucketTokens) {
    return fail("audio features were prepared for a different bucket than the loaded audio_512 package");
  }
  std::lock_guard<std::mutex> lock(impl_->mutex);
  using Clock = std::chrono::steady_clock;
  auto elapsed_ms = [](Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  };
  if (!impl_->ensure_loaded_locked(false, error)) return false;
  const auto encode_start = Clock::now();
  @autoreleasepool {
    GAEGemmaAudioCoreMlHolder *holder = (__bridge GAEGemmaAudioCoreMlHolder *)impl_->model_handle;
    MLModel *model = holder != nil ? holder.model : nil;
    if (model == nil) return fail("audio Core ML model is no longer available");
    NSError *alloc_error = nil;
    MLMultiArray *input = [[MLMultiArray alloc] initWithShape:@[@1, @1, @(kBucketFrames), @128]
                                                     dataType:MLMultiArrayDataTypeFloat16 error:&alloc_error];
    MLMultiArray *mask = [[MLMultiArray alloc] initWithShape:@[@1, @(kBucketFrames / 2), @1, @1]
                                                    dataType:MLMultiArrayDataTypeFloat16 error:&alloc_error];
    MLMultiArray *bias = [[MLMultiArray alloc] initWithShape:@[@1, @1, @(kBlocks), @(kChunk), @(kContext)]
                                                    dataType:MLMultiArrayDataTypeFloat16 error:&alloc_error];
    if (input == nil || mask == nil || bias == nil) {
      return fail("cannot allocate audio Core ML input arrays: " + ns_error(alloc_error));
    }
    auto fill = [](MLMultiArray *array, const std::vector<float> &source) {
      [array getMutableBytesWithHandler:^(void *mutableBytes, NSInteger size, NSArray<NSNumber *> *strides) {
        (void)size;
        __fp16 *base = static_cast<__fp16 *>(mutableBytes);
        const NSInteger rank = static_cast<NSInteger>(array.shape.count);
        const std::size_t total = source.size();
        // Core ML arrays are row-major contiguous for these freshly allocated
        // tensors; use explicit strides if a future OS returns non-contiguous.
        bool contiguous = true;
        NSInteger expected = 1;
        for (NSInteger d = rank - 1; d >= 0; --d) {
          if (strides[d].integerValue != expected) contiguous = false;
          expected *= array.shape[d].integerValue;
        }
        if (contiguous) {
          for (std::size_t i = 0; i < total; ++i) base[i] = static_cast<__fp16>(source[i]);
          return;
        }
        for (std::size_t i = 0; i < total; ++i) {
          std::size_t rem = i;
          NSInteger offset = 0;
          for (NSInteger d = rank - 1; d >= 0; --d) {
            const NSInteger dim = array.shape[d].integerValue;
            offset += static_cast<NSInteger>(rem % static_cast<std::size_t>(dim)) * strides[d].integerValue;
            rem /= static_cast<std::size_t>(dim);
          }
          base[offset] = static_cast<__fp16>(source[i]);
        }
      }];
    };
    fill(input, features.input_features);
    fill(mask, features.conv_mask0);
    fill(bias, features.attention_bias);
    MLDictionaryFeatureProvider *provider =
        [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"input_features" : input,
                                                                  @"conv_mask0" : mask,
                                                                  @"attention_bias" : bias}
                                                          error:&alloc_error];
    if (provider == nil) return fail("cannot build audio Core ML provider: " + ns_error(alloc_error));
    NSError *prediction_error = nil;
    id<MLFeatureProvider> output = [model predictionFromFeatures:provider error:&prediction_error];
    if (output == nil) return fail("Core ML audio_512 prediction failed: " + ns_error(prediction_error));
    MLMultiArray *tokens = [output featureValueForName:@"audio_tokens"].multiArrayValue;
    if (tokens == nil || tokens.dataType != MLMultiArrayDataTypeFloat32 || tokens.shape.count != 3 ||
        tokens.shape[0].integerValue != 1 || tokens.shape[1].integerValue != kBucketTokens ||
        tokens.shape[2].integerValue != kSoftDim) {
      return fail("Core ML audio_512 returned an unexpected audio_tokens feature");
    }
    const int valid = features.valid_tokens;
    if (valid <= 0 || valid > kBucketTokens) return fail("audio preprocessing produced an invalid valid-token count");
    std::vector<float> values(static_cast<std::size_t>(valid) * kSoftDim, 0.0f);
    float *sink = values.data();
    __block int invalid_values = 0;
    [tokens getBytesWithHandler:^(const void *bytes, NSInteger size) {
      (void)size;
      const float *base = static_cast<const float *>(bytes);
      const NSInteger d1 = tokens.strides[1].integerValue;
      const NSInteger d2 = tokens.strides[2].integerValue;
      for (int r = 0; r < valid; ++r) {
        for (int c = 0; c < kSoftDim; ++c) {
          const float v = base[static_cast<NSInteger>(r) * d1 + static_cast<NSInteger>(c) * d2];
          if (!std::isfinite(v)) ++invalid_values;
          sink[static_cast<std::size_t>(r) * kSoftDim + c] = v;
        }
      }
    }];
    if (invalid_values != 0) return fail("Core ML audio_512 returned non-finite audio soft tokens");
    *out_tokens = std::move(values);
    *out_soft_tokens = valid;
    impl_->info.last_valid_tokens = valid;
    impl_->info.last_encode_ms = elapsed_ms(encode_start);
    return true;
  }
}

}  // namespace ghostane
