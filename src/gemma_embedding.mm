#include "gemma_embedding.h"

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "tokenizer.h"
#include "ane_quant.h"
#include "quant_selection.h"
#include "coreai_bridge.h"
#include "coreai_cache.h"
#include "coreml_cache.h"
#include "metrics.h"
#include "gemma_safetensors_converter.h"
#include "gemma_task_prompt.h"
#include "gemma_gguf_converter.h"
#include "gemma_gguf_media.h"
#include "gemma_mlx_converter.h"
#include "gemma_mlx_media.h"
#include "gemma_media_context.h"
#include "gemma_vision.h"
#include "gemma_audio.h"
#include "gemma_audio_converter.h"
#include "json_dom.h"
#include "modality_idle.h"
#include "signals.h"
#include "video_decode.h"
#include "wemm_weights.h"

// Small ARC holder keeps the Objective-C model reference out of the C++ header.
@interface GAEGemmaCoreMlHolder : NSObject
@property(nonatomic, strong) MLModel *model;
@property(nonatomic, assign) void *coreaiHandle;
@end
@implementation GAEGemmaCoreMlHolder
- (void)dealloc {
  if (_coreaiHandle != nullptr) {
    ghostane_coreai_release(_coreaiHandle);
    _coreaiHandle = nullptr;
  }
}
@end

namespace ghostane {
namespace {

constexpr std::size_t kBucketTokens = 64;
constexpr std::size_t kHiddenSize = 512;
constexpr std::size_t kImageBucketTokens = 512;
constexpr std::size_t kImageBucketSlots = 16;
constexpr std::size_t kEmbeddingDim = 768;
constexpr std::size_t kSlots = 8;
constexpr std::size_t kVocabularySize = 262144;
constexpr std::uint64_t kEmbeddingTableBytes = kVocabularySize * kHiddenSize * 2;
constexpr const char *kPackageDirName = "EmbeddingGemma2Text.mlpackage";
constexpr const char *kFunctionName = "embed_64";
constexpr const char *kModelName = "embeddinggemma-2";

std::string ns_error(NSError *error) {
  if (error == nil) return "unknown Core ML error";
  const char *description = error.localizedDescription.UTF8String;
  const char *domain = error.domain.UTF8String;
  char suffix[96];
  std::snprintf(suffix, sizeof(suffix), " (%s code %ld)", domain ? domain : "?", static_cast<long>(error.code));
  return std::string(description ? description : "Core ML error") + suffix;
}

// T53c: current execution chip identity used to match replayable quant records.
// A record measured on another device must not qualify this host's auto
// selection. Falls back to the hardware model identifier when no brand string
// is available; an empty value keeps selection unfiltered.
std::string current_execution_device() {
  char buffer[256] = {0};
  std::size_t size = sizeof(buffer);
  if (sysctlbyname("machdep.cpu.brand_string", buffer, &size, nullptr, 0) == 0 && size > 0 &&
      buffer[0] != '\0') {
    return std::string(buffer);
  }
  size = sizeof(buffer);
  std::memset(buffer, 0, sizeof(buffer));
  if (sysctlbyname("hw.model", buffer, &size, nullptr, 0) == 0 && size > 0 && buffer[0] != '\0') {
    return std::string(buffer);
  }
  return "";
}

std::string device_name(id<MLComputeDeviceProtocol> device) {
  if (device == nil) return "unassigned";
  if ([device isKindOfClass:[MLNeuralEngineComputeDevice class]]) return "neural_engine";
  if ([device isKindOfClass:[MLCPUComputeDevice class]]) return "cpu";
  if ([device isKindOfClass:[MLGPUComputeDevice class]]) return "gpu";
  return std::string(NSStringFromClass([device class]).UTF8String);
}

MLModel *load_model_from_compiled(NSString *compiled_path, MLModelConfiguration *configuration,
                                  std::string *error) {
  try {
    __block MLModel *model = nil;
    __block NSError *load_error = nil;
    dispatch_semaphore_t semaphore = dispatch_semaphore_create(0);
    [MLModel loadContentsOfURL:[NSURL fileURLWithPath:compiled_path]
                  configuration:configuration
             completionHandler:^(MLModel *loaded, NSError *failure) {
               model = loaded;
               load_error = failure;
               dispatch_semaphore_signal(semaphore);
             }];
    dispatch_semaphore_wait(semaphore, DISPATCH_TIME_FOREVER);
    if (model == nil && error != nullptr) *error = ns_error(load_error);
    return model;
  } catch (const std::exception &exception) {
    if (error != nullptr) *error = std::string("Core ML model load threw an exception: ") + exception.what();
    return nil;
  } catch (...) {
    if (error != nullptr) *error = "Core ML model load threw an unknown exception";
    return nil;
  }
}

// Core ML's compiler can terminate the process with an uncaught internal
// nlohmann::json exception when Manifest.json is syntactically invalid or
// lacks required package fields. Validate that small JSON structure in-process
// first so malformed/incomplete packages fail with an explicit diagnostic
// (and no valid cache manifest) instead of aborting the pack-only process.
bool validate_package_manifest_structure(NSString *package_path, std::string *error) {
  const std::string manifest_path = std::string(package_path.UTF8String) + "/Manifest.json";
  std::ifstream in(manifest_path, std::ios::binary);
  if (!in) {
    if (error) *error = "Core ML package compilation failed: cannot read package manifest '" + manifest_path + "'";
    return false;
  }
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  try {
    const Json document = Json::parse(text);
    if (!document.is_object()) {
      if (error) *error = "Core ML package compilation failed: package manifest '" + manifest_path + "' is not a JSON object";
      return false;
    }
    for (const char *key : {"fileFormatVersion", "rootModelIdentifier"}) {
      const Json *value = document.find(key);
      if (value == nullptr || !value->is_string() || value->as_string().empty()) {
        if (error) *error = "Core ML package compilation failed: package manifest is missing string field '" + std::string(key) + "'";
        return false;
      }
    }
    const Json *entries = document.find("itemInfoEntries");
    if (entries == nullptr || !entries->is_object()) {
      if (error) *error = "Core ML package compilation failed: package manifest is missing object field 'itemInfoEntries'";
      return false;
    }
  } catch (const JsonError &exception) {
    if (error) *error = std::string("Core ML package compilation failed: package manifest is not valid JSON: ") + exception.what();
    return false;
  }
  return true;
}

bool compile_package_into(NSString *package_path, const std::string &staging_destination, std::string *error) {
  try {
    std::string manifest_error;
    if (!validate_package_manifest_structure(package_path, &manifest_error)) {
      if (error) *error = manifest_error;
      return false;
    }
    __block NSURL *compiled_url = nil;
    __block NSError *compile_error = nil;
    dispatch_semaphore_t semaphore = dispatch_semaphore_create(0);
    [MLModel compileModelAtURL:[NSURL fileURLWithPath:package_path]
             completionHandler:^(NSURL *url, NSError *failure) {
               compiled_url = url;
               compile_error = failure;
               dispatch_semaphore_signal(semaphore);
             }];
    dispatch_semaphore_wait(semaphore, DISPATCH_TIME_FOREVER);
    if (compiled_url == nil) {
      if (error) *error = "Core ML package compilation failed: " + ns_error(compile_error);
      return false;
    }
    std::error_code ec;
    std::filesystem::remove_all(staging_destination, ec);
    NSFileManager *manager = [NSFileManager defaultManager];
    NSError *copy_error = nil;
    if (![manager copyItemAtURL:compiled_url
                             toURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:staging_destination.c_str()]]
                            error:&copy_error]) {
      if (error) *error = "cannot stage compiled Core ML model at '" + staging_destination + "': " + ns_error(copy_error);
      std::filesystem::remove_all(staging_destination, ec);
      return false;
    }
    return true;
  } catch (const std::exception &exception) {
    if (error) *error = std::string("Core ML package compilation failed: ") + exception.what();
    std::error_code ec;
    std::filesystem::remove_all(staging_destination, ec);
    return false;
  } catch (...) {
    if (error) *error = "Core ML package compilation failed: unknown exception";
    std::error_code ec;
    std::filesystem::remove_all(staging_destination, ec);
    return false;
  }
}

bool check_multi_array_feature(MLFeatureDescription *feature, const char *name, const std::vector<NSInteger> &shape,
                               MLMultiArrayDataType dtype, std::string *error) {
  if (feature == nil || feature.type != MLFeatureTypeMultiArray || feature.multiArrayConstraint == nil) {
    if (error) *error = std::string("incompatible Core ML package: missing multi-array feature '") + name + "'";
    return false;
  }
  MLMultiArrayConstraint *constraint = feature.multiArrayConstraint;
  if (constraint.dataType != dtype || constraint.shape.count != shape.size()) {
    if (error) {
      *error = std::string("incompatible Core ML package: feature '") + name + "' has an unexpected data type or rank";
    }
    return false;
  }
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (constraint.shape[i].integerValue != shape[i]) {
      if (error) *error = std::string("incompatible Core ML package: feature '") + name + "' has an unexpected shape";
      return false;
    }
  }
  return true;
}

struct ComputePlanInfo {
  std::size_t ops = 0;
  std::size_t neural_engine_ops = 0;
  double neural_engine_weight = 0.0;
  std::size_t unassigned_ops = 0;
  double unassigned_weight = 0.0;
  std::string summary;
  std::vector<std::string> program_functions;  // every ML Program function in the package
};

bool inspect_compute_plan(NSURL *compiled_url, MLModelConfiguration *configuration,
                          const std::string &function_name, ComputePlanInfo *info, std::string *error) {
  if (info == nullptr) {
    if (error) *error = "compute plan destination is null";
    return false;
  }
  try {
  __block MLComputePlan *plan = nil;
  __block NSError *plan_error = nil;
  dispatch_semaphore_t semaphore = dispatch_semaphore_create(0);
  [MLComputePlan loadContentsOfURL:compiled_url
                     configuration:configuration
                 completionHandler:^(MLComputePlan *loaded, NSError *failure) {
                   plan = loaded;
                   plan_error = failure;
                   dispatch_semaphore_signal(semaphore);
                 }];
  dispatch_semaphore_wait(semaphore, DISPATCH_TIME_FOREVER);
  if (plan == nil) {
    if (error) *error = "cannot inspect Core ML compute plan: " + ns_error(plan_error);
    return false;
  }
  MLModelStructure *structure = plan.modelStructure;
  MLModelStructureProgram *program = structure.program;
  if (program == nil) {
    if (error) *error = "Core ML package is not an ML Program; cannot inspect compute plan";
    return false;
  }
  info->program_functions.clear();
  for (NSString *key in program.functions.allKeys) {
    const char *name = key.UTF8String;
    if (name != nullptr) info->program_functions.emplace_back(name);
  }
  std::sort(info->program_functions.begin(), info->program_functions.end());
  NSString *wanted = [NSString stringWithUTF8String:function_name.c_str()];
  MLModelStructureProgramFunction *function = program.functions[wanted];
  if (function == nil && program.functions.count == 1) {
    // Classic single-function ML Program: the sole program entry is main.
    function = program.functions.allValues.firstObject;
  }
  if (function == nil) {
    if (error) *error = "Core ML package does not provide the " + function_name + " function";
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
  info->ops = total_ops;
  const auto neural = devices.find("neural_engine");
  info->neural_engine_ops = neural == devices.end() ? 0 : neural->second.first;
  info->neural_engine_weight = neural == devices.end() ? 0.0 : neural->second.second;
  const auto unassigned = devices.find("unassigned");
  info->unassigned_ops = unassigned == devices.end() ? 0 : unassigned->second.first;
  info->unassigned_weight = unassigned == devices.end() ? 0.0 : unassigned->second.second;
  std::string summary = "compute plan: function=" + function_name + " ops=" + std::to_string(total_ops);
  for (const auto &entry : devices) {
    char buffer[96];
    std::snprintf(buffer, sizeof(buffer), " ops=%zu weight=%.6f", entry.second.first, entry.second.second);
    summary += "; " + entry.first + buffer;
  }
  info->summary = summary;
  return true;
  } catch (const std::exception &exception) {
    if (error != nullptr) *error = std::string("Core ML compute plan inspection threw an exception: ") + exception.what();
    return false;
  } catch (...) {
    if (error != nullptr) *error = "Core ML compute plan inspection threw an unknown exception";
    return false;
  }
}


bool allocate_generated_staging_dir(const CoreMlCachePaths &paths, std::string *out, std::string *error) {
  std::error_code ec;
  std::filesystem::create_directories(paths.entry_dir, ec);
  if (ec) {
    if (error != nullptr) {
      *error = "cannot create Core ML cache directory '" + paths.entry_dir + "' under cache root '" +
               paths.cache_dir + "': " + ec.message() +
               " (check --cache-dir / GHOST_ANE_EMBED_CACHE_DIR writability)";
    }
    return false;
  }
  static std::atomic<unsigned long long> sequence{0};
  for (int attempt = 0; attempt < 100; ++attempt) {
    const std::string candidate =
        paths.entry_dir + "/.staging-generated-" + std::to_string(static_cast<long long>(::getpid())) + "-" +
        std::to_string(++sequence);
    std::error_code exists_ec;
    if (!std::filesystem::exists(candidate, exists_ec)) {
      std::error_code mkdir_ec;
      std::filesystem::create_directory(candidate, mkdir_ec);
      if (mkdir_ec) {
        if (error != nullptr) *error = "cannot create conversion staging directory '" + candidate + "': " + mkdir_ec.message();
        return false;
      }
      if (out != nullptr) *out = candidate;
      return true;
    }
  }
  if (error != nullptr) *error = "cannot allocate a unique generated-asset staging directory below '" + paths.entry_dir + "'";
  return false;
}

bool publish_generated_assets(const CoreMlCachePaths &paths, const std::string &staging_dir,
                              const std::vector<std::string> &names, std::string *error) {
  for (const std::string &name : names) {
    const std::string staged = staging_dir + "/" + name;
    const std::string target = paths.entry_dir + "/" + name;
    std::error_code ec;
    if (!std::filesystem::exists(staged, ec)) {
      if (error != nullptr) *error = "generated asset '" + name + "' is missing from the staging directory";
      return false;
    }
    ec.clear();
    std::filesystem::remove_all(target, ec);
    if (ec) {
      if (error != nullptr) *error = "cannot replace cached generated asset '" + target + "': " + ec.message();
      return false;
    }
    ec.clear();
    std::filesystem::rename(staged, target, ec);
    if (ec) {
      if (error != nullptr) *error = "cannot publish generated asset '" + target + "': " + ec.message();
      return false;
    }
  }
  std::error_code cleanup_ec;
  std::filesystem::remove_all(staging_dir, cleanup_ec);
  return true;
}

bool read_conversion_report(const std::string &entry_dir, GemmaEmbeddingInfo *info, std::string *error) {
  const std::string path = entry_dir + "/conversion_report.json";
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    if (error != nullptr) *error = "cannot read conversion report '" + path + "'";
    return false;
  }
  std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  try {
    const Json document = Json::parse(text);
    const Json *weights = document.find("weights");
    const Json *package = document.find("package");
    if (weights == nullptr || !weights->is_object() || package == nullptr || !package->is_object()) {
      throw JsonError("missing weights/package section");
    }
    info->weight_tensors = static_cast<std::size_t>(weights->at("tensors").as_int64());
    info->weight_elements = static_cast<std::uint64_t>(weights->at("elements").as_int64());
    info->weight_overflow_count = static_cast<std::uint64_t>(weights->at("overflow_count").as_int64());
    info->weight_nonfinite_count = static_cast<std::uint64_t>(weights->at("nonfinite_count").as_int64());
    info->weight_max_abs = weights->at("max_abs").as_number();
    info->graph_operations = static_cast<std::size_t>(package->at("operations").as_int64());
    info->weight_blobs = static_cast<std::size_t>(package->at("weight_blobs").as_int64());
    info->model_bytes = static_cast<std::uint64_t>(package->at("model_mlmodel_bytes").as_int64());
    info->raw_weight_bytes = static_cast<std::uint64_t>(package->at("weight_bin_bytes").as_int64());
    auto optional_string = [&](const Json &object, const char *key, std::string *out) {
      if (const Json *field = object.find(key); field != nullptr && field->is_string()) *out = field->as_string();
    };
    optional_string(document, "weight_precision", &info->weight_precision);
    optional_string(document, "activation_precision", &info->activation_precision);
    optional_string(document, "weight_quantization", &info->weight_quantization);
    optional_string(document, "activation_quantization", &info->activation_quantization);
    if (const Json *quantization = document.find("quantization");
        quantization != nullptr && quantization->is_object()) {
      auto optional_u64 = [&](const char *key, std::uint64_t *out) {
        if (const Json *field = quantization->find(key); field != nullptr && field->is_number() &&
            field->as_int64() >= 0) {
          *out = static_cast<std::uint64_t>(field->as_int64());
        }
      };
      auto optional_number = [&](const char *key, double *out) {
        if (const Json *field = quantization->find(key); field != nullptr && field->is_number()) {
          *out = field->as_number();
        }
      };
      optional_u64("source_tensors", &info->quantized_source_tensors);
      optional_u64("source_elements", &info->quantized_source_elements);
      optional_u64("affine_dequantize_ops", &info->affine_dequantize_ops);
      optional_u64("int8_payload_bytes", &info->int8_weight_payload_bytes);
      optional_u64("blockwise_shift_scale_ops", &info->blockwise_shift_scale_ops);
      optional_u64("packed_int4_payload_bytes", &info->packed_int4_payload_bytes);
      optional_u64("blocks", &info->int4_blocks);
      optional_u64("zero_blocks", &info->zero_weight_blocks);
      optional_u64("scale_bytes", &info->scale_bytes);
      optional_u64("logical_zero_point_bytes", &info->logical_zero_point_bytes);
      optional_u64("zero_rows", &info->zero_weight_rows);
      optional_u64("clipped_values", &info->clipped_weight_values);
      optional_number("max_abs_dequantization_error", &info->max_abs_quantization_error);
      optional_number("rms_dequantization_error", &info->rms_quantization_error);
      optional_u64("activation_quantize_ops", &info->activation_quantize_ops);
      optional_u64("activation_dequantize_ops", &info->activation_dequantize_ops);
      optional_u64("activation_quantized_linear_ops", &info->activation_quantized_linear_ops);
      optional_u64("activation_total_weight_linear_ops", &info->activation_total_weight_linear_ops);
      optional_u64("activation_scale_channels", &info->activation_scale_channels);
      optional_u64("activation_scale_bytes", &info->activation_scale_bytes);
      optional_u64("activation_logical_zero_point_bytes", &info->activation_logical_zero_point_bytes);
      optional_string(*quantization, "activation_scope", &info->activation_scope);
      optional_string(*quantization, "activation_scale_decomposition", &info->activation_scale_decomposition);
      if (const Json *cal = quantization->find("activation_calibration"); cal != nullptr && cal->is_object()) {
        std::string summary;
        auto append_field = [&](const char *key, bool quoted) {
          const Json *field = cal->find(key);
          if (field == nullptr) return;
          if (!summary.empty()) summary += ";";
          summary += key;
          summary += "=";
          if (quoted && field->is_string()) summary += field->as_string();
          else if (field->is_number()) summary += field->dump();
        };
        append_field("id", true);
        append_field("source", true);
        append_field("corpus_sha256", true);
        append_field("samples", false);
        append_field("default_margin", false);
        append_field("pooled_margin", false);
        append_field("scale_bits_sha256", true);
        info->activation_calibration = summary;
      }
    }
    if (const Json *details = document.find("source_details"); details != nullptr && details->is_object()) {
      if (const Json *quantized = details->find("quantized_modules");
          quantized != nullptr && quantized->is_number() && quantized->as_int64() >= 0) {
        info->mlx_quantized_modules = static_cast<std::size_t>(quantized->as_int64());
      }
    }
    if (const Json *source = document.find("source"); source != nullptr && source->is_object()) {
      if (const Json *files = source->find("files"); files != nullptr && files->is_array()) {
        for (const Json &item : files->as_array()) {
          if (!item.is_object()) continue;
          const std::string name = item.at("path").as_string();
          const std::string digest = item.at("sha256").as_string();
          if (name == "model.safetensors") info->source_model_sha256 = digest;
          else if (name == "config.json") info->source_config_sha256 = digest;
          else if (name == "tokenizer.json") info->source_tokenizer_sha256 = digest;
          else if (name.size() >= 5 && name.compare(name.size() - 5, 5, ".gguf") == 0) {
            info->source_gguf_sha256 = digest;
          }
        }
      }
    }
    return true;
  } catch (const std::exception &exception) {
    if (error != nullptr) *error = "invalid conversion report '" + path + "': " + exception.what();
    return false;
  }
}

float bf16_to_float(std::uint16_t bits) {
  const std::uint32_t widened = static_cast<std::uint32_t>(bits) << 16;
  float value = 0.0f;
  std::memcpy(&value, &widened, sizeof(value));
  return value;
}

const char *gemma_schedule_name(GemmaBucketKind kind) {
  switch (kind) {
    case GemmaBucketKind::kPackedSquare: return "packed_square";
    case GemmaBucketKind::kPackedWindow: return "packed_window";
    case GemmaBucketKind::kLongWindow: return "long_window";
  }
  return "unknown";
}

// Validates a loaded function's Core ML input/output signature against the
// known multi-function package contract for its token bucket.
bool validate_gemma_bucket_description(MLModelDescription *description, const GemmaTextBucket &bucket,
                                      std::string *error) {
  if (description == nil) {
    if (error) *error = "Core ML function " + bucket.function + " has no model description";
    return false;
  }
  const NSInteger S = static_cast<NSInteger>(bucket.tokens);
  const NSInteger K = static_cast<NSInteger>(bucket.slots);
  if (!check_multi_array_feature(description.inputDescriptionsByName[@"inputs_embeds"], "inputs_embeds",
                                 {1, S, static_cast<NSInteger>(kHiddenSize)}, MLMultiArrayDataTypeFloat16, error)) {
    return false;
  }
  switch (bucket.kind) {
    case GemmaBucketKind::kPackedSquare:
      if (!check_multi_array_feature(description.inputDescriptionsByName[@"global_bias"], "global_bias",
                                     {1, 1, S, S}, MLMultiArrayDataTypeFloat16, error) ||
          !check_multi_array_feature(description.inputDescriptionsByName[@"local_bias"], "local_bias",
                                     {1, 1, S, S}, MLMultiArrayDataTypeFloat16, error) ||
          !check_multi_array_feature(description.inputDescriptionsByName[@"pool"], "pool", {K, S},
                                     MLMultiArrayDataTypeFloat16, error) ||
          !check_multi_array_feature(description.outputDescriptionsByName[@"embedding"], "embedding",
                                     {K, static_cast<NSInteger>(kEmbeddingDim)}, MLMultiArrayDataTypeFloat32, error)) {
        return false;
      }
      break;
    case GemmaBucketKind::kPackedWindow:
      if (!check_multi_array_feature(description.inputDescriptionsByName[@"global_bias"], "global_bias",
                                     {1, 1, S, S}, MLMultiArrayDataTypeFloat16, error) ||
          !check_multi_array_feature(description.inputDescriptionsByName[@"band_bias"], "band_bias",
                                     {1, 1, S, 1536}, MLMultiArrayDataTypeFloat16, error) ||
          !check_multi_array_feature(description.inputDescriptionsByName[@"pool"], "pool", {K, S},
                                     MLMultiArrayDataTypeFloat16, error) ||
          !check_multi_array_feature(description.outputDescriptionsByName[@"embedding"], "embedding",
                                     {K, static_cast<NSInteger>(kEmbeddingDim)}, MLMultiArrayDataTypeFloat32, error)) {
        return false;
      }
      break;
    case GemmaBucketKind::kLongWindow:
      if (!check_multi_array_feature(description.inputDescriptionsByName[@"band_bias"], "band_bias",
                                     {1, 1, S, 1536}, MLMultiArrayDataTypeFloat16, error) ||
          !check_multi_array_feature(description.inputDescriptionsByName[@"key_bias"], "key_bias",
                                     {1, 1, 1, S}, MLMultiArrayDataTypeFloat16, error) ||
          !check_multi_array_feature(description.inputDescriptionsByName[@"pool"], "pool", {1, S},
                                     MLMultiArrayDataTypeFloat16, error) ||
          !check_multi_array_feature(description.outputDescriptionsByName[@"embedding"], "embedding",
                                     {1, static_cast<NSInteger>(kEmbeddingDim)}, MLMultiArrayDataTypeFloat32, error)) {
        return false;
      }
      break;
  }
  return true;
}

}  // namespace

struct GemmaEmbeddingEngine::Impl {
  std::shared_ptr<const GemmaTokenizer> tokenizer;
  // One retained MLModel handle per lazily loaded Core ML text function, keyed
  // by its exact function name (embed_64 at startup; longer buckets / embed_512
  // on first use). Handles are never shared across functions.
  std::map<std::string, void *> bucket_handles;
  // T31a: W4A16 packages use the coremltools-compatible classic single-
  // function ModelDescription whose sole ML Program function is named "main";
  // the public model function/bucket name stays embed_64.
  bool classic_main_function = false;
  std::vector<GemmaTextBucket> available_text_buckets;
  std::size_t context_limit = 0;
  // T38: -c/--ctx-size as requested (0 = model default). Text and multimodal
  // requests share the effective context limit; raw-safetensors auto-mode media
  // keeps its generated embed_512 bucket reachable up to 512 rows.
  std::size_t configured_ctx_size = 0;
  bool allow_truncate = false;
  mutable std::mutex bucket_mutex;
  std::unique_ptr<GemmaVisionTower> vision;
  bool vision_available = false;
  std::string vision_detail;
  std::unique_ptr<GemmaAudioTower> audio;
  bool audio_available = false;
  std::string audio_detail;
  const std::uint16_t *embedding_table = nullptr;
  void *table_mapping = MAP_FAILED;
  std::size_t table_mapping_size = 0;
  GemmaEmbeddingInfo info;
  ModelMetadata metadata;
  mutable std::mutex state_mutex;
  std::string raw_model_dir;
  std::string cache_dir;
  CoreMlSourceFingerprint source_fingerprint;
  bool coreai_mode = false;
  CoreAiConverterResolution coreai_converter;
  MetricsRegistry *metrics = nullptr;
  std::shared_ptr<ModalityIdleController> idle;

  // T39a helpers: synchronize /props tower status and ensure the shared
  // 512-token multimodal text bucket is loaded (or fail explicitly).
  void sync_modality_towers();
  bool ensure_embed512_loaded(bool preload, std::string *error);
  // T39b helpers: release idle media Core ML handles (called while the
  // ModalityIdleController media lock is held), and lock-checked bucket map
  // observations for concurrent text requests.
  void release_idle_modalities(const std::vector<ModalityIdleController::Resource> &resources);
  bool has_loaded_buckets() const;

  ~Impl() {
    if (idle) {
      idle->stop();
      idle.reset();
    }
    if (table_mapping != MAP_FAILED && table_mapping != nullptr) {
      ::munmap(table_mapping, table_mapping_size);
      table_mapping = nullptr;
      embedding_table = nullptr;
    }
    for (auto &entry : bucket_handles) {
      if (entry.second == nullptr) continue;
      GAEGemmaCoreMlHolder *holder = (__bridge_transfer GAEGemmaCoreMlHolder *)entry.second;
      (void)holder;
      entry.second = nullptr;
    }

    bucket_handles.clear();
  }
};

// Lazily loads one text function from the already compiled multi-function
// artifact and caches the retained handle by exact function name. The first
// use logs load/plan timings and the function's compute plan for device evidence.
template <typename ImplT>
GAEGemmaCoreMlHolder *load_gemma_bucket_handle(ImplT &impl, const GemmaTextBucket &bucket, std::string *error, bool preload = false) {
  std::lock_guard<std::mutex> bucket_lock(impl.bucket_mutex);
  auto existing = impl.bucket_handles.find(bucket.function);
  if (existing != impl.bucket_handles.end() && existing->second != nullptr) {
    GAEGemmaCoreMlHolder *cached = (__bridge GAEGemmaCoreMlHolder *)existing->second;
    if (cached.model != nil || cached.coreaiHandle != nullptr) return cached;
    if (error) *error = "Core ML function " + bucket.function + " is no longer available";
    return nullptr;
  }
  using Clock = std::chrono::steady_clock;
  auto elapsed_ms = [](Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  };
  auto started = Clock::now();
  if (impl.coreai_mode && impl.info.gguf_mode) {
    CoreAiLoadResult coreai_res;
    std::string coreai_err;
    if (!coreai_prepare_and_load_bucket(impl.cache_dir, impl.raw_model_dir, impl.source_fingerprint,
                                        impl.info.gguf_source_dtype, bucket, impl.coreai_converter,
                                        false, true, &coreai_res, &coreai_err)) {
      if (error) *error = "cannot load Core AI function " + bucket.function + ": " + coreai_err;
      return nullptr;
    }
    GAEGemmaCoreMlHolder *holder = [[GAEGemmaCoreMlHolder alloc] init];
    holder.coreaiHandle = coreai_res.handle;
    impl.bucket_handles[bucket.function] = (__bridge_retained void *)holder;
    std::fprintf(stderr,
                 "%s: gemma text bucket %s: state=loaded backend=coreai decision=%s action=%s function=%s "
                 "profile=%s compute_units=%s bucket_tokens=%zu slots=%zu artifact=%s load_ms=%.3f compile_ms=%lld conversion_ms=%.3f validate_ms=%.3f function_load_ms=%.3f\n",
                 "ghost-ane-embed", preload ? "preloaded" : "lazy-loaded",
                 coreai_res.decision.c_str(), coreai_res.action.c_str(), bucket.function.c_str(),
                 kCoreAiProfile, kCoreAiComputeUnits, bucket.tokens, bucket.slots,
                 coreai_res.paths.aimodel_path.c_str(), elapsed_ms(started),
                 static_cast<long long>(coreai_res.specialize_invoked ? coreai_res.compile_ms : 0),
                 coreai_res.conversion_ms, coreai_res.validation_ms, coreai_res.load_ms);
    return holder;
  }
  MLModelConfiguration *configuration = [[MLModelConfiguration alloc] init];
  configuration.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
  configuration.functionName = impl.classic_main_function ? @"main" : [NSString stringWithUTF8String:bucket.function.c_str()];
  const std::string display_name = "GhostAneEmbed Gemma " + bucket.function;
  configuration.modelDisplayName = [NSString stringWithUTF8String:display_name.c_str()];
  std::string bucket_compiled = impl.info.compiled_model_path;
  std::unique_ptr<FILE, decltype(&std::fclose)> gguf_cache_lock(nullptr, std::fclose);
  int compile_calls = 0;
  if (bucket.function == "embed_512" && impl.info.raw_safetensors_mode) {
    const std::string source_hash = sha256_file(impl.raw_model_dir + "/model.safetensors");
    const std::string base = impl.cache_dir + "/raw_text512/" + source_hash;
    const std::string package512 = base + "/EmbeddingGemma2Text512.mlpackage";
    const std::string artifact512 = base + "/EmbeddingGemma2Text512.mlmodelc";
    std::error_code ec;
    std::filesystem::create_directories(base, ec);
    if (ec) {
      if (error) *error = "cannot prepare raw text512 cache directory: " + ec.message();
      return nullptr;
    }
    if (!std::filesystem::is_directory(package512, ec)) {
      GemmaPackageReport report;
      std::string gen_error;
      if (!generate_gemma_text_bucket_package(impl.raw_model_dir, base, static_cast<int>(bucket.tokens), static_cast<int>(bucket.slots), "embed_512",
                                              "EmbeddingGemma2Text512.mlpackage", nullptr, &report, &gen_error)) {
        if (error) *error = "cannot generate raw 512-token text package for multimodal: " + gen_error;
        return nullptr;
      }
    }
    if (!std::filesystem::is_directory(artifact512, ec)) {
      const std::string staging = base + "/staging-text512-" + std::to_string(::getpid());
      std::string ce;
      ++compile_calls;
      if (!compile_package_into([NSString stringWithUTF8String:package512.c_str()], staging, &ce)) {
        if (error) *error = "cannot compile raw 512-token text package for multimodal: " + ce;
        return nullptr;
      }
      std::filesystem::remove_all(artifact512, ec);
      std::filesystem::rename(staging, artifact512, ec);
      if (ec) {
        if (error) *error = "cannot publish compiled raw text512 artifact: " + ec.message();
        return nullptr;
      }
    }
    bucket_compiled = artifact512;
  }
  if (bucket.function == "embed_512" && impl.info.mlx_mode) {
    const std::string source_hash = !impl.info.cache_source_fingerprint.empty()
                                        ? impl.info.cache_source_fingerprint
                                        : sha256_file(impl.raw_model_dir + "/model.safetensors");
    const std::string base = impl.cache_dir + "/mlx_text512/" + source_hash;
    const std::string package512 = base + "/EmbeddingGemma2Text512.mlpackage";
    const std::string artifact512 = base + "/EmbeddingGemma2Text512.mlmodelc";
    const std::string report512 = base + "/conversion_report.json";
    std::error_code ec;
    std::filesystem::create_directories(base, ec);
    if (ec) {
      if (error) *error = "cannot prepare MLX text512 cache directory: " + ec.message();
      return nullptr;
    }
    auto regular_nonempty = [](const std::string &path) {
      std::error_code size_ec;
      return std::filesystem::is_regular_file(path, size_ec) &&
             std::filesystem::file_size(path, size_ec) > 0 && !size_ec;
    };
    bool package_valid = regular_nonempty(package512 + "/Manifest.json") &&
                         regular_nonempty(package512 + "/Data/com.apple.CoreML/model.mlmodel") &&
                         regular_nonempty(package512 + "/Data/com.apple.CoreML/weights/weight.bin") &&
                         regular_nonempty(report512);
    if (package_valid) {
      try {
        const Json report = Json::parse([&] {
          std::ifstream in(report512, std::ios::binary);
          return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        }());
        const Json *function = report.find("function_name");
        const Json *tokens = report.find("bucket_tokens");
        package_valid = function != nullptr && function->is_string() && function->as_string() == bucket.function &&
                        tokens != nullptr && tokens->is_number() &&
                        static_cast<std::size_t>(tokens->as_int64()) == bucket.tokens;
      } catch (...) {
        package_valid = false;
      }
    }
    if (!package_valid) {
      std::filesystem::remove_all(package512, ec);
      std::filesystem::remove_all(report512, ec);
      GemmaPackageReport report;
      std::string gen_error;
      if (!generate_gemma_mlx_text_bucket_package(impl.raw_model_dir, base, static_cast<int>(bucket.tokens),
                                                  static_cast<int>(bucket.slots), bucket.function,
                                                  "EmbeddingGemma2Text512.mlpackage", nullptr, &report, &gen_error)) {
        if (error) *error = "cannot generate MLX 512-token text package for multimodal: " + gen_error;
        return nullptr;
      }
    }
    if (!std::filesystem::is_directory(artifact512, ec)) {
      const std::string staging = base + "/staging-text512-" + std::to_string(::getpid());
      std::string ce;
      ++compile_calls;
      if (!compile_package_into([NSString stringWithUTF8String:package512.c_str()], staging, &ce)) {
        std::filesystem::remove_all(staging, ec);
        if (error) *error = "cannot compile MLX 512-token text package for multimodal: " + ce;
        return nullptr;
      }
      std::filesystem::remove_all(artifact512, ec);
      std::filesystem::rename(staging, artifact512, ec);
      if (ec) {
        std::filesystem::remove_all(staging, ec);
        if (error) *error = "cannot publish compiled MLX text512 artifact: " + ec.message();
        return nullptr;
      }
    }
    bucket_compiled = artifact512;
  }
  if (impl.info.gguf_mode &&
      (bucket.function == kGemmaGgufMediaTextBucketFunction || bucket.function == "embed_768" ||
       bucket.kind == GemmaBucketKind::kLongWindow)) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const std::string key = gemma_gguf_media_text_bucket_cache_key(
        impl.source_fingerprint, impl.info.gguf_source_dtype, bucket.function,
        static_cast<int>(bucket.tokens), static_cast<int>(bucket.slots));
    const std::string root = impl.cache_dir + "/" + kGemmaGgufMediaTextRootName;
    const std::string base = gemma_gguf_media_text_bucket_dir(impl.cache_dir, key);
    const std::string bucket_name = "EmbeddingGemma2Text" + std::to_string(bucket.tokens);
    const std::string package_name = bucket_name + ".mlpackage";
    const std::string package512 = base + "/" + package_name;
    const std::string artifact512 = base + "/" + bucket_name + ".mlmodelc";
    const std::string report512 = base + "/conversion_report.json";
    auto regular_nonempty = [](const std::string &path) {
      std::error_code size_ec;
      return fs::is_regular_file(path, size_ec) && fs::file_size(path, size_ec) > 0 && !size_ec;
    };
    auto read_text = [](const std::string &path) {
      std::ifstream in(path, std::ios::binary);
      return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    };
    auto valid_generated_bundle = [&]() -> bool {
      try {
        if (!regular_nonempty(package512 + "/Manifest.json") ||
            !regular_nonempty(package512 + "/Data/com.apple.CoreML/model.mlmodel") ||
            !regular_nonempty(package512 + "/Data/com.apple.CoreML/weights/weight.bin") ||
            !regular_nonempty(report512)) {
          return false;
        }
        const Json report = Json::parse(read_text(report512));
        if (!report.is_object()) return false;
        const Json *function = report.find("function_name");
        const Json *tokens = report.find("bucket_tokens");
        const Json *dtype = report.find("source_dtype");
        const Json *source = report.find("source");
        const Json *pkg = report.find("package");
        if (function == nullptr || !function->is_string() || function->as_string() != bucket.function ||
            tokens == nullptr || !tokens->is_number() ||
            tokens->as_int64() != static_cast<long long>(bucket.tokens) || dtype == nullptr || !dtype->is_string() ||
            dtype->as_string() != impl.info.gguf_source_dtype || source == nullptr || !source->is_object() ||
            pkg == nullptr || !pkg->is_object()) {
          return false;
        }
        const Json *fingerprint = source->find("fingerprint_sha256");
        if (fingerprint == nullptr || !fingerprint->is_string() ||
            fingerprint->as_string() != impl.source_fingerprint.sha256) {
          return false;
        }
        const Json *model_sha = pkg->find("model_mlmodel_sha256");
        const Json *weight_sha = pkg->find("weight_bin_sha256");
        if (model_sha == nullptr || !model_sha->is_string() || weight_sha == nullptr || !weight_sha->is_string()) {
          return false;
        }
        return sha256_file(package512 + "/Data/com.apple.CoreML/model.mlmodel") == model_sha->as_string() &&
               sha256_file(package512 + "/Data/com.apple.CoreML/weights/weight.bin") == weight_sha->as_string();
      } catch (...) {
        return false;
      }
    };
    auto valid_artifact = [&]() -> bool {
      std::error_code artifact_ec;
      return fs::is_directory(artifact512, artifact_ec) && regular_nonempty(artifact512 + "/coremldata.bin") &&
             regular_nonempty(artifact512 + "/model.mil") && fs::is_directory(artifact512 + "/weights", artifact_ec);
    };
    fs::create_directories(root, ec);
    if (ec) {
      if (error) *error = "cannot prepare GGUF text512 cache root: " + ec.message();
      return nullptr;
    }
    // A second process must not replace the cache entry while Core ML is
    // preparing or loading it. Keep the lock outside the replaceable directory.
    const std::string lock_path = root + "/" + key + ".lock";
    gguf_cache_lock.reset(std::fopen(lock_path.c_str(), "a"));
    if (!gguf_cache_lock || ::flock(::fileno(gguf_cache_lock.get()), LOCK_EX) != 0) {
      if (error) *error = "cannot lock GGUF text cache for " + bucket.function + ": " + std::strerror(errno);
      return nullptr;
    }
    std::string conversion_decision = "cache-hit";
    if (!valid_generated_bundle()) {
      const std::string staging = root + "/.staging-package-" + key;
      fs::remove_all(staging, ec);
      fs::create_directories(staging, ec);
      if (ec) {
        if (error) *error = "cannot prepare GGUF text512 staging directory: " + ec.message();
        return nullptr;
      }
      GemmaPackageReport report;
      std::string gen_error;
      std::fprintf(stderr,
                   "%s: gemma gguf media text bucket conversion requested: function=%s bucket_tokens=%zu slots=%zu "
                   "source_dtype=%s key=%s\n",
                   "ghost-ane-embed", bucket.function.c_str(), bucket.tokens, bucket.slots,
                   impl.info.gguf_source_dtype.c_str(), key.c_str());
      const auto convert_start = Clock::now();
      if (!generate_gemma_gguf_text_bucket_package(impl.raw_model_dir, staging, static_cast<int>(bucket.tokens),
                                                   static_cast<int>(bucket.slots), bucket.function,
                                                    package_name, &impl.source_fingerprint,
                                                   &report, &gen_error)) {
        std::error_code cleanup_ec;
        fs::remove_all(staging, cleanup_ec);
        if (error) *error = "cannot generate GGUF " + bucket.function + " text package for multimodal: " + gen_error;
        return nullptr;
      }
      fs::remove_all(base, ec);
      fs::rename(staging, base, ec);
      if (ec) {
        std::error_code cleanup_ec;
        fs::remove_all(staging, cleanup_ec);
        if (error) *error = "cannot publish generated GGUF multimodal text package: " + ec.message();
        return nullptr;
      }
      conversion_decision = "generated";
      std::fprintf(stderr,
                   "%s: gemma gguf media text bucket conversion ready: decision=generated function=%s "
                   "bucket_tokens=%zu slots=%zu source_dtype=%s key=%s ops=%zu blobs=%zu model_bytes=%llu "
                   "weight_bytes=%llu conversion_ms=%.3f package=%s report=%s\n",
                   "ghost-ane-embed", bucket.function.c_str(), bucket.tokens, bucket.slots,
                   impl.info.gguf_source_dtype.c_str(), key.c_str(), report.operation_count,
                   report.weight_blob_count, static_cast<unsigned long long>(report.model_bytes),
                   static_cast<unsigned long long>(report.weight_bytes), elapsed_ms(convert_start),
                   package512.c_str(), report512.c_str());
    } else {
      std::fprintf(stderr,
                   "%s: gemma gguf media text bucket conversion ready: decision=cache-hit function=%s "
                   "bucket_tokens=%zu slots=%zu source_dtype=%s key=%s package=%s report=%s\n",
                   "ghost-ane-embed", bucket.function.c_str(), bucket.tokens, bucket.slots,
                   impl.info.gguf_source_dtype.c_str(), key.c_str(), package512.c_str(), report512.c_str());
    }
    if (!valid_artifact()) {
      const std::string staging_artifact = base + "/.staging-artifact";
      fs::remove_all(staging_artifact, ec);
      ++compile_calls;
      std::string compile_error;
      if (!compile_package_into([NSString stringWithUTF8String:package512.c_str()], staging_artifact,
                                &compile_error)) {
        std::error_code cleanup_ec;
        fs::remove_all(staging_artifact, cleanup_ec);
        if (error) *error = "cannot compile GGUF " + bucket.function + " text package for multimodal: " + compile_error;
        return nullptr;
      }
      fs::remove_all(artifact512, ec);
      fs::rename(staging_artifact, artifact512, ec);
      if (ec) {
        std::error_code cleanup_ec;
        fs::remove_all(staging_artifact, cleanup_ec);
        if (error) *error = "cannot publish compiled GGUF text bucket artifact: " + ec.message();
        return nullptr;
      }
    }
    std::fprintf(stderr,
                 "%s: gemma gguf media text bucket: decision=%s function=%s key=%s package=%s artifact=%s "
                 "compile_calls=%d\n",
                 "ghost-ane-embed", conversion_decision.c_str(), bucket.function.c_str(), key.c_str(),
                 package512.c_str(), artifact512.c_str(), compile_calls);
    bucket_compiled = artifact512;
  }
  NSString *compiled_ns = [NSString stringWithUTF8String:bucket_compiled.c_str()];
  std::string load_error;
  MLModel *model = load_model_from_compiled(compiled_ns, configuration, &load_error);
  const double load_ms = elapsed_ms(started);
  if (model == nil) {
    if (error) *error = "cannot load Core ML function " + bucket.function + ": " + load_error;
    return nullptr;
  }
  std::string description_error;
  if (!validate_gemma_bucket_description(model.modelDescription, bucket, &description_error)) {
    if (error) *error = description_error;
    return nullptr;
  }
  GAEGemmaCoreMlHolder *holder = [[GAEGemmaCoreMlHolder alloc] init];
  holder.model = model;
  impl.bucket_handles[bucket.function] = (__bridge_retained void *)holder;
  std::fprintf(stderr,
               "%s: gemma text bucket %s: state=loaded function=%s profile=%s "
               "compute_units=cpuAndNeuralEngine bucket_tokens=%zu slots=%zu artifact=%s load_ms=%.3f compile_calls=%d\n",
               "ghost-ane-embed", preload ? "preloaded" : "lazy-loaded", bucket.function.c_str(),
               impl.info.cache_profile.c_str(), bucket.tokens, bucket.slots, bucket_compiled.c_str(), load_ms,
               compile_calls);
  return holder;
}

void GemmaEmbeddingEngine::Impl::sync_modality_towers() {
  const bool vision_loaded = vision_available && vision && (vision->loaded() || vision->video_loaded());
  const bool video_loaded = vision_available && vision && vision->video_loaded();
  const bool audio_loaded = audio_available && audio && audio->loaded();
  bool text_loaded = false;
  {
    std::lock_guard<std::mutex> bucket_lock(bucket_mutex);
    text_loaded = !bucket_handles.empty();
  }
  const std::string vision_state = vision_loaded ? "loaded" : (vision_available ? "unloaded" : "unavailable");
  const std::string audio_state = audio_loaded ? "loaded" : (audio_available ? "unloaded" : "unavailable");
  std::lock_guard<std::mutex> state_lock(state_mutex);
  info.vision_state = vision_state;
  info.video_state = video_loaded ? "loaded" : (vision_available ? "unloaded" : "unavailable");
  info.audio_state = audio_state;
  metadata.modality_towers = {
      {"text", true, text_loaded, text_loaded ? "loaded" : "unloaded"},
      {"vision", vision_available, vision_loaded, vision_state},
      {"audio", audio_available, audio_loaded, audio_state},
  };
}

bool GemmaEmbeddingEngine::Impl::has_loaded_buckets() const {
  std::lock_guard<std::mutex> bucket_lock(bucket_mutex);
  return !bucket_handles.empty();
}

void GemmaEmbeddingEngine::Impl::release_idle_modalities(
    const std::vector<ModalityIdleController::Resource> &resources) {
  if (resources.empty()) return;
  std::vector<std::string> released;
  const long long timeout_ms = idle ? static_cast<long long>(idle->timeout().count()) : 0;
  @autoreleasepool {
    for (const ModalityIdleController::Resource resource : resources) {
      switch (resource) {
        case ModalityIdleController::Resource::kVision: {
          if (metrics != nullptr) metrics->set_modality_tower("vision", "unloading", true);
          std::fprintf(stderr,
                       "%s: modality idle unload: tower=vision state=loaded -> unloading (timeout_ms=%lld)\n",
                       "ghost-ane-embed", timeout_ms);
          if (vision && !vision->unload(nullptr)) {
            if (metrics != nullptr) metrics->set_modality_tower("vision", "loaded", true);
            break;
          }
          released.push_back("vision");
          if (metrics != nullptr) metrics->set_modality_tower("vision", "unloaded", true);
          std::fprintf(stderr, "%s: modality idle unload: tower=vision state=unloading -> unloaded\n",
                       "ghost-ane-embed");
          break;
        }
        case ModalityIdleController::Resource::kAudio: {
          if (metrics != nullptr) metrics->set_modality_tower("audio", "unloading", true);
          std::fprintf(stderr,
                       "%s: modality idle unload: tower=audio state=loaded -> unloading (timeout_ms=%lld)\n",
                       "ghost-ane-embed", timeout_ms);
          if (audio && !audio->unload(nullptr)) {
            if (metrics != nullptr) metrics->set_modality_tower("audio", "loaded", true);
            break;
          }
          released.push_back("audio");
          if (metrics != nullptr) metrics->set_modality_tower("audio", "unloaded", true);
          std::fprintf(stderr, "%s: modality idle unload: tower=audio state=unloading -> unloaded\n",
                       "ghost-ane-embed");
          break;
        }
        case ModalityIdleController::Resource::kMultimodalText: {
          // The 512-token graph may also be required for text serving.
          if (info.gguf_mode && context_limit > kBucketTokens) break;
          void *handle = nullptr;
          {
            std::lock_guard<std::mutex> bucket_lock(bucket_mutex);
            const auto existing = bucket_handles.find("embed_512");
            if (existing != bucket_handles.end() && existing->second != nullptr) {
              handle = existing->second;
              bucket_handles.erase(existing);
            }
          }
          if (handle != nullptr) {
            GAEGemmaCoreMlHolder *holder = (__bridge_transfer GAEGemmaCoreMlHolder *)handle;
            holder.model = nil;
            if (holder.coreaiHandle != nullptr) {
              ghostane_coreai_release(holder.coreaiHandle);
              holder.coreaiHandle = nullptr;
            }
            released.push_back("embed_512");
            std::fprintf(stderr,
                         "%s: gemma text bucket embed_512: state=loaded -> unloaded (idle timeout_ms=%lld)\n",
                         "ghost-ane-embed", timeout_ms);
          }
          break;
        }
      }
    }
  }
  sync_modality_towers();
  if (!released.empty()) {
    std::string joined;
    for (const std::string &name : released) {
      if (!joined.empty()) joined += ",";
      joined += name;
    }
    std::fprintf(stderr,
                 "%s: modality idle unload: timeout_ms=%lld released=[%s] "
                 "note=coreml-handles-released-text-trunk-online\n",
                 "ghost-ane-embed", timeout_ms, joined.c_str());
  }
}

bool GemmaEmbeddingEngine::Impl::ensure_embed512_loaded(bool preload, std::string *error) {
  const GemmaTextBucket image_bucket{"embed_512", kImageBucketTokens, kImageBucketSlots,
                                     GemmaBucketKind::kPackedSquare};
  return load_gemma_bucket_handle(*this, image_bucket, error, preload) != nullptr;
}
GemmaEmbeddingEngine::GemmaEmbeddingEngine() : impl_(std::make_unique<Impl>()) {}
GemmaEmbeddingEngine::~GemmaEmbeddingEngine() = default;

bool validate_gemma_model_directory(const std::string &model_dir, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  std::error_code ec;
  const std::filesystem::path root(model_dir);
  if (std::filesystem::is_regular_file(root, ec)) {
    if (!looks_like_gemma_gguf_file(model_dir)) {
      return fail("'" + model_dir + "' is not a GGUF model file");
    }
    return validate_gemma_gguf_file(model_dir, error);
  }
  if (!std::filesystem::is_directory(root, ec)) {
    return fail("'" + model_dir + "' is not a directory");
  }
  if (looks_like_gemma_mlx_directory(model_dir)) {
    return validate_gemma_mlx_directory(model_dir, error);
  }
  if (looks_like_gemma_safetensors_directory(model_dir)) {
    return validate_gemma_safetensors_directory(model_dir, error);
  }
  const std::filesystem::path package = root / kPackageDirName;
  if (!std::filesystem::is_directory(package, ec)) {
    return fail("'" + model_dir + "' is a directory without a compatible EmbeddingGemma 2 Core ML package: missing '" +
                std::string(kPackageDirName) + "'");
  }
  const std::vector<std::string> package_files = {"Manifest.json", "Data/com.apple.CoreML/model.mlmodel",
                                                  "Data/com.apple.CoreML/weights/weight.bin"};
  for (const std::string &relative : package_files) {
    if (!std::filesystem::is_regular_file(package / relative, ec)) {
      return fail("'" + model_dir + "': Core ML package is missing '" + relative + "'");
    }
  }
  const std::filesystem::path table = root / "embeddings.bf16";
  const std::uint64_t table_size = std::filesystem::is_regular_file(table, ec) ? std::filesystem::file_size(table, ec) : 0;
  if (ec || table_size != kEmbeddingTableBytes) {
    return fail("'" + model_dir + "': embeddings.bf16 is missing or has the wrong size (expected " +
                std::to_string(kEmbeddingTableBytes) + " bytes)");
  }
  const std::filesystem::path tokenizer = root / "tokenizer.json";
  if (!std::filesystem::is_regular_file(tokenizer, ec)) {
    return fail("'" + model_dir + "': missing tokenizer.json");
  }
  return true;
}

std::shared_ptr<const GemmaEmbeddingEngine> GemmaEmbeddingEngine::load(const GemmaEmbeddingOptions &options,
                                                                       std::string *error) {
  auto fail = [&](const std::string &message) -> std::shared_ptr<const GemmaEmbeddingEngine> {
    if (error) *error = message;
    return nullptr;
  };
  if (!validate_gemma_model_directory(options.model_dir, error)) return nullptr;
  if (options.cache_dir.empty()) return fail("cache directory is empty");
  if (!ane_quant_is_implemented(options.quant)) {
    return fail("requested --ane-quant mode is not implemented by this build");
  }
  if (!ane_quant_supported_for_backend(AneQuantBackend::kGemmaCoreMl, options.quant)) {
    return fail(ane_quant_unsupported_reason(AneQuantBackend::kGemmaCoreMl, options.quant));
  }
  const bool gguf_mode = looks_like_gemma_gguf_file(options.model_dir);
  const bool mlx_mode = !gguf_mode && looks_like_gemma_mlx_directory(options.model_dir);
  const bool raw_mode = !gguf_mode && !mlx_mode && looks_like_gemma_safetensors_directory(options.model_dir);
  const bool requested_w8a8 = options.quant == AneQuantMode::kW8A8;
  const bool requested_w4a16 = options.quant == AneQuantMode::kW4A16;
  const bool requested_quantized =
      options.quant == AneQuantMode::kW8A16 || requested_w8a8 || requested_w4a16;
  const std::string quant_mode_name = ane_quant_mode_name(options.quant);
  const std::string requested_quant_label = requested_w8a8 ? "W8A8" : (requested_w4a16 ? "W4A16" : "W8A16");
  if (requested_quantized) {
    if (!raw_mode) {
      const std::string source_kind = gguf_mode ? "GGUF" : (mlx_mode ? "MLX affine" : "prebuilt Core ML package");
      return fail("option '--ane-quant " + quant_mode_name + "' is not supported for " + source_kind +
                  " source; " + requested_quant_label +
                  " requires the read-only official high-precision EmbeddingGemma 2 safetensors directory "
                  "(prebuilt/pre-quantized sources are rejected explicitly, never silently reported as " +
                  quant_mode_name + ")");
    }
    if (!options.mmproj.empty()) {
      return fail("option '--mmproj' is not supported with '--ane-quant " + quant_mode_name + "': " +
                  requested_quant_label + " currently serves the text trunk only");
    }
  }
  const std::string root = options.model_dir;
  const bool generated_mode = raw_mode || gguf_mode || mlx_mode;
  std::string gguf_source_dtype;
  std::string mlx_source_dtype;
  std::string cache_error;
  if (gguf_mode && !gemma_gguf_source_dtype(root, &gguf_source_dtype, &cache_error)) {
    return fail(cache_error);
  }
  if (mlx_mode && !gemma_mlx_source_dtype(root, &mlx_source_dtype, &cache_error)) {
    return fail(cache_error);
  }
  const bool mlx_mxfp_mode = mlx_mode && mlx_source_dtype.rfind("mlx-mxfp", 0) == 0;
  const bool mlx_nvfp4_mode = mlx_mode && mlx_source_dtype.rfind("mlx-nvfp4", 0) == 0;
  const std::string mlx_label = mlx_nvfp4_mode ? "MLX NVFP4" : (mlx_mxfp_mode ? "MLX MXFP" : "MLX affine");
  // T13a/T14/T17/T18a/T18b/T32: fingerprint the read-only input before quant selection. The
  // Gemma input_version is the source fingerprint (also persisted in the Core
  // ML cache manifest source.sha256 and printed in the cache decision log).
  CoreMlSourceFingerprint source_fingerprint;
  if (gguf_mode) {
    if (!compute_gemma_gguf_source_fingerprint(root, &source_fingerprint, &cache_error)) {
      return fail("cannot fingerprint read-only EmbeddingGemma 2 GGUF source: " + cache_error);
    }
  } else if (mlx_mode) {
    if (!compute_gemma_mlx_source_fingerprint(root, &source_fingerprint, &cache_error)) {
      return fail("cannot fingerprint read-only EmbeddingGemma 2 " + mlx_label + " source: " + cache_error);
    }
  } else if (raw_mode) {
    if (!compute_gemma_raw_source_fingerprint(root, &source_fingerprint, &cache_error)) {
      return fail("cannot fingerprint read-only EmbeddingGemma 2 safetensors source: " + cache_error);
    }
  } else if (!compute_coreml_source_fingerprint(root, &source_fingerprint, &cache_error)) {
    return fail("cannot fingerprint read-only Core ML source: " + cache_error);
  }
  AneQuantSourceKind source_kind = AneQuantSourceKind::kPrebuiltCoreMlPackage;
  if (gguf_mode) source_kind = AneQuantSourceKind::kGguf;
  else if (mlx_mode) source_kind = AneQuantSourceKind::kMlx;
  else if (raw_mode) source_kind = AneQuantSourceKind::kOfficialSafetensors;
  QuantSelectionContext quant_context;
  quant_context.device = current_execution_device();
  quant_context.eligible_profiles = ane_quant_source_profiles(AneQuantBackend::kGemmaCoreMl, source_kind);
  const AneQuantResolution quant_resolution = resolve_ane_quant_policy(
      AneQuantBackend::kGemmaCoreMl, options.quant, kModelName, source_fingerprint.sha256,
      options.quant_records, quant_context);
  const AneQuantPolicy &quant_policy = quant_resolution.policy;
  // T53c: execution flags follow the resolved actual profile, not only the
  // requested mode, so auto-selected w8a16/w8a8/w4a16 run the same real
  // low-bit conversion, function naming and text-only media contract as the
  // corresponding explicit mode (requested_quant stays auto).
  const bool w8a16_mode = quant_policy.effective_profile == kGemmaW8A16EffectiveProfile;
  const bool w8a8_mode = quant_policy.effective_profile == kGemmaW8A8EffectiveProfile;
  const bool w4a16_mode = quant_policy.effective_profile == kGemmaW4A16EffectiveProfile;
  const bool quantized_text_mode = w8a16_mode || w8a8_mode || w4a16_mode;
  const bool classic_main_function = w4a16_mode;
  const std::string quant_mode_label = w8a8_mode ? "W8A8" : (w4a16_mode ? "W4A16" : "W8A16");
  if (quantized_text_mode && !raw_mode) {
    return fail("selected effective profile '" + quant_policy.effective_profile +
                "' requires the read-only official high-precision EmbeddingGemma 2 safetensors directory");
  }
  if (quantized_text_mode && !options.mmproj.empty() && !requested_quantized) {
    return fail("option '--mmproj' is not supported with '--ane-quant auto' selected effective profile '" +
                quant_policy.effective_profile + "': " + quant_mode_label +
                " currently serves the text trunk only");
  }
  const GemmaQuantProfile quant_profile = w8a8_mode ? GemmaQuantProfile::kW8A8
                                                    : (w4a16_mode ? GemmaQuantProfile::kW4A16
                                                                  : (w8a16_mode ? GemmaQuantProfile::kW8A16
                                                                                : GemmaQuantProfile::kFp16));

  GemmaAudioOptions audio_options;
  audio_options.model_dir = options.model_dir;
  audio_options.cache_dir = options.cache_dir;
  audio_options.mmproj = options.mmproj;
  audio_options.raw_safetensors = raw_mode;
  audio_options.mlx_source = mlx_mode;
  audio_options.mlx_source_fingerprint = mlx_mode ? source_fingerprint.sha256 : std::string();
  audio_options.metrics = options.metrics;
  GemmaAudioResources audio_resources;
  std::string audio_resolve_error;
  // T54c1/T54c2: both GGUF and MLX support companion/native audio towers.
  if (!resolve_gemma_audio_resources(audio_options, &audio_resources, &audio_resolve_error)) {
    return fail(audio_resolve_error);
  }
  GemmaVisionOptions vision_options;
  vision_options.model_dir = options.model_dir;
  // T54c1/T54c2: audio-only -mm/--mmproj is handled inside vision resource
  // resolution (honest unavailable) so a combined media directory can supply
  // both companion towers through the same explicit path alongside GGUF/MLX text.
  vision_options.mmproj = options.mmproj;
  vision_options.cache_dir = options.cache_dir;
  vision_options.requested_quant = quant_policy.requested_quant;
  vision_options.metrics = options.metrics;
  vision_options.raw_safetensors = raw_mode;
  vision_options.raw_source_fingerprint = raw_mode ? source_fingerprint.sha256 : std::string();
  vision_options.mlx_source = mlx_mode;
  vision_options.mlx_source_fingerprint = mlx_mode ? source_fingerprint.sha256 : std::string();
  GemmaVisionResources vision_resources;
  std::string vision_resolve_error;
  // T54c1/T54c2: both GGUF and MLX support companion/native vision towers.
  if (!resolve_gemma_vision_resources(vision_options, &vision_resources, &vision_resolve_error)) {
    return fail(vision_resolve_error);
  }
  if (quantized_text_mode) {
    // Quantized actual profiles (T29a W8A16, T30a W8A8, T31a W4A16, selected
    // explicitly or by T53c auto) serve the text trunk only.
    const std::string quant_effective_cli =
        requested_quantized ? quant_mode_name
                            : ("auto selected effective_profile " + quant_policy.effective_profile);
    if (audio_resources.available) {
      audio_resources.available = false;
      audio_resources.needs_conversion = false;
      audio_resources.package_path.clear();
      audio_resources.source = "unavailable";
      audio_resources.detail = "--ane-quant " + quant_effective_cli +
                               " currently serves the text trunk only; media towers are not prepared";
    }
    if (vision_resources.available) {
      vision_resources.available = false;
      vision_resources.package_path.clear();
      vision_resources.position_embeddings_path.clear();
      vision_resources.source = "unavailable";
      vision_resources.detail = "--ane-quant " + quant_effective_cli +
                                " currently serves the text trunk only; media towers are not prepared";
    }
  }

  @autoreleasepool {
    using Clock = std::chrono::steady_clock;
    auto elapsed_ms = [](Clock::time_point start) {
      return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };
    const auto total_start = Clock::now();
    auto engine = std::shared_ptr<GemmaEmbeddingEngine>(new GemmaEmbeddingEngine());
    Impl &impl = *engine->impl_;
    impl.raw_model_dir = options.model_dir;
    impl.cache_dir = options.cache_dir;
    impl.source_fingerprint = source_fingerprint;
    impl.metrics = options.metrics;
    impl.classic_main_function = classic_main_function;
    impl.configured_ctx_size = options.ctx_size;
    {
      ModalityIdleController::Options idle_options;
      const int idle_seconds =
          options.modality_idle_timeout_seconds > 0 ? options.modality_idle_timeout_seconds : 0;
      idle_options.timeout = std::chrono::milliseconds(static_cast<long long>(idle_seconds) * 1000LL);
      idle_options.background_thread = true;
      Impl *const impl_ptr = &impl;
      idle_options.on_release = [impl_ptr](const std::vector<ModalityIdleController::Resource> &resources) {
        impl_ptr->release_idle_modalities(resources);
      };
      impl.idle = std::make_shared<ModalityIdleController>(std::move(idle_options));
    }
    if (vision_resources.available) {
      std::string vision_create_error;
      impl.vision = GemmaVisionTower::create(vision_options, vision_resources, &vision_create_error);
      if (!impl.vision) return fail("cannot initialize vision tower: " + vision_create_error);
      impl.vision_available = true;
    }
    if (audio_resources.available) {
      std::string audio_create_error;
      impl.audio = GemmaAudioTower::create(audio_options, audio_resources, &audio_create_error);
      if (!impl.audio) return fail("cannot initialize audio tower: " + audio_create_error);
      impl.audio_available = true;
    }
    impl.audio_detail = audio_resources.detail;
    impl.info.audio_available = impl.audio_available;
    impl.info.audio_source = audio_resources.source;
    impl.info.audio_detail = audio_resources.detail;
    impl.info.audio_state = impl.audio_available ? "unloaded" : "unavailable";
    impl.info.audio_package_path = audio_resources.package_path;
    impl.info.audio_function = kGemmaAudioFunctionName;
    impl.info.audio_bucket_tokens = kGemmaAudioBucketTokens;
    impl.vision_detail = vision_resources.detail;
    impl.info.vision_available = impl.vision_available;
    impl.info.vision_source = vision_resources.source;
    impl.info.vision_detail = vision_resources.detail;
    impl.info.vision_state = impl.vision_available ? "unloaded" : "unavailable";
    impl.info.vision_package_path = vision_resources.package_path;
    impl.info.vision_position_embeddings_path = vision_resources.position_embeddings_path;
    impl.info.vision_function = kGemmaVisionFunctionName;
    impl.info.video_function = kGemmaVisionVideoFunctionName;
    impl.info.video_state = impl.vision_available ? "unloaded" : "unavailable";
    CoreMlCacheConfig cache_config;
    cache_config.model_name = kModelName;
    cache_config.function_name = kFunctionName;
    cache_config.bucket_tokens = kBucketTokens;
    cache_config.compute_units = "cpuAndNeuralEngine";
    cache_config.profile = quant_policy.effective_profile;
    cache_config.requested_quant = quant_policy.requested_quant;
    cache_config.source_dtype = gguf_mode ? gguf_source_dtype : (mlx_mode ? mlx_source_dtype : "");
    NSString *os_version = [[NSProcessInfo processInfo] operatingSystemVersionString];
    cache_config.os_version = os_version != nil ? std::string(os_version.UTF8String) : "";

    const GemmaTextBucket primary_bucket{kFunctionName, kBucketTokens, kSlots, GemmaBucketKind::kPackedSquare};
    bool coreai_active = false;
    CoreAiConverterResolution coreai_converter;
    CoreAiLoadResult coreai_primary;
    if (gguf_mode && gguf_source_dtype == kCoreAiF16GgufSourceDtype && !quantized_text_mode &&
        !options.verify_cache_entry) {
      if (coreai_runtime_supported()) {
        std::string conv_err;
        if (!resolve_coreai_converter(&coreai_converter, &conv_err)) {
          return fail(conv_err);
        }
        if (coreai_converter.available) {
          coreai_active = true;
        } else {
          const CoreAiBucketReport probe = coreai_inspect_bucket(
              options.cache_dir, source_fingerprint, gguf_source_dtype, primary_bucket, coreai_converter, true);
          if (probe.state == CoreAiBucketState::kCached) {
            coreai_active = true;
          } else {
            std::fprintf(stderr,
                         "%s: coreai fallback to Core ML: converter not found and no persistent Core AI hit for embed_64\n",
                         "ghost-ane-embed");
          }
        }
      } else {
        std::fprintf(stderr, "%s: coreai unavailable on this macOS version; falling back to Core ML\n",
                     "ghost-ane-embed");
      }
    }
    struct CoreAiHandleReleaser {
      void **ptr = nullptr;
      ~CoreAiHandleReleaser() {
        if (ptr && *ptr) {
          ghostane_coreai_release(*ptr);
          *ptr = nullptr;
        }
      }
    } coreai_primary_guard{&coreai_primary.handle};
    if (coreai_active) {
      std::string coreai_err;
      if (!coreai_prepare_and_load_bucket(options.cache_dir, root, source_fingerprint, gguf_source_dtype,
                                          primary_bucket, coreai_converter, false, true, &coreai_primary, &coreai_err)) {
        return fail("cannot prepare/load Core AI embed_64: " + coreai_err);
      }
      impl.coreai_mode = true;
      impl.coreai_converter = coreai_converter;
    }
    const std::string cache_key = coreai_active ? coreai_primary.cache_key
                                                : compute_coreml_cache_key(source_fingerprint, cache_config);
    const CoreMlCachePaths cache_paths = coreml_cache_paths(options.cache_dir, cache_key);
    const std::string effective_entry_dir = coreai_active ? coreai_primary.paths.entry_dir : cache_paths.entry_dir;
    const std::string package_path = generated_mode ? effective_entry_dir + "/" + kPackageDirName
                                                    : root + "/" + kPackageDirName;
    const std::string tokenizer_path = gguf_mode ? ""
                                                 : (generated_mode ? effective_entry_dir + "/tokenizer.json"
                                                                   : root + "/tokenizer.json");
    const std::string table_path = generated_mode ? effective_entry_dir + "/embeddings.bf16" : root + "/embeddings.bf16";
    auto find_source_sha = [&](const std::string &relative_path) -> std::string {
      for (const CoreMlFileDigest &entry : source_fingerprint.files) {
        if (entry.path == relative_path) return entry.sha256;
      }
      return sha256_file(root + "/" + relative_path);
    };
    std::string backend_error;
    auto load_tokenizer_and_table = [&]() -> bool {
      std::string tokenizer_error;
      if (gguf_mode) {
        impl.tokenizer = GemmaTokenizer::load_from_gguf(root, &tokenizer_error);
      } else {
        impl.tokenizer = GemmaTokenizer::load_from_tokenizer_json(tokenizer_path, &tokenizer_error);
      }
      if (!impl.tokenizer) {
        backend_error = tokenizer_error;
        return false;
      }
      const int fd = ::open(table_path.c_str(), O_RDONLY);
      if (fd < 0) {
        backend_error = "cannot open '" + table_path + "': " + std::strerror(errno);
        return false;
      }
      struct stat table_stat {};
      if (::fstat(fd, &table_stat) != 0 || static_cast<std::uint64_t>(table_stat.st_size) != kEmbeddingTableBytes) {
        ::close(fd);
        backend_error = "'" + table_path + "' does not have the expected " +
                        std::to_string(kEmbeddingTableBytes) + " bytes";
        return false;
      }
      void *mapping = ::mmap(nullptr, static_cast<std::size_t>(table_stat.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
      ::close(fd);
      if (mapping == MAP_FAILED) {
        backend_error = "cannot map '" + table_path + "': " + std::strerror(errno);
        return false;
      }
      impl.table_mapping = mapping;
      impl.table_mapping_size = static_cast<std::size_t>(table_stat.st_size);
      impl.embedding_table = static_cast<const std::uint16_t *>(mapping);
      return true;
    };
    // Package-mode sources already provide tokenizer/table; load them before
    // any cache compilation exactly as T13a did. Raw mode gets them from the
    // generated cache entry after conversion/compile/publish.
    if (!generated_mode && !load_tokenizer_and_table()) return fail(backend_error);
    impl.metadata.model = kModelName;
    impl.metadata.context_length = kBucketTokens;
    impl.metadata.modalities = {"text"};
    if (impl.vision_available) {
      impl.metadata.modalities.push_back("image");
      impl.metadata.modalities.push_back("video");
    }
    if (impl.audio_available) impl.metadata.modalities.push_back("audio");
    // T54c1/T54c2: paired/native media provenance is reported only when at least
    // one media tower is available (text-only keeps existing metadata shape).
    if ((gguf_mode || mlx_mode) && (impl.vision_available || impl.audio_available)) {
      impl.metadata.media_sources.clear();
      MediaSourceStatus vision_status;
      vision_status.name = "vision";
      vision_status.available = impl.vision_available;
      vision_status.source = impl.vision_available ? vision_resources.source : "unavailable";
      vision_status.package_path = vision_resources.package_path;
      vision_status.function_name = kGemmaVisionFunctionName;
      vision_status.detail = vision_resources.detail;
      vision_status.source_dtype = vision_resources.source_dtype;
      vision_status.quantized_modules = vision_resources.quantized_modules;
      vision_status.high_precision_modules = vision_resources.high_precision_modules;
      impl.metadata.media_sources.push_back(std::move(vision_status));
      MediaSourceStatus audio_status;
      audio_status.name = "audio";
      audio_status.available = impl.audio_available;
      audio_status.source = impl.audio_available ? audio_resources.source : "unavailable";
      audio_status.package_path = audio_resources.package_path;
      audio_status.function_name = kGemmaAudioFunctionName;
      audio_status.detail = audio_resources.detail;
      audio_status.source_dtype = audio_resources.source_dtype;
      audio_status.quantized_modules = audio_resources.quantized_modules;
      audio_status.high_precision_modules = audio_resources.high_precision_modules;
      impl.metadata.media_sources.push_back(std::move(audio_status));
    }
    impl.metadata.default_dimensions = kEmbeddingDim;
    impl.metadata.mrl_dimensions = {128, 256, 512, 768};
    impl.metadata.normalization = "l2";
    // T05b: native mean pooling over all real sequence tokens (slot 0 weight
    // 1/n), projection + L2 normalization inside the Core ML graph; no marker.
    impl.metadata.pooling = "mean";
    impl.metadata.pooling_normalization = "l2";
    impl.metadata.profile = quant_policy.effective_profile;
    impl.metadata.compute_units = cache_config.compute_units;
    impl.metadata.requested_quant = quant_policy.requested_quant;
    impl.metadata.source_dtype = gguf_mode ? gguf_source_dtype
                                           : (mlx_mode ? mlx_source_dtype
                                                       : (raw_mode ? "bf16-safetensors" : quant_policy.source_dtype));
    impl.metadata.effective_profile = quant_policy.effective_profile;
    impl.metadata.quant_selection = quant_resolution.selection;
    impl.metadata.weight_conversion =
        quantized_text_mode ? quant_policy.weight_conversion
                            : (gguf_mode ? gguf_source_dtype + "-to-coreml-fp16+bf16-embedding-table"
                           : (mlx_mode ? mlx_source_dtype + "-to-coreml-fp16+bf16-embedding-table"
                                       : (raw_mode ? "bf16-safetensors-to-coreml-fp16-no-lower-bit-requant"
                                                   : quant_policy.weight_conversion)));
    impl.metadata.weight_precision = quant_policy.weight_precision;
    impl.metadata.activation_precision = quant_policy.activation_precision;
    impl.metadata.weight_quantization = quant_policy.weight_quantization;
    impl.metadata.activation_quantization = quant_policy.activation_quantization;
    impl.metadata.activation_scale_decomposition = quant_policy.activation_scale_decomposition;
    impl.metadata.function_name = kFunctionName;
    impl.metadata.bucket_tokens = kBucketTokens;

    impl.info.package_path = package_path;
    impl.info.compiled_model_path = cache_paths.artifact_dir;
    impl.info.model_name = kModelName;
    impl.info.function_name = kFunctionName;
    impl.info.bucket_tokens = kBucketTokens;
    impl.info.cache_key = cache_key;
    impl.info.cache_source_fingerprint = source_fingerprint.sha256;
    impl.info.cache_manifest_path = cache_paths.manifest_path;
    impl.info.cache_profile = cache_config.profile;
    impl.info.cache_compute_units = cache_config.compute_units;
    impl.info.cache_os_version = cache_config.os_version;
    impl.info.weight_precision = quant_policy.weight_precision;
    impl.info.activation_precision = quant_policy.activation_precision;
    impl.info.weight_quantization = quant_policy.weight_quantization;
    impl.info.activation_quantization = quant_policy.activation_quantization;
    impl.info.raw_safetensors_mode = raw_mode;
    impl.info.gguf_mode = gguf_mode;
    impl.info.gguf_source_dtype = gguf_source_dtype;
    impl.info.mlx_mode = mlx_mode;
    impl.info.mlx_source_dtype = mlx_source_dtype;
    impl.info.conversion_decision = generated_mode ? "cache-hit" : "not-applicable";
    impl.info.conversion_report_path = generated_mode ? effective_entry_dir + "/conversion_report.json" : "";
    std::vector<std::string> generated_asset_names = {std::string(kPackageDirName), std::string("embeddings.bf16")};
    if (!gguf_mode) generated_asset_names.push_back("tokenizer.json");
    generated_asset_names.push_back("conversion_report.json");

    MLModelConfiguration *configuration = nil;
    NSString *compiled_ns = nil;
    double validate_ms = coreai_primary.validation_ms;
    std::string decision = coreai_active ? coreai_primary.decision : "miss";
    std::string action = coreai_active ? coreai_primary.action : "compile";
    std::string reason = coreai_active ? coreai_primary.reason : std::string();
    auto invalidate_entry = [&]() {
      if (coreai_active) return;
      std::string invalidate_error;
      if (!invalidate_coreml_cache_entry(cache_paths, &invalidate_error)) {
        std::fprintf(stderr, "%s: warning: cannot invalidate incomplete Core ML cache entry '%s': %s\n",
                     "ghost-ane-embed", cache_paths.entry_dir.c_str(), invalidate_error.c_str());
      }
    };
    double compile_ms = coreai_primary.specialize_invoked ? static_cast<double>(coreai_primary.compile_ms) : 0.0;
    double load_ms = coreai_primary.load_ms;
    double conversion_ms = coreai_primary.conversion_ms;
    int compile_calls = coreai_active ? (coreai_primary.specialize_invoked ? 1 : 0) : 0;
    int conversion_calls = coreai_active ? (coreai_primary.converter_invoked ? 1 : 0) : 0;
    MLModel *model = nil;
    std::string cached_error;
    if (!coreai_active) {
      configuration = [[MLModelConfiguration alloc] init];
      configuration.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
      if (!w8a8_mode) configuration.functionName = classic_main_function ? @"main" : @"embed_64";
      configuration.modelDisplayName = @"GhostAneEmbed Gemma embed_64";
      compiled_ns = [NSString stringWithUTF8String:cache_paths.artifact_dir.c_str()];
      const auto validate_start = Clock::now();
      std::string validation_reason;
      const CoreMlCacheValidation validation =
          validate_coreml_cache_entry(cache_paths, source_fingerprint, cache_config, &validation_reason);
      validate_ms = elapsed_ms(validate_start);
      decision = validation == CoreMlCacheValidation::kHit
                     ? "hit"
                     : (validation == CoreMlCacheValidation::kMiss ? "miss" : "invalid");
      action = validation == CoreMlCacheValidation::kHit ? "load" : "compile";
      reason = validation_reason;
      if (validation == CoreMlCacheValidation::kInvalid) invalidate_entry();
    if (generated_mode) {
      if (validation == CoreMlCacheValidation::kHit) {
        const auto load_start = Clock::now();
        model = load_model_from_compiled(compiled_ns, configuration, &cached_error);
        load_ms = elapsed_ms(load_start);
        if (model == nil) {
          decision = "invalid";
          action = "compile";
          reason = "cached Core ML model load failed despite valid manifest: " + cached_error;
          invalidate_entry();
        }
      }
      if (model == nil) {
        std::string generated_stage;
        if (!allocate_generated_staging_dir(cache_paths, &generated_stage, &cache_error)) {
          return fail(cache_error.empty() ? "cannot prepare Gemma conversion staging directory" : cache_error);
        }
        auto cleanup_generated = [&]() {
          std::error_code cleanup_ec;
          if (!generated_stage.empty()) std::filesystem::remove_all(generated_stage, cleanup_ec);
        };
        std::string artifact_staging;
        if (!prepare_coreml_staging_path(cache_paths, &artifact_staging, &cache_error)) {
          cleanup_generated();
          return fail(cache_error.empty() ? "cannot prepare Core ML cache staging directory" : cache_error);
        }
        auto cleanup_all = [&]() {
          cleanup_generated();
          discard_coreml_staging(artifact_staging);
        };
        GemmaPackageReport package_report;
        const auto conversion_start = Clock::now();
        ++conversion_calls;
        std::string generation_error;
        const bool generated =
            gguf_mode ? generate_gemma_gguf_coreml_package(root, generated_stage, &source_fingerprint,
                                                           &package_report, &generation_error)
                      : (mlx_mode ? generate_gemma_mlx_coreml_package(root, generated_stage, &source_fingerprint,
                                                                      &package_report, &generation_error)
                                  : generate_gemma_coreml_package(root, generated_stage, &source_fingerprint,
                                                                 &package_report, &generation_error, quant_profile));
        if (!generated) {
          cleanup_all();
          return fail(generation_error + " (cache entry '" + cache_paths.entry_dir + "')");
        }
        conversion_ms = elapsed_ms(conversion_start);
        impl.info.conversion_decision = "generated";
        const auto compile_start = Clock::now();
        ++compile_calls;
        std::string compile_error;
        const std::string staged_package = generated_stage + "/" + kPackageDirName;
        const bool compiled = compile_package_into([NSString stringWithUTF8String:staged_package.c_str()],
                                                   artifact_staging, &compile_error);
        compile_ms = elapsed_ms(compile_start);
        if (!compiled) {
          cleanup_all();
          return fail(compile_error + " (cache entry '" + cache_paths.entry_dir + "')");
        }
        CoreMlCacheManifest manifest;
        if (!build_coreml_cache_manifest(source_fingerprint, cache_config, artifact_staging, &manifest, &cache_error)) {
          cleanup_all();
          return fail("cannot record compiled Core ML cache manifest: " + cache_error);
        }
        std::uint64_t generated_bytes = 0;
        if (!scan_coreml_artifact(generated_stage, &manifest.generated_files, &generated_bytes, &cache_error)) {
          cleanup_all();
          return fail("cannot inventory generated Gemma cache assets: " + cache_error);
        }
        if (!publish_generated_assets(cache_paths, generated_stage, generated_asset_names, &cache_error)) {
          cleanup_all();
          return fail(cache_error.empty() ? "cannot publish generated Gemma cache assets" : cache_error);
        }
        generated_stage.clear();
        if (!publish_coreml_cache_entry(cache_paths, artifact_staging, manifest, &cache_error)) {
          discard_coreml_staging(artifact_staging);
          return fail(cache_error.empty() ? "cannot publish compiled Core ML cache entry" : cache_error);
        }
        const auto load_start = Clock::now();
        model = load_model_from_compiled(compiled_ns, configuration, &cached_error);
        load_ms = elapsed_ms(load_start);
        if (model == nil) {
          invalidate_entry();
          return fail("failed to load Core ML function embed_64 from '" + cache_paths.artifact_dir +
                      "' after converting and compiling: " + cached_error);
        }
      }
    } else {
      if (validation == CoreMlCacheValidation::kHit) {
        const auto load_start = Clock::now();
        model = load_model_from_compiled(compiled_ns, configuration, &cached_error);
        load_ms = elapsed_ms(load_start);
        if (model == nil) {
          // A manifest-valid artifact still failed to load (for example because
          // Core ML itself rejects it); rebuild once rather than reuse it.
          decision = "invalid";
          action = "compile";
          reason = "cached Core ML model load failed despite valid manifest: " + cached_error;
          invalidate_entry();
        }
      }
      if (model == nil) {
        std::string staging_path;
        if (!prepare_coreml_staging_path(cache_paths, &staging_path, &cache_error)) {
          return fail(cache_error.empty() ? "cannot prepare Core ML cache staging directory" : cache_error);
        }
        const auto compile_start = Clock::now();
        ++compile_calls;
        std::string compile_error;
        const bool compiled = compile_package_into([NSString stringWithUTF8String:package_path.c_str()], staging_path,
                                                   &compile_error);
        compile_ms = elapsed_ms(compile_start);
        if (!compiled) {
          discard_coreml_staging(staging_path);
          return fail(compile_error + " (cache entry '" + cache_paths.entry_dir + "')");
        }
        CoreMlCacheManifest manifest;
        if (!build_coreml_cache_manifest(source_fingerprint, cache_config, staging_path, &manifest, &cache_error)) {
          discard_coreml_staging(staging_path);
          return fail("cannot record compiled Core ML cache manifest: " + cache_error);
        }
        if (!publish_coreml_cache_entry(cache_paths, staging_path, manifest, &cache_error)) {
          discard_coreml_staging(staging_path);
          return fail(cache_error.empty() ? "cannot publish compiled Core ML cache entry" : cache_error);
        }
        const auto load_start = Clock::now();
        model = load_model_from_compiled(compiled_ns, configuration, &cached_error);
        load_ms = elapsed_ms(load_start);
        if (model == nil) {
          invalidate_entry();
          return fail("failed to load Core ML function embed_64 from '" + cache_paths.artifact_dir +
                      "' after compiling: " + cached_error);
        }
      }
    }

    }  // end if (!coreai_active)
    if (generated_mode && !load_tokenizer_and_table()) {
      invalidate_entry();
      return fail(backend_error);
    }


    impl.metadata.weight_source_files.clear();
    std::vector<std::string> weight_source_names = {
        std::string(kPackageDirName) + "/Manifest.json",
        std::string(kPackageDirName) + "/Data/com.apple.CoreML/model.mlmodel",
        std::string(kPackageDirName) + "/Data/com.apple.CoreML/weights/weight.bin",
        std::string("embeddings.bf16")};
    if (!gguf_mode) weight_source_names.push_back("tokenizer.json");
    for (const std::string &relative : weight_source_names) {
      const std::string digest = generated_mode ? sha256_file(effective_entry_dir + "/" + relative)
                                                : find_source_sha(relative);
      impl.metadata.weight_source_files.emplace_back(relative, digest);
    }
    if (mlx_mode && (impl.vision_available || impl.audio_available)) {
      std::string media_error;
      if (!gemma_mlx_media_weight_sources(vision_resources, audio_resources, source_fingerprint,
                                          &impl.metadata.weight_source_files, &media_error)) {
        return fail("cannot bind MLX multi-tower media sources into IndexSignature: " + media_error);
      }
    }
    if (gguf_mode && (impl.vision_available || impl.audio_available)) {
      std::string media_error;
      if (!gemma_companion_media_weight_sources(vision_resources, audio_resources,
                                                &impl.metadata.weight_source_files, &media_error)) {
        return fail("cannot bind GGUF companion media sources into IndexSignature: " + media_error);
      }
    }
    impl.metadata.weight_source_sha256 = compute_weight_source_sha256(impl.metadata.weight_source_files);
    if (generated_mode) {
      std::string report_error;
      if (!read_conversion_report(effective_entry_dir, &impl.info, &report_error)) {
        invalidate_entry();
        return fail(report_error);
      }
      if (w8a8_mode) {
        if (impl.info.weight_precision.empty() || impl.info.activation_precision.empty() ||
            impl.info.weight_quantization.empty() || impl.info.activation_quantization.empty()) {
          invalidate_entry();
          return fail("conversion report for --ane-quant w8a8 is missing weight/activation precision or quantization fields");
        }
        impl.metadata.weight_precision = impl.info.weight_precision;
        impl.metadata.activation_precision = impl.info.activation_precision;
        impl.metadata.weight_quantization = impl.info.weight_quantization;
        impl.metadata.activation_quantization = impl.info.activation_quantization;
        impl.metadata.activation_scope = impl.info.activation_scope;
        impl.metadata.activation_calibration = impl.info.activation_calibration;
        impl.metadata.activation_scale_decomposition = impl.info.activation_scale_decomposition;
      }
    }

    GAEGemmaCoreMlHolder *holder = [[GAEGemmaCoreMlHolder alloc] init];
    ComputePlanInfo plan;
    if (coreai_active) {
      holder.coreaiHandle = coreai_primary.handle;
      coreai_primary.handle = nullptr;
      impl.bucket_handles[primary_bucket.function] = (__bridge_retained void *)holder;
      impl.metadata.compute_units = "coreai-neuralEngine";
      impl.info.cache_compute_units = "coreai-neuralEngine";
      impl.info.cache_profile = kCoreAiProfile;
      impl.info.compiled_model_path = coreai_primary.paths.aimodel_path;
      impl.info.cache_manifest_path = coreai_primary.paths.manifest_path;
      impl.info.conversion_decision = coreai_primary.converter_invoked ? "generated" : "cache-hit";
      plan.program_functions = {primary_bucket.function};
      plan.summary = "coreai persistent cache (preferredComputeUnitKind=neuralEngine, function=main)";
    } else {
      holder.model = model;
      impl.bucket_handles[primary_bucket.function] = (__bridge_retained void *)holder;
      std::string description_error;
      if (!validate_gemma_bucket_description(model.modelDescription, primary_bucket, &description_error)) {
        invalidate_entry();
        return fail(description_error);
      }
      const auto plan_start = Clock::now();
      std::string plan_error;
      const std::string plan_function_name = classic_main_function ? std::string("main") : primary_bucket.function;
      if (!inspect_compute_plan([NSURL fileURLWithPath:compiled_ns], configuration, plan_function_name, &plan,
                                &plan_error)) {
        invalidate_entry();
        return fail(plan_error);
      }
      const double plan_ms = elapsed_ms(plan_start);
      (void)plan_ms;
    }
    // Classic single-function W4A16 packages expose the sole ML Program
    // function under Core ML's required "main" key; map it to the public
    // EmbeddingGemma 2 bucket name for the existing bucket discovery contract.
    if (classic_main_function) plan.program_functions = {primary_bucket.function};
    // T07: discover every supported text length bucket present in the same
    // multi-function package; absent optional buckets are ignored. The
    // compiled artifact/cache entry stays the primary embed_64/64 entry.
    impl.available_text_buckets = gemma_available_text_buckets(plan.program_functions);
    if (w8a8_mode && impl.available_text_buckets.empty() && plan.program_functions.size() == 1 &&
        plan.program_functions.front() == "main") {
      // W8A8 raw conversion emits one classic single-function ML Program
      // (program key main) implementing the embed_64 text bucket contract.
      impl.available_text_buckets = {primary_bucket};
    }
    if (impl.available_text_buckets.empty() ||
        impl.available_text_buckets.front().function != primary_bucket.function) {
      return fail("Core ML package does not expose a supported EmbeddingGemma 2 text length bucket (embed_64 missing)");
    }
    if (impl.info.gguf_mode) {
      impl.available_text_buckets = gemma_gguf_text_buckets();
    }
    std::size_t context_limit = 0;
    std::string context_error;
    if (!resolve_gemma_context_limit(options.ctx_size, impl.available_text_buckets, &context_limit, &context_error)) {
      return fail(context_error);
    }
    impl.context_limit = context_limit;
    impl.allow_truncate = options.allow_truncate;
    impl.metadata.context_length = context_limit;
    impl.metadata.max_context_length = impl.available_text_buckets.back().tokens;
    impl.metadata.allow_truncate = options.allow_truncate;
    impl.metadata.length_buckets.clear();
    for (const GemmaTextBucket &bucket : impl.available_text_buckets) {
      impl.metadata.length_buckets.push_back(
          ModelLengthBucket{bucket.function, bucket.tokens, bucket.slots, gemma_schedule_name(bucket.kind)});
    }
    impl.info.context_limit = context_limit;
    impl.info.max_context_length = impl.available_text_buckets.back().tokens;
    impl.info.allow_truncate = options.allow_truncate;
    impl.info.text_buckets = impl.available_text_buckets;
    impl.info.compute_plan_ops = plan.ops;
    impl.info.compute_plan_neural_engine_ops = plan.neural_engine_ops;
    impl.info.compute_plan_neural_engine_weight = plan.neural_engine_weight;
    impl.info.compute_plan_unassigned_ops = plan.unassigned_ops;
    impl.info.compute_plan_unassigned_weight = plan.unassigned_weight;
    impl.info.compute_plan_summary = plan.summary;
    // Keep the primary function/bucket in metadata for backward compatibility;
    // the per-request executed function/bucket is reported in each response.
    impl.metadata.function_name = primary_bucket.function;
    impl.metadata.bucket_tokens = primary_bucket.tokens;
    impl.info.function_name = primary_bucket.function;
    impl.info.bucket_tokens = primary_bucket.tokens;
    impl.info.cache_decision = decision;
    impl.info.cache_action = action;
    impl.info.cache_reason = reason;
    impl.info.cache_validate_ms = validate_ms;
    impl.info.cache_compile_ms = compile_ms;
    impl.info.cache_load_ms = load_ms;
    impl.info.cache_total_ms = elapsed_ms(total_start);
    impl.info.cache_compile_calls = compile_calls;
    impl.info.conversion_calls = conversion_calls;
    impl.info.conversion_ms = conversion_ms;
    if (options.verify_cache_entry) {
      std::string verify_reason;
      const CoreMlCacheValidation verified =
          validate_coreml_cache_entry(cache_paths, source_fingerprint, cache_config, &verify_reason);
      if (verified != CoreMlCacheValidation::kHit) {
        invalidate_entry();
        return fail("prepared Core ML cache entry failed post-preparation integrity verification: " +
                    verify_reason);
      }
      impl.info.pack_verified = true;
      impl.info.pack_validation_reason = verify_reason;
    }
    if (options.prepare_gguf_text_buckets && impl.info.gguf_mode) {
      const auto end = std::find_if(impl.available_text_buckets.begin(), impl.available_text_buckets.end(),
                                    [context_limit](const GemmaTextBucket &bucket) {
                                      return bucket.tokens >= context_limit;
                                    });
      // The primary graph is already loaded. Keep the remaining graphs alive
      // so serving does not depend on the system continuing to retain its cache.
      const auto additional = std::distance(impl.available_text_buckets.begin(), end);
      for (std::ptrdiff_t step = 1; step <= additional; ++step) {
        if (shutdown_requested()) return fail("GGUF text preparation interrupted");
        const GemmaTextBucket &bucket = impl.available_text_buckets[step];
        std::fprintf(stderr, "%s: gemma gguf text preparation: bucket_tokens=%zu step=%td/%td\n",
                     "ghost-ane-embed", bucket.tokens, step, additional);
        std::string bucket_error;
        if (!load_gemma_bucket_handle(impl, bucket, &bucket_error, true)) {
          return fail("cannot prepare GGUF text function " + bucket.function + ": " + bucket_error);
        }
      }
      if (shutdown_requested()) return fail("GGUF text preparation interrupted");
    }
    impl.sync_modality_towers();
    if (impl.metrics != nullptr) {
      impl.metrics->set_modality_tower("text", "loaded", true);
      impl.metrics->set_modality_tower("vision", impl.vision_available ? "unloaded" : "unavailable",
                                       impl.vision_available);
      impl.metrics->set_modality_tower("audio", impl.audio_available ? "unloaded" : "unavailable",
                                       impl.audio_available);
    }
    if (options.preload_all) {
      std::string preload_error;
      if (!engine->preload_all_towers(&preload_error)) return fail(preload_error);
    }
    if (impl.idle) {
      impl.idle->note_loaded(ModalityIdleController::Resource::kVision,
                             impl.vision_available && impl.vision &&
                                 (impl.vision->loaded() || impl.vision->video_loaded()));
      impl.idle->note_loaded(ModalityIdleController::Resource::kAudio,
                             impl.audio_available && impl.audio && impl.audio->loaded());
      bool text_bucket_loaded = false;
      {
        std::lock_guard<std::mutex> bucket_lock(impl.bucket_mutex);
        const auto existing = impl.bucket_handles.find("embed_512");
        text_bucket_loaded = existing != impl.bucket_handles.end() && existing->second != nullptr;
      }
      impl.idle->note_loaded(ModalityIdleController::Resource::kMultimodalText, text_bucket_loaded);
      if (impl.idle->enabled()) {
        impl.idle->start();
        std::fprintf(stderr,
                     "%s: modality idle unload: timeout_seconds=%d enabled=yes default=disabled "
                     "towers=[vision,audio] shared_text_bucket=embed_512 text_trunk=always-online\n",
                     "ghost-ane-embed", static_cast<int>(impl.idle->timeout().count() / 1000));
      }
    }
    return engine;
  }
}

bool GemmaEmbeddingEngine::preload_all_towers(std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    return false;
  };
  if (impl_->vision_available && impl_->vision != nullptr) {
    std::string vision_error;
    if (!impl_->vision->preload(&vision_error)) {
      impl_->sync_modality_towers();
      return fail("cannot preload vision tower: " + vision_error);
    }
  }
  if (impl_->audio_available && impl_->audio != nullptr) {
    std::string audio_error;
    if (!impl_->audio->preload(&audio_error)) {
      impl_->sync_modality_towers();
      return fail("cannot preload audio tower: " + audio_error);
    }
  }
  if (impl_->vision_available || impl_->audio_available) {
    std::string bucket_error;
    if (!impl_->ensure_embed512_loaded(true, &bucket_error)) {
      impl_->sync_modality_towers();
      return fail("cannot preload multimodal text bucket: " + bucket_error);
    }
  }
  impl_->sync_modality_towers();
  return true;
}

const std::string &GemmaEmbeddingEngine::model_name() const { return impl_->metadata.model; }
const ModelMetadata &GemmaEmbeddingEngine::metadata() const { return impl_->metadata; }
ModelMetadata GemmaEmbeddingEngine::metadata_copy() const {
  std::lock_guard<std::mutex> lock(impl_->state_mutex);
  return impl_->metadata;
}

const GemmaTokenizer *GemmaEmbeddingEngine::tokenizer() const { return impl_->tokenizer.get(); }
const GemmaEmbeddingInfo &GemmaEmbeddingEngine::info() const { return impl_->info; }
const std::string &GemmaEmbeddingEngine::compute_plan_summary() const { return impl_->info.compute_plan_summary; }

// Runs one text sequence through a single selected EmbeddingGemma 2 text
// function. `token_ids` are the evaluated sequence rows (already truncated if
// explicit truncation was requested); every other row up to bucket.tokens is
// masked out. Handles each known multi-function package contract:
//   packed square: inputs_embeds + global_bias + local_bias + pool [K,S]
//   packed window: inputs_embeds + global_bias + band_bias + pool [K,S]
//   long window:   inputs_embeds + band_bias + key_bias + pool [1,S] (2^-10)
EmbedResultKind run_coreai_bucket_rows(void *coreai_handle,
                                       const GemmaTextBucket &bucket,
                                       const std::vector<__fp16> &inputs_embeds,
                                       std::size_t row_count,
                                       bool self_diag_allowed,
                                       std::vector<float> *out_values,
                                       std::string *error) {
  const std::size_t S = bucket.tokens;
  const std::size_t K = bucket.slots;
  const std::size_t n = row_count;
  const int64_t Si = static_cast<int64_t>(S);
  const int64_t Ki = static_cast<int64_t>(K);
  std::vector<__fp16> pool(K * S, static_cast<__fp16>(0.0f));
  const float pool_weight = bucket.kind == GemmaBucketKind::kLongWindow
                                ? (1.0f / 1024.0f)
                                : (1.0f / static_cast<float>(n));
  for (std::size_t j = 0; j < n; ++j) pool[j] = static_cast<__fp16>(pool_weight);

  std::vector<__fp16> global_bias;
  std::vector<__fp16> local_bias;
  std::vector<__fp16> band_bias;
  std::vector<__fp16> key_bias;
  auto fill_square = [&](std::vector<__fp16> &buf, bool local) {
    buf.assign(S * S, static_cast<__fp16>(-10000.0f));
    for (std::size_t i = 0; i < S; ++i) {
      for (std::size_t j = 0; j < S; ++j) {
        bool allow = i < n && j < n;
        if (allow && local) {
          const long long diff = static_cast<long long>(i) - static_cast<long long>(j);
          allow = (diff < 0 ? -diff : diff) <= 512;
        }
        if (self_diag_allowed && i == j) allow = true;
        if (allow) buf[i * S + j] = static_cast<__fp16>(0.0f);
      }
    }
  };
  auto fill_band = [&](std::vector<__fp16> &buf) {
    buf.assign(S * 1536, static_cast<__fp16>(-10000.0f));
    for (std::size_t r = 0; r < S; ++r) {
      const long long block_base = (static_cast<long long>(r) / 512) * 512 - 512;
      for (std::size_t c = 0; c < 1536; ++c) {
        const long long k = block_base + static_cast<long long>(c);
        bool allow = false;
        if (k >= 0 && static_cast<std::size_t>(k) < S) {
          if (r < n && static_cast<std::size_t>(k) < n) {
            const long long diff = static_cast<long long>(r) - k;
            allow = (diff < 0 ? -diff : diff) <= 512;
          }
          if (self_diag_allowed && k == static_cast<long long>(r)) allow = true;
        }
        if (allow) buf[r * 1536 + c] = static_cast<__fp16>(0.0f);
      }
    }
  };

  GhostaneCoreAiTensorInput inputs[4] = {};
  inputs[0] = {"inputs_embeds", 3, {1, Si, static_cast<int64_t>(kHiddenSize), 0},
               reinterpret_cast<const uint16_t *>(inputs_embeds.data()), inputs_embeds.size()};
  if (bucket.kind == GemmaBucketKind::kPackedSquare) {
    fill_square(global_bias, false);
    fill_square(local_bias, true);
    inputs[1] = {"global_bias", 4, {1, 1, Si, Si},
                 reinterpret_cast<const uint16_t *>(global_bias.data()), global_bias.size()};
    inputs[2] = {"local_bias", 4, {1, 1, Si, Si},
                 reinterpret_cast<const uint16_t *>(local_bias.data()), local_bias.size()};
    inputs[3] = {"pool", 2, {Ki, Si, 0, 0},
                 reinterpret_cast<const uint16_t *>(pool.data()), pool.size()};
  } else if (bucket.kind == GemmaBucketKind::kPackedWindow) {
    fill_square(global_bias, false);
    fill_band(band_bias);
    inputs[1] = {"global_bias", 4, {1, 1, Si, Si},
                 reinterpret_cast<const uint16_t *>(global_bias.data()), global_bias.size()};
    inputs[2] = {"band_bias", 4, {1, 1, Si, 1536},
                 reinterpret_cast<const uint16_t *>(band_bias.data()), band_bias.size()};
    inputs[3] = {"pool", 2, {Ki, Si, 0, 0},
                 reinterpret_cast<const uint16_t *>(pool.data()), pool.size()};
  } else {
    fill_band(band_bias);
    key_bias.assign(S, static_cast<__fp16>(-10000.0f));
    for (std::size_t j = 0; j < n; ++j) key_bias[j] = static_cast<__fp16>(0.0f);
    inputs[1] = {"band_bias", 4, {1, 1, Si, 1536},
                 reinterpret_cast<const uint16_t *>(band_bias.data()), band_bias.size()};
    inputs[2] = {"key_bias", 4, {1, 1, 1, Si},
                 reinterpret_cast<const uint16_t *>(key_bias.data()), key_bias.size()};
    inputs[3] = {"pool", 2, {1, Si, 0, 0},
                 reinterpret_cast<const uint16_t *>(pool.data()), pool.size()};
  }

  std::vector<float> values(kEmbeddingDim, 0.0f);
  char err_buf[512] = {};
  const int32_t rc = ghostane_coreai_run_f16_to_f32(
      coreai_handle, inputs, 4, "embedding", K * kEmbeddingDim,
      values.data(), kEmbeddingDim, err_buf, static_cast<int32_t>(sizeof(err_buf)));
  if (rc != GHOSTANE_COREAI_OK) {
    if (error) *error = "Core AI " + bucket.function + " prediction failed: " +
                        (err_buf[0] ? std::string(err_buf) : "unknown error");
    return EmbedResultKind::kInternalError;
  }
  double norm_squared = 0.0;
  for (const float value : values) {
    if (!std::isfinite(value)) {
      if (error) *error = "Core AI " + bucket.function + " returned a non-finite embedding value";
      return EmbedResultKind::kInternalError;
    }
    norm_squared += static_cast<double>(value) * static_cast<double>(value);
  }
  const double norm = std::sqrt(norm_squared);
  if (!(norm >= 0.9 && norm <= 1.1)) {
    if (error) {
      char buffer[128];
      std::snprintf(buffer, sizeof(buffer), "Core AI %s output is not L2-normalized (norm %.6f)",
                    bucket.function.c_str(), norm);
      *error = buffer;
    }
    return EmbedResultKind::kInternalError;
  }
  if (out_values) *out_values = std::move(values);
  return EmbedResultKind::kOk;
}
template <typename ImplT>
EmbedResultKind run_gemma_text_bucket(ImplT &impl, const GemmaTextBucket &bucket,
                                     const std::vector<int64_t> &token_ids,
                                     EmbeddingVector *out, std::string *error) {
  if (bucket.tokens == 0 || bucket.slots == 0 || token_ids.empty() || token_ids.size() > bucket.tokens) {
    if (error) *error = "internal bucket plan mismatch for " + bucket.function;
    return EmbedResultKind::kInternalError;
  }
  @autoreleasepool {
    GAEGemmaCoreMlHolder *holder = load_gemma_bucket_handle(impl, bucket, error);
    if (holder == nullptr) return EmbedResultKind::kInternalError;
    // The shared multimodal bucket may have been lazily reloaded by this text
    // request after an idle release; keep the idle controller's residency view
    // truthful so it can be released again on a later idle window.
    if (bucket.function == "embed_512" && impl.idle) {
      impl.idle->note_loaded(ModalityIdleController::Resource::kMultimodalText, true);
    }
    if (holder.coreaiHandle != nullptr) {
      const std::size_t S = bucket.tokens;
      const std::size_t n = token_ids.size();
      const std::uint16_t *table = impl.embedding_table;
      const float scale = std::sqrt(static_cast<float>(kHiddenSize));
      std::vector<__fp16> embeds(S * kHiddenSize, static_cast<__fp16>(0.0f));
      for (std::size_t row = 0; row < n; ++row) {
        const std::uint16_t *source = table + static_cast<std::size_t>(token_ids[row]) * kHiddenSize;
        for (std::size_t k = 0; k < kHiddenSize; ++k) {
          embeds[row * kHiddenSize + k] = static_cast<__fp16>(bf16_to_float(source[k]) * scale);
        }
      }
      std::vector<float> values;
      const EmbedResultKind rk = run_coreai_bucket_rows(holder.coreaiHandle, bucket, embeds, n, false, &values, error);
      if (rk != EmbedResultKind::kOk) return rk;
      out->values = std::move(values);
      out->token_count = n;
      out->function_name = bucket.function;
      out->bucket_tokens = bucket.tokens;
      return EmbedResultKind::kOk;
    }
    MLModel *model = holder.model;
    if (model == nil) {
      if (error) *error = "Core ML function " + bucket.function + " is no longer available";
      return EmbedResultKind::kInternalError;
    }
    const std::size_t S = bucket.tokens;
    const std::size_t K = bucket.slots;
    const std::size_t n = token_ids.size();
    const NSInteger Si = static_cast<NSInteger>(S);
    const NSInteger Ki = static_cast<NSInteger>(K);
    NSError *alloc_error = nil;
    MLMultiArray *inputs = [[MLMultiArray alloc] initWithShape:@[@1, @(Si), @(static_cast<NSInteger>(kHiddenSize))]
                                                    dataType:MLMultiArrayDataTypeFloat16
                                                       error:&alloc_error];
    MLMultiArray *pool = [[MLMultiArray alloc] initWithShape:@[@(Ki), @(Si)]
                                             dataType:MLMultiArrayDataTypeFloat16
                                                error:&alloc_error];
    MLMultiArray *global_bias = nil;
    MLMultiArray *local_bias = nil;
    MLMultiArray *band_bias = nil;
    MLMultiArray *key_bias = nil;
    if (bucket.kind == GemmaBucketKind::kPackedSquare || bucket.kind == GemmaBucketKind::kPackedWindow) {
      global_bias = [[MLMultiArray alloc] initWithShape:@[@1, @1, @(Si), @(Si)]
                                              dataType:MLMultiArrayDataTypeFloat16
                                                 error:&alloc_error];
    }
    if (bucket.kind == GemmaBucketKind::kPackedSquare) {
      local_bias = [[MLMultiArray alloc] initWithShape:@[@1, @1, @(Si), @(Si)]
                                             dataType:MLMultiArrayDataTypeFloat16
                                                error:&alloc_error];
    } else if (bucket.kind == GemmaBucketKind::kPackedWindow) {
      band_bias = [[MLMultiArray alloc] initWithShape:@[@1, @1, @(Si), @1536]
                                            dataType:MLMultiArrayDataTypeFloat16
                                               error:&alloc_error];
    } else {
      band_bias = [[MLMultiArray alloc] initWithShape:@[@1, @1, @(Si), @1536]
                                            dataType:MLMultiArrayDataTypeFloat16
                                               error:&alloc_error];
      key_bias = [[MLMultiArray alloc] initWithShape:@[@1, @1, @1, @(Si)]
                                           dataType:MLMultiArrayDataTypeFloat16
                                              error:&alloc_error];
    }
    if (inputs == nil || pool == nil || (bucket.kind != GemmaBucketKind::kLongWindow && global_bias == nil) ||
        (bucket.kind == GemmaBucketKind::kPackedSquare && local_bias == nil) ||
        (bucket.kind != GemmaBucketKind::kPackedSquare && band_bias == nil) ||
        (bucket.kind == GemmaBucketKind::kLongWindow && key_bias == nil)) {
      if (error) *error = "cannot allocate Core ML input arrays for " + bucket.function + ": " + ns_error(alloc_error);
      return EmbedResultKind::kInternalError;
    }

    const std::uint16_t *table = impl.embedding_table;
    const int64_t *ids = token_ids.data();
    const float scale = std::sqrt(static_cast<float>(kHiddenSize));
    [inputs getMutableBytesWithHandler:^(void *mutableBytes, NSInteger size, NSArray<NSNumber *> *strides) {
      (void)size;
      __fp16 *base = static_cast<__fp16 *>(mutableBytes);
      const NSInteger row_stride = strides[1].integerValue;
      const NSInteger col_stride = strides[2].integerValue;
      for (std::size_t row = 0; row < S; ++row) {
        if (row >= n) {
          for (std::size_t k = 0; k < kHiddenSize; ++k) {
            base[static_cast<NSInteger>(row) * row_stride + static_cast<NSInteger>(k) * col_stride] = 0;
          }
          continue;
        }
        const std::uint16_t *source = table + static_cast<std::size_t>(ids[row]) * kHiddenSize;
        for (std::size_t k = 0; k < kHiddenSize; ++k) {
          base[static_cast<NSInteger>(row) * row_stride + static_cast<NSInteger>(k) * col_stride] =
              static_cast<__fp16>(bf16_to_float(source[k]) * scale);
        }
      }
    }];
    auto fill_square_bias = [&](MLMultiArray *array, bool local_window) {
      [array getMutableBytesWithHandler:^(void *mutableBytes, NSInteger size, NSArray<NSNumber *> *strides) {
        (void)size;
        __fp16 *base = static_cast<__fp16 *>(mutableBytes);
        const NSInteger row_stride = strides[2].integerValue;
        const NSInteger col_stride = strides[3].integerValue;
        for (std::size_t i = 0; i < S; ++i) {
          for (std::size_t j = 0; j < S; ++j) {
            bool allowed = i < n && j < n;
            if (allowed && local_window) {
              const long long diff = static_cast<long long>(i) - static_cast<long long>(j);
              const long long distance = diff < 0 ? -diff : diff;
              allowed = distance <= 512;
            }
            base[static_cast<NSInteger>(i) * row_stride + static_cast<NSInteger>(j) * col_stride] =
                static_cast<__fp16>(allowed ? 0.0f : -10000.0f);
          }
        }
      }];
    };
    if (global_bias != nil) fill_square_bias(global_bias, false);
    if (local_bias != nil) fill_square_bias(local_bias, true);
    if (band_bias != nil) {
      [band_bias getMutableBytesWithHandler:^(void *mutableBytes, NSInteger size, NSArray<NSNumber *> *strides) {
        (void)size;
        __fp16 *base = static_cast<__fp16 *>(mutableBytes);
        const NSInteger row_stride = strides[2].integerValue;
        const NSInteger col_stride = strides[3].integerValue;
        for (std::size_t r = 0; r < S; ++r) {
          const long long block_base = (static_cast<long long>(r) / 512) * 512 - 512;
          for (std::size_t c = 0; c < 1536; ++c) {
            const long long key_row = block_base + static_cast<long long>(c);
            bool allowed = r < n && key_row >= 0 && static_cast<std::size_t>(key_row) < n;
            if (allowed) {
              const long long diff = static_cast<long long>(r) - key_row;
              const long long distance = diff < 0 ? -diff : diff;
              allowed = distance <= 512 || key_row == static_cast<long long>(r);
            }
            base[static_cast<NSInteger>(r) * row_stride + static_cast<NSInteger>(c) * col_stride] =
                static_cast<__fp16>(allowed ? 0.0f : -10000.0f);
          }
        }
      }];
    }
    if (key_bias != nil) {
      [key_bias getMutableBytesWithHandler:^(void *mutableBytes, NSInteger size, NSArray<NSNumber *> *strides) {
        (void)size;
        __fp16 *base = static_cast<__fp16 *>(mutableBytes);
        const NSInteger stride = strides[3].integerValue;
        for (std::size_t j = 0; j < S; ++j) {
          base[static_cast<NSInteger>(j) * stride] = static_cast<__fp16>(j < n ? 0.0f : -10000.0f);
        }
      }];
    }
    [pool getMutableBytesWithHandler:^(void *mutableBytes, NSInteger size, NSArray<NSNumber *> *strides) {
      (void)size;
      __fp16 *base = static_cast<__fp16 *>(mutableBytes);
      const NSInteger row_stride = strides[0].integerValue;
      const NSInteger col_stride = strides[1].integerValue;
      // Long-window functions require 2^-10 on valid rows (1/n underflows fp16
      // in the in-graph pooling at large n; the scale cancels in normalization).
      const float weight = bucket.kind == GemmaBucketKind::kLongWindow ? (1.0f / 1024.0f)
                                                                         : (1.0f / static_cast<float>(n));
      for (std::size_t slot = 0; slot < K; ++slot) {
        for (std::size_t j = 0; j < S; ++j) {
          base[static_cast<NSInteger>(slot) * row_stride + static_cast<NSInteger>(j) * col_stride] =
              static_cast<__fp16>((slot == 0 && j < n) ? weight : 0.0f);
        }
      }
    }];

    NSMutableDictionary<NSString *, id> *features = [NSMutableDictionary dictionary];
    features[@"inputs_embeds"] = inputs;
    features[@"pool"] = pool;
    if (global_bias != nil) features[@"global_bias"] = global_bias;
    if (local_bias != nil) features[@"local_bias"] = local_bias;
    if (band_bias != nil) features[@"band_bias"] = band_bias;
    if (key_bias != nil) features[@"key_bias"] = key_bias;
    NSError *provider_error = nil;
    MLDictionaryFeatureProvider *provider = [[MLDictionaryFeatureProvider alloc] initWithDictionary:features
                                                                                              error:&provider_error];
    if (provider == nil) {
      if (error) *error = "cannot build Core ML " + bucket.function + " input provider: " + ns_error(provider_error);
      return EmbedResultKind::kInternalError;
    }
    NSError *prediction_error = nil;
    id<MLFeatureProvider> output = [model predictionFromFeatures:provider error:&prediction_error];
    if (output == nil) {
      if (error) *error = "Core ML " + bucket.function + " prediction failed: " + ns_error(prediction_error);
      return EmbedResultKind::kInternalError;
    }
    MLFeatureValue *feature_value = [output featureValueForName:@"embedding"];
    MLMultiArray *embedding = feature_value.multiArrayValue;
    if (embedding == nil || embedding.dataType != MLMultiArrayDataTypeFloat32 || embedding.shape.count != 2 ||
        embedding.strides.count < 2 || embedding.shape[0].integerValue != Ki ||
        embedding.shape[1].integerValue != static_cast<NSInteger>(kEmbeddingDim)) {
      if (error) *error = "Core ML " + bucket.function + " returned an unexpected embedding feature";
      return EmbedResultKind::kInternalError;
    }
    const NSInteger col_stride = embedding.strides[1].integerValue;
    std::vector<float> values(kEmbeddingDim, 0.0f);
    float *value_sink = values.data();
    [embedding getBytesWithHandler:^(const void *bytes, NSInteger size) {
      (void)size;
      const float *base = static_cast<const float *>(bytes);
      for (std::size_t k = 0; k < kEmbeddingDim; ++k) value_sink[k] = base[k * col_stride];
    }];
    double norm_squared = 0.0;
    for (const float value : values) {
      if (!std::isfinite(value)) {
        if (error) *error = "Core ML " + bucket.function + " returned a non-finite embedding value";
        return EmbedResultKind::kInternalError;
      }
      norm_squared += static_cast<double>(value) * static_cast<double>(value);
    }
    const double norm = std::sqrt(norm_squared);
    if (!(norm >= 0.9 && norm <= 1.1)) {
      if (error) {
        char buffer[96];
        std::snprintf(buffer, sizeof(buffer), "%.6f", norm);
        *error = std::string("Core ML ") + bucket.function + " output is not L2-normalized (norm " + buffer + ")";
      }
      return EmbedResultKind::kInternalError;
    }
    out->values = std::move(values);
    out->token_count = n;
    out->function_name = bucket.function;
    out->bucket_tokens = bucket.tokens;
    return EmbedResultKind::kOk;
  }
}

EmbedResultKind GemmaEmbeddingEngine::embed_raw_text(const std::string &text, EmbeddingVector *out,
                                                     std::string *error) const {
  if (impl_ == nullptr || impl_->tokenizer == nullptr || !impl_->has_loaded_buckets() ||
      impl_->embedding_table == nullptr) {
    if (error) *error = "embedding engine is not loaded";
    return EmbedResultKind::kInternalError;
  }
  TokenizeOptions tokenize_options;
  tokenize_options.add_special = true;
  tokenize_options.parse_special = true;
  const std::vector<int64_t> token_ids = impl_->tokenizer->encode(text, tokenize_options);
  if (token_ids.empty()) {
    if (error) *error = "tokenizer produced no tokens for the input";
    return EmbedResultKind::kRejected;
  }
  for (const int64_t id : token_ids) {
    if (id < 0 || static_cast<std::uint64_t>(id) >= kVocabularySize) {
      if (error) *error = "tokenizer produced an out-of-vocabulary token id";
      return EmbedResultKind::kInternalError;
    }
  }
  const GemmaTextRunPlan plan = plan_gemma_text_run(impl_->available_text_buckets, impl_->context_limit,
                                                    impl_->allow_truncate, token_ids.size());
  if (!plan.ok) {
    if (error) *error = plan.error;
    return EmbedResultKind::kRejected;
  }
  std::vector<int64_t> evaluated_ids =
      plan.truncated ? truncate_gemma_token_ids(token_ids, plan.evaluated_tokens) : token_ids;
  if (evaluated_ids.empty() || evaluated_ids.size() != plan.evaluated_tokens) {
    if (error) *error = "explicit truncation produced an inconsistent evaluated token sequence";
    return EmbedResultKind::kInternalError;
  }
  // T54d: pure text routed to the shared multimodal embed_512 bucket uses the
  // same Core ML handle the idle controller may release. Take the media lease
  // so an idle release can never unload/replace that handle while this request
  // is in flight; short text (embed_64/long buckets) stays on the always-online
  // trunk and does not take the media lease.
  std::optional<ModalityIdleController::Lease> text_shared_bucket_lease;
  if (plan.bucket.function == "embed_512" && impl_->idle) {
    text_shared_bucket_lease.emplace(impl_->idle->lock_media());
  }
  EmbeddingVector result;
  const EmbedResultKind kind = run_gemma_text_bucket(*impl_, plan.bucket, evaluated_ids, &result, error);
  if (kind != EmbedResultKind::kOk) return kind;
  result.original_token_count = plan.original_tokens;
  result.truncated = plan.truncated;
  *out = std::move(result);
  return kind;
}

EmbedResultKind GemmaEmbeddingEngine::embed_text(const TextRequest &request, EmbeddingVector *out,
                                              std::string *error) const {
  // T05a: route raw/query/document and official prompt_name values to the exact
  // official EmbeddingGemma 2 task template, never stacking duplicate templates,
  // then reuse the existing raw-text tokenization/Core ML path unchanged.
  GemmaPromptResult prompt;
  std::string routing_error;
  if (!apply_gemma_task_prompt(request.text, request.input_type, request.prompt_name, &prompt, &routing_error)) {
    if (error != nullptr) *error = routing_error;
    return EmbedResultKind::kRejected;
  }
  return embed_raw_text(prompt.effective_text, out, error);
}
EmbedResultKind GemmaEmbeddingEngine::embed_multimodal(const MultimodalRequest &request, EmbeddingVector *out,
                                                       std::string *error) const {
  if (request.images.size() > 1 && request.audio.empty() && request.video.empty() && request.media.empty()) {
    return embed_images(request, out, error);
  }
  if (impl_ == nullptr || impl_->tokenizer == nullptr || impl_->embedding_table == nullptr) {
    if (error) *error = "embedding engine is not loaded";
    return EmbedResultKind::kInternalError;
  }
  using Clock = std::chrono::steady_clock;
  auto elapsed_ms = [](Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  };
  struct MediaWork {
    GemmaMediaKind kind = GemmaMediaKind::kImage;  // context geometry kind
    MultimodalMediaKind request_kind = MultimodalMediaKind::kImage;
    std::string source;
    int blocks = 1;
    int soft_per_block = 0;
    std::vector<float> soft_tokens;  // blocks * soft_per_block rows of kHiddenSize
    VideoMetadata video_metadata;
    std::vector<int> frame_indices;
    double decode_ms = 0.0;
    double preprocess_ms = 0.0;
    double vision_ms = 0.0;
  };
  std::vector<MediaWork> media;
  auto add_media = [&](MultimodalMediaKind kind, const std::string &source) {
    MediaWork work;
    work.request_kind = kind;
    work.source = source;
    switch (kind) {
      case MultimodalMediaKind::kImage:
        work.kind = GemmaMediaKind::kImage;
        break;
      case MultimodalMediaKind::kAudio:
      case MultimodalMediaKind::kAudioInVideo:
        work.kind = GemmaMediaKind::kAudio;
        break;
      case MultimodalMediaKind::kVideo:
        work.kind = GemmaMediaKind::kVideo;
        break;
    }
    media.push_back(std::move(work));
  };
  if (!request.media.empty()) {
    for (const MultimodalMediaItem &item : request.media) add_media(item.kind, item.source);
  } else {
    // Backward-compatible direct fields for callers that predate request.media.
    if (!request.audio.empty()) add_media(MultimodalMediaKind::kAudio, request.audio);
    if (!request.images.empty()) {
      for (const std::string &img : request.images) add_media(MultimodalMediaKind::kImage, img);
    } else if (!request.image.empty()) {
      add_media(MultimodalMediaKind::kImage, request.image);
    }
    if (!request.video.empty()) add_media(MultimodalMediaKind::kVideo, request.video);
  }
  std::optional<ModalityIdleController::Lease> media_lease;
  if (impl_->idle) media_lease.emplace(impl_->idle->lock_media());
  if (media.empty()) {
    if (error) *error = "multimodal request contains no media input";
    return EmbedResultKind::kRejected;
  }

  // T38: capability checks for every requested media run before any decode or
  // tower work, so a sample that needs a missing tower fails as 501 without
  // partially loading or encoding the available ones.
  bool need_vision = false;
  bool need_audio = false;
  bool has_video_media = false;
  for (const MediaWork &work : media) {
    if (work.kind == GemmaMediaKind::kImage) {
      need_vision = true;
    } else if (work.kind == GemmaMediaKind::kAudio) {
      need_audio = true;
    } else {
      need_vision = true;
      has_video_media = true;
    }
  }
  if (need_vision && (!impl_->vision_available || impl_->vision == nullptr)) {
    if (error) {
      if (has_video_media) {
        *error = "video input is not available: this model instance has no vision resources (EmbeddingGemma2Vision.mlpackage "
                 "with vision_140 and position_embeddings.f16). Start with -m <model-dir> containing the vision pack or "
                 "pass -mm/--mmproj <path>; text-only requests remain fully available";
      } else {
        *error = "image input is not available: this model instance has no vision resources (EmbeddingGemma2Vision.mlpackage "
                 "and position_embeddings.f16). Start with -m <model-dir> containing the vision pack or pass -mm/--mmproj "
                 "<path>; text-only requests remain fully available";
      }
    }
    return EmbedResultKind::kNotImplemented;
  }
  if (need_audio && (!impl_->audio_available || impl_->audio == nullptr)) {
    if (error) {
      *error = "audio input is not available: this model instance has no audio resources ("
               "EmbeddingGemma2Audio.mlpackage or convertible official audio_tower/embed_audio weights). Start with "
               "-m <model-dir> containing the audio pack, pass -mm/--mmproj <audio-package-dir>, or use raw official "
               "safetensors; text and image requests remain available where supported";
    }
    return EmbedResultKind::kNotImplemented;
  }

  // Tokenize the canonical shared prompt first so malformed placeholder/media
  // pairs are rejected before any costly tower inference.
  TokenizeOptions tokenize_options;
  tokenize_options.add_special = true;
  tokenize_options.parse_special = true;
  const std::vector<int64_t> token_ids = impl_->tokenizer->encode(request.text, tokenize_options);
  if (token_ids.empty()) {
    if (error) *error = "tokenizer produced no tokens for the multimodal prompt";
    return EmbedResultKind::kRejected;
  }
  for (const int64_t id : token_ids) {

    if (id < 0 || static_cast<std::uint64_t>(id) >= kVocabularySize) {
      if (error) *error = "tokenizer produced an out-of-vocabulary token id";
      return EmbedResultKind::kRejected;
    }
  }
  bool present_kind[3] = {false, false, false};
  for (const MediaWork &work : media) present_kind[static_cast<std::size_t>(work.kind)] = true;
  const GemmaMediaKind all_kinds[] = {GemmaMediaKind::kImage, GemmaMediaKind::kAudio, GemmaMediaKind::kVideo};
  for (const GemmaMediaKind kind : all_kinds) {
    const int64_t marker = gemma_media_placeholder_token_id(kind);
    int found = 0;
    for (const int64_t id : token_ids) {
      if (id == marker) ++found;
    }
    const bool expected = present_kind[static_cast<std::size_t>(kind)];
    const std::string marker_text = gemma_media_placeholder_text(kind);
    const std::string kind_name = gemma_media_kind_name(kind);
    if (expected && found != 1) {
      if (error) {
        *error = "multimodal prompt must contain exactly one " + marker_text + " placeholder for the provided " +
                 kind_name + " input (found " + std::to_string(found) + ")";
      }
      return EmbedResultKind::kRejected;
    }
    if (!expected && found != 0) {
      if (error) {
        *error = "multimodal prompt contains " + marker_text + " placeholder but no " + kind_name +
                 " input was provided";
      }
      return EmbedResultKind::kRejected;
    }
  }

  // Encode every media item into its soft-token rows. Image/audio contribute
  // one block; video contributes one block per sampled frame.
  const int64_t kAudioBucketTokens = 512;
  for (MediaWork &work : media) {
    if (work.kind == GemmaMediaKind::kImage) {
      DecodedImage decoded;
      std::string decode_error;
      if (!decode_image_source(work.source, &decoded, &decode_error)) {
        if (error) *error = "image input rejected: " + decode_error;
        return EmbedResultKind::kRejected;
      }
      std::vector<float> tokens;
      int soft_tokens = 0;
      std::string vision_error;
      const bool vision_ok = impl_->vision->encode_image(decoded, &tokens, &soft_tokens, &vision_error);
      if (impl_->idle) impl_->idle->note_loaded(ModalityIdleController::Resource::kVision, impl_->vision->loaded());
      impl_->sync_modality_towers();
      if (!vision_ok) {
        if (error) *error = "vision tower failed: " + vision_error;
        return EmbedResultKind::kInternalError;
      }
      if (soft_tokens <= 0 || tokens.size() != static_cast<std::size_t>(soft_tokens) * kHiddenSize) {
        if (error) *error = "tower returned an inconsistent image token count";
        return EmbedResultKind::kInternalError;
      }
      work.blocks = 1;
      work.soft_per_block = soft_tokens;
      work.soft_tokens = std::move(tokens);
    } else if (work.kind == GemmaMediaKind::kAudio) {
      DecodedAudio decoded;
      std::string decode_error;
      const bool from_video = work.request_kind == MultimodalMediaKind::kAudioInVideo;
      const bool decoded_ok = from_video ? decode_video_audio_source(work.source, &decoded, &decode_error)
                                         : decode_audio_source(work.source, &decoded, &decode_error);
      if (!decoded_ok) {
        if (error) *error = std::string(from_video ? "video audio track rejected: " : "audio input rejected: ") + decode_error;
        return EmbedResultKind::kRejected;
      }
      GemmaAudioFeatures features;
      std::string feature_error;
      if (!compute_gemma_audio_features(decoded, kAudioBucketTokens, &features, &feature_error)) {
        if (error) *error = std::string(from_video ? "video audio track rejected: " : "audio input rejected: ") + feature_error;
        return EmbedResultKind::kRejected;
      }
      std::vector<float> tokens;
      int soft_tokens = 0;
      std::string audio_error;
      const bool audio_ok = impl_->audio->encode_audio(features, &tokens, &soft_tokens, &audio_error);
      if (impl_->idle) impl_->idle->note_loaded(ModalityIdleController::Resource::kAudio, impl_->audio->loaded());
      impl_->sync_modality_towers();
      if (!audio_ok) {
        if (error) *error = "audio tower failed: " + audio_error;
        return EmbedResultKind::kInternalError;
      }
      if (soft_tokens <= 0 || tokens.size() != static_cast<std::size_t>(soft_tokens) * kHiddenSize) {
        if (error) *error = "tower returned an inconsistent audio token count";
        return EmbedResultKind::kInternalError;
      }
      impl_->info.audio_last_valid_tokens = soft_tokens;
      const GemmaAudioInfo &ainfo = impl_->audio->info();
      impl_->info.audio_state = ainfo.loaded ? "loaded" : "unloaded";
      work.blocks = 1;
      work.soft_per_block = soft_tokens;
      work.soft_tokens = std::move(tokens);
    } else {
      const auto decode_start = Clock::now();
      DecodedVideo video;
      std::string decode_error;
      if (!decode_video_source(work.source, &video, &decode_error)) {
        if (error) *error = "video input rejected: " + decode_error;
        return EmbedResultKind::kRejected;
      }
      work.decode_ms = elapsed_ms(decode_start);
      if (video.frames.empty() || video.frame_indices.size() != video.frames.size()) {
        if (error) *error = "video decoder returned an inconsistent frame list";
        return EmbedResultKind::kInternalError;
      }
      const DecodedImage &first_frame = video.frames.front();
      for (const DecodedImage &frame : video.frames) {
        if (frame.width != first_frame.width || frame.height != first_frame.height) {
          if (error) *error = "video decoder returned frames with inconsistent dimensions";
          return EmbedResultKind::kInternalError;
        }
      }
      int target_w = 0;
      int target_h = 0;
      std::string size_error;
      if (!gemma_vision_target_size_for_budget(first_frame.width, first_frame.height, kGemmaVisionVideoMaxSoftTokens,
                                               &target_w, &target_h, &size_error)) {
        if (error) *error = "video input rejected: " + size_error;
        return EmbedResultKind::kRejected;
      }
      const int cols = target_w / kGemmaVisionPatchSize;
      const int rows = target_h / kGemmaVisionPatchSize;
      if (cols % kGemmaVisionPoolingKernelSize != 0 || rows % kGemmaVisionPoolingKernelSize != 0) {
        if (error) *error = "video frame size does not produce a valid vision_140 patch grid";
        return EmbedResultKind::kInternalError;
      }
      const int soft_per_frame = (cols * rows) / (kGemmaVisionPoolingKernelSize * kGemmaVisionPoolingKernelSize);
      if (soft_per_frame <= 0 || soft_per_frame > kGemmaVisionVideoMaxSoftTokens) {
        if (error) *error = "video frame soft token count exceeds the vision_140 budget";
        return EmbedResultKind::kInternalError;
      }
      const std::size_t frames = video.frames.size();
      std::vector<std::vector<float>> frame_tokens(frames);
      std::string vision_error;
      for (std::size_t i = 0; i < frames; ++i) {
        int produced_soft_tokens = 0;
        if (!impl_->vision->encode_video_frame(video.frames[i], &frame_tokens[i], &produced_soft_tokens, &vision_error)) {
          impl_->sync_modality_towers();
          if (error) *error = "vision tower failed: " + vision_error;
          return EmbedResultKind::kInternalError;
        }
        if (produced_soft_tokens != soft_per_frame ||
            frame_tokens[i].size() != static_cast<std::size_t>(soft_per_frame) * kHiddenSize) {
          if (error) *error = "vision tower returned an inconsistent video token count";
          return EmbedResultKind::kInternalError;
        }
      }
      impl_->info.video_last_vision_function = kGemmaVisionVideoFunctionName;
      if (!impl_->vision->video_loaded()) {
        if (error) *error = "vision_140 reported success without marking the video function loaded";
        return EmbedResultKind::kInternalError;
      }
      const GemmaVisionInfo &video_info = impl_->vision->video_info();
      if (impl_->idle) impl_->idle->note_loaded(ModalityIdleController::Resource::kVision, true);
      impl_->info.video_state = "loaded";
      impl_->info.video_last_preprocess_ms = video_info.last_preprocess_ms;
      impl_->info.video_last_vision_ms = video_info.last_vision_ms;
      impl_->info.video_loaded_frames += static_cast<int>(frames);
      work.video_metadata = video.metadata;
      work.frame_indices = video.frame_indices;
      work.preprocess_ms = video_info.last_preprocess_ms;
      work.vision_ms = video_info.last_vision_ms;
      work.blocks = static_cast<int>(frames);
      work.soft_per_block = soft_per_frame;
      work.soft_tokens.reserve(frames * static_cast<std::size_t>(soft_per_frame) * kHiddenSize);
      for (const std::vector<float> &tokens : frame_tokens) {
        work.soft_tokens.insert(work.soft_tokens.end(), tokens.begin(), tokens.end());
      }
    }
  }
  impl_->sync_modality_towers();

  // T38: one shared context budget for every text token, special marker and
  // media soft token. Raw-safetensors auto mode keeps its generated embed_512
  // multimodal bucket reachable while explicit -c is still honoured.
  std::vector<GemmaTextBucket> shared_buckets = impl_->available_text_buckets;
  std::size_t shared_context_limit = impl_->context_limit;
  if (impl_->info.raw_safetensors_mode || impl_->info.gguf_mode || impl_->info.mlx_mode) {
    bool has_512 = false;
    for (const GemmaTextBucket &bucket : shared_buckets) {
      if (bucket.function == "embed_512") has_512 = true;
    }
    if (!has_512) {
      for (const GemmaTextBucket &bucket : gemma_known_text_buckets()) {
        if (bucket.function == "embed_512") shared_buckets.push_back(bucket);
      }
      std::sort(shared_buckets.begin(), shared_buckets.end(),
                [](const GemmaTextBucket &a, const GemmaTextBucket &b) { return a.tokens < b.tokens; });
    }
    if (impl_->configured_ctx_size == 0 && shared_context_limit < 512) shared_context_limit = 512;
  }
  std::vector<GemmaMediaGeometry> geometries;
  geometries.reserve(media.size());
  // Multiple media items of the same kind (e.g. ordered multi-image
  // documents) keep their request order; placeholders expand in that order.
  std::vector<MediaWork *> works_by_kind[3];
  for (MediaWork &work : media) {
    geometries.push_back(GemmaMediaGeometry{work.kind, work.soft_per_block, work.blocks});
    works_by_kind[static_cast<std::size_t>(work.kind)].push_back(&work);
  }
  const GemmaSharedContextPlan plan = plan_gemma_shared_context(
      shared_buckets, shared_context_limit, impl_->allow_truncate, token_ids, geometries);
  if (!plan.ok) {
    if (error) *error = plan.error;
    return EmbedResultKind::kRejected;
  }

  // Assemble evaluated rows in prompt order: ordinary token embeddings are
  // scaled by sqrt(hidden); each protected placeholder expands to its paired
  // begin marker + every media soft token + end marker.
  std::vector<float> rows(plan.evaluated_rows * kHiddenSize, 0.0f);
  const std::uint16_t *table = impl_->embedding_table;
  const float scale = std::sqrt(static_cast<float>(kHiddenSize));
  std::size_t row = 0;
  auto append_scaled_token = [&](int64_t id) {
    const std::uint16_t *source = table + static_cast<std::size_t>(id) * kHiddenSize;
    float *destination = rows.data() + row * kHiddenSize;
    for (std::size_t k = 0; k < kHiddenSize; ++k) destination[k] = bf16_to_float(source[k]) * scale;
    ++row;
  };
  auto append_soft_rows = [&](const float *source, std::size_t count) {
    if (count == 0) return;
    std::memcpy(rows.data() + row * kHiddenSize, source, count * kHiddenSize * sizeof(float));
    row += count;
  };
  std::size_t work_cursor[3] = {0, 0, 0};
  auto next_work = [&](GemmaMediaKind kind) -> MediaWork * {
    const std::size_t index = static_cast<std::size_t>(kind);
    if (work_cursor[index] >= works_by_kind[index].size()) return nullptr;
    return works_by_kind[index][work_cursor[index]++];
  };
  for (const int64_t id : plan.evaluated_token_ids) {
    if (id == kGemmaImagePlaceholderTokenId) {
      MediaWork *work = next_work(GemmaMediaKind::kImage);
      if (work == nullptr) {
        if (error) *error = "internal shared-context image plan mismatch";
        return EmbedResultKind::kInternalError;
      }
      append_scaled_token(kGemmaImageBeginTokenId);
      append_soft_rows(work->soft_tokens.data(), static_cast<std::size_t>(work->soft_per_block));
      append_scaled_token(kGemmaImageEndTokenId);
    } else if (id == kGemmaAudioPlaceholderTokenId) {
      MediaWork *work = next_work(GemmaMediaKind::kAudio);
      if (work == nullptr) {
        if (error) *error = "internal shared-context audio plan mismatch";
        return EmbedResultKind::kInternalError;
      }
      append_scaled_token(kGemmaAudioBeginTokenId);
      append_soft_rows(work->soft_tokens.data(), static_cast<std::size_t>(work->soft_per_block));
      append_scaled_token(kGemmaAudioEndTokenId);
    } else if (id == kGemmaVideoPlaceholderTokenId) {
      MediaWork *work = next_work(GemmaMediaKind::kVideo);
      if (work == nullptr) {
        if (error) *error = "internal shared-context video plan mismatch";
        return EmbedResultKind::kInternalError;
      }
      for (int frame = 0; frame < work->blocks; ++frame) {
        append_scaled_token(kGemmaImageBeginTokenId);
        append_soft_rows(work->soft_tokens.data() +
                             static_cast<std::size_t>(frame) * static_cast<std::size_t>(work->soft_per_block) * kHiddenSize,
                         static_cast<std::size_t>(work->soft_per_block));
        append_scaled_token(kGemmaImageEndTokenId);
      }
    } else {
      append_scaled_token(id);
    }
  }
  for (std::size_t k = 0; k < 3; ++k) {
    if (work_cursor[k] != works_by_kind[k].size()) {
      if (error) *error = "internal shared-context media plan mismatch: unused media geometry";
      return EmbedResultKind::kInternalError;
    }
  }
  if (row != plan.evaluated_rows) {
    if (error) *error = "internal shared-context sequence assembly mismatch";
    return EmbedResultKind::kInternalError;
  }

  std::vector<float> values;
  const auto text_start = Clock::now();
  const EmbedResultKind kind = run_media_rows(plan.bucket, rows, plan.evaluated_rows, &values, error);
  const double text_ms = elapsed_ms(text_start);
  if (kind != EmbedResultKind::kOk) return kind;
  out->values = std::move(values);
  out->token_count = plan.evaluated_rows;
  out->original_token_count = plan.original_rows;
  out->truncated = plan.truncated;
  out->function_name = plan.bucket.function;
  out->bucket_tokens = plan.bucket.tokens;

  MediaWork *video_work = works_by_kind[static_cast<std::size_t>(GemmaMediaKind::kVideo)].empty()
                              ? nullptr
                              : works_by_kind[static_cast<std::size_t>(GemmaMediaKind::kVideo)].front();
  if (video_work != nullptr) {
    impl_->info.video_last_text_function = plan.bucket.function;
    impl_->info.video_last_text_bucket_tokens = plan.bucket.tokens;
    impl_->info.video_last_frames = video_work->blocks;
    impl_->info.video_last_soft_tokens_per_frame = video_work->soft_per_block;
    impl_->info.video_last_decode_ms = video_work->decode_ms;
    impl_->info.video_last_text_ms = text_ms;
    std::string indices;
    for (std::size_t i = 0; i < video_work->frame_indices.size(); ++i) {
      if (i != 0) indices.push_back(',');
      indices += std::to_string(video_work->frame_indices[i]);
    }
    std::fprintf(stderr,
                 "%s: gemma video encode: source_frames=%d source_fps=%.6f source_duration_ms=%.3f frame_indices=[%s] "
                 "sampled_frames=%d vision_function=%s soft_tokens_per_frame=%d token_rows=%zu text_function=%s "
                 "text_bucket_tokens=%zu decode_ms=%.3f preprocess_ms=%.3f vision_ms=%.3f text_ms=%.3f\n",
                 "ghost-ane-embed", video_work->video_metadata.total_frames, video_work->video_metadata.fps,
                 video_work->video_metadata.duration_seconds * 1000.0, indices.c_str(), video_work->blocks,
                 kGemmaVisionVideoFunctionName, video_work->soft_per_block, plan.evaluated_rows,
                 plan.bucket.function.c_str(), plan.bucket.tokens, video_work->decode_ms,
                 video_work->preprocess_ms, video_work->vision_ms, text_ms);
  }
  if (media.size() > 1 || plan.truncated) {
    std::string modalities;
    for (const MediaWork &work : media) {
      if (!modalities.empty()) modalities.push_back('+');
      switch (work.request_kind) {
        case MultimodalMediaKind::kImage:
          modalities += "image";
          break;
        case MultimodalMediaKind::kAudio:
          modalities += "audio";
          break;
        case MultimodalMediaKind::kVideo:
          modalities += "video";
          break;
        case MultimodalMediaKind::kAudioInVideo:
          modalities += "audio_in_video";
          break;
      }
    }
    std::fprintf(stderr,
                 "%s: gemma shared media encode: modalities=%s original_token_rows=%zu evaluated_token_rows=%zu "
                 "text_rows_dropped=%zu text_function=%s text_bucket_tokens=%zu truncated=%s\n",
                 "ghost-ane-embed", modalities.c_str(), plan.original_rows, plan.evaluated_rows,
                 plan.text_rows_dropped, plan.bucket.function.c_str(), plan.bucket.tokens,
                 plan.truncated ? "true" : "false");
  }
  return EmbedResultKind::kOk;
}

EmbedResultKind GemmaEmbeddingEngine::run_media_rows(const GemmaTextBucket &bucket, const std::vector<float> &rows,
                                                     std::size_t row_count, std::vector<float> *values,
                                                     std::string *error) const {
  if (impl_ == nullptr || impl_->tokenizer == nullptr || impl_->embedding_table == nullptr ||
      !impl_->has_loaded_buckets()) {
    if (error) *error = "embedding engine is not loaded";
    return EmbedResultKind::kInternalError;
  }
  if (row_count == 0 || rows.size() != row_count * kHiddenSize) {
    if (error) *error = "internal shared-context row assembly mismatch";
    return EmbedResultKind::kInternalError;
  }
  if (row_count > bucket.tokens) {
    if (error) *error = "internal shared-context row count exceeds bucket capacity for " + bucket.function;
    return EmbedResultKind::kInternalError;
  }
  @autoreleasepool {
    GAEGemmaCoreMlHolder *bucket_holder = load_gemma_bucket_handle(*impl_, bucket, error);
    if (bucket_holder == nullptr) return EmbedResultKind::kInternalError;
    if (impl_->idle && bucket.function == "embed_512") {
      impl_->idle->note_loaded(ModalityIdleController::Resource::kMultimodalText, true);
    }
    if (bucket_holder.coreaiHandle != nullptr) {
      std::vector<__fp16> embeds(bucket.tokens * kHiddenSize, static_cast<__fp16>(0.0f));
      for (std::size_t r = 0; r < row_count; ++r) {
        for (std::size_t c = 0; c < kHiddenSize; ++c) {
          embeds[r * kHiddenSize + c] = static_cast<__fp16>(rows[r * kHiddenSize + c]);
        }
      }
      return run_coreai_bucket_rows(bucket_holder.coreaiHandle, bucket, embeds, row_count, true, values, error);
    }
    MLModel *model = bucket_holder.model;
    if (model == nil) {
      if (error) *error = "Core ML text function " + bucket.function + " is no longer available";
      return EmbedResultKind::kInternalError;
    }
    const std::size_t tokens = bucket.tokens;
    const std::size_t slots = bucket.slots;
    // kind 0: embed_S (S <= 1280, packed-layout inputs); kind 1: windowed
    // packing winp1536/2048 (single sequence in slot 0); kind 2: windowed long
    // single-sequence winl3072..8192 (constant 2^-10 pooling weight).
    const int kind = bucket.kind == GemmaBucketKind::kPackedSquare
                         ? 0
                         : (bucket.kind == GemmaBucketKind::kPackedWindow ? 1 : 2);
    const std::string &function_name = bucket.function;
    NSError *alloc_error = nil;
    const NSInteger s = static_cast<NSInteger>(tokens);
    const NSInteger n = static_cast<NSInteger>(row_count);
    MLMultiArray *inputs = [[MLMultiArray alloc] initWithShape:@[ @1, @(s), @512 ]
                                                       dataType:MLMultiArrayDataTypeFloat16
                                                          error:&alloc_error];
    MLMultiArray *embedding = nil;
    auto fill_inputs = [&](MLMultiArray *array) {
      [array getMutableBytesWithHandler:^(void *mutableBytes, NSInteger size, NSArray<NSNumber *> *strides) {
        (void)size;
        __fp16 *base = static_cast<__fp16 *>(mutableBytes);
        const NSInteger d1 = strides[1].integerValue;
        const NSInteger d2 = strides[2].integerValue;
        for (NSInteger r = 0; r < s; ++r) {
          for (NSInteger c = 0; c < 512; ++c) {
            base[r * d1 + c * d2] = static_cast<__fp16>(
                r < n ? rows[static_cast<std::size_t>(r) * 512 + static_cast<std::size_t>(c)] : 0.0f);
          }
        }
      }];
    };
    auto fill_pair_bias = [&](MLMultiArray *array, bool local) {
      [array getMutableBytesWithHandler:^(void *mutableBytes, NSInteger size, NSArray<NSNumber *> *strides) {
        (void)size;
        __fp16 *base = static_cast<__fp16 *>(mutableBytes);
        const NSInteger d2 = strides[2].integerValue;
        const NSInteger d3 = strides[3].integerValue;
        for (NSInteger i = 0; i < s; ++i) {
          for (NSInteger j = 0; j < s; ++j) {
            bool allow = (i < n && j < n);
            if (local) allow = allow && std::abs(i - j) <= 512;
            if (i == j) allow = true;
            base[i * d2 + j * d3] = static_cast<__fp16>(allow ? 0.0f : -10000.0f);
          }
        }
      }];
    };
    auto fill_band_bias = [&](MLMultiArray *array) {
      [array getMutableBytesWithHandler:^(void *mutableBytes, NSInteger size, NSArray<NSNumber *> *strides) {
        (void)size;
        __fp16 *base = static_cast<__fp16 *>(mutableBytes);
        const NSInteger d2 = strides[2].integerValue;
        const NSInteger d3 = strides[3].integerValue;
        for (NSInteger r = 0; r < s; ++r) {
          const NSInteger block_start = (r / 512) * 512 - 512;
          for (NSInteger c = 0; c < 1536; ++c) {
            const NSInteger k = block_start + c;
            bool allow = false;
            if (k >= 0 && k < s) {
              if (r < n && k < n && std::abs(r - k) <= 512) allow = true;
              if (k == r) allow = true;
            }
            base[r * d2 + c * d3] = static_cast<__fp16>(allow ? 0.0f : -10000.0f);
          }
        }
      }];
    };
    MLDictionaryFeatureProvider *provider = nil;
    if (kind == 0) {
      MLMultiArray *global_bias = [[MLMultiArray alloc] initWithShape:@[ @1, @1, @(s), @(s) ]
                                                              dataType:MLMultiArrayDataTypeFloat16
                                                                 error:&alloc_error];
      MLMultiArray *local_bias = [[MLMultiArray alloc] initWithShape:@[ @1, @1, @(s), @(s) ]
                                                             dataType:MLMultiArrayDataTypeFloat16
                                                                error:&alloc_error];
      MLMultiArray *pool = [[MLMultiArray alloc] initWithShape:@[ @(static_cast<NSInteger>(slots)), @(s) ]
                                                      dataType:MLMultiArrayDataTypeFloat16
                                                         error:&alloc_error];
      if (inputs == nil || global_bias == nil || local_bias == nil || pool == nil) {
        if (error) *error = "cannot allocate Core ML input arrays for " + function_name + ": " + ns_error(alloc_error);
        return EmbedResultKind::kInternalError;
      }
      fill_inputs(inputs);
      fill_pair_bias(global_bias, false);
      fill_pair_bias(local_bias, true);
      [pool getMutableBytesWithHandler:^(void *mutableBytes, NSInteger size, NSArray<NSNumber *> *strides) {
        (void)size;
        __fp16 *base = static_cast<__fp16 *>(mutableBytes);
        const NSInteger d0 = strides[0].integerValue;
        const NSInteger d1 = strides[1].integerValue;
        const float weight = 1.0f / static_cast<float>(n);
        for (NSInteger slot = 0; slot < static_cast<NSInteger>(slots); ++slot) {
          for (NSInteger j = 0; j < s; ++j) {
            base[slot * d0 + j * d1] = static_cast<__fp16>((slot == 0 && j < n) ? weight : 0.0f);
          }
        }
      }];
      provider = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
        @"inputs_embeds" : inputs,
        @"global_bias" : global_bias,
        @"local_bias" : local_bias,
        @"pool" : pool
      } error:&alloc_error];
    } else if (kind == 1) {
      MLMultiArray *band_bias = [[MLMultiArray alloc] initWithShape:@[ @1, @1, @(s), @1536 ]
                                                            dataType:MLMultiArrayDataTypeFloat16
                                                               error:&alloc_error];
      MLMultiArray *global_bias = [[MLMultiArray alloc] initWithShape:@[ @1, @1, @(s), @(s) ]
                                                              dataType:MLMultiArrayDataTypeFloat16
                                                                 error:&alloc_error];
      MLMultiArray *pool = [[MLMultiArray alloc] initWithShape:@[ @(static_cast<NSInteger>(slots)), @(s) ]
                                                      dataType:MLMultiArrayDataTypeFloat16
                                                         error:&alloc_error];
      if (inputs == nil || band_bias == nil || global_bias == nil || pool == nil) {
        if (error) *error = "cannot allocate Core ML input arrays for " + function_name + ": " + ns_error(alloc_error);
        return EmbedResultKind::kInternalError;
      }
      fill_inputs(inputs);
      fill_band_bias(band_bias);
      fill_pair_bias(global_bias, false);
      [pool getMutableBytesWithHandler:^(void *mutableBytes, NSInteger size, NSArray<NSNumber *> *strides) {
        (void)size;
        __fp16 *base = static_cast<__fp16 *>(mutableBytes);
        const NSInteger d0 = strides[0].integerValue;
        const NSInteger d1 = strides[1].integerValue;
        const float weight = 1.0f / static_cast<float>(n);
        for (NSInteger slot = 0; slot < static_cast<NSInteger>(slots); ++slot) {
          for (NSInteger j = 0; j < s; ++j) {
            base[slot * d0 + j * d1] = static_cast<__fp16>((slot == 0 && j < n) ? weight : 0.0f);
          }
        }
      }];
      provider = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
        @"inputs_embeds" : inputs,
        @"band_bias" : band_bias,
        @"global_bias" : global_bias,
        @"pool" : pool
      } error:&alloc_error];
    } else {
      MLMultiArray *band_bias = [[MLMultiArray alloc] initWithShape:@[ @1, @1, @(s), @1536 ]
                                                            dataType:MLMultiArrayDataTypeFloat16
                                                               error:&alloc_error];
      MLMultiArray *key_bias = [[MLMultiArray alloc] initWithShape:@[ @1, @1, @1, @(s) ]
                                                           dataType:MLMultiArrayDataTypeFloat16
                                                              error:&alloc_error];
      MLMultiArray *pool = [[MLMultiArray alloc] initWithShape:@[ @1, @(s) ]
                                                      dataType:MLMultiArrayDataTypeFloat16
                                                         error:&alloc_error];
      if (inputs == nil || band_bias == nil || key_bias == nil || pool == nil) {
        if (error) *error = "cannot allocate Core ML input arrays for " + function_name + ": " + ns_error(alloc_error);
        return EmbedResultKind::kInternalError;
      }
      fill_inputs(inputs);
      fill_band_bias(band_bias);
      [key_bias getMutableBytesWithHandler:^(void *mutableBytes, NSInteger size, NSArray<NSNumber *> *strides) {
        (void)size;
        __fp16 *base = static_cast<__fp16 *>(mutableBytes);
        const NSInteger d3 = strides[3].integerValue;
        for (NSInteger k = 0; k < s; ++k) base[k * d3] = static_cast<__fp16>(k < n ? 0.0f : -10000.0f);
      }];
      [pool getMutableBytesWithHandler:^(void *mutableBytes, NSInteger size, NSArray<NSNumber *> *strides) {
        (void)size;
        __fp16 *base = static_cast<__fp16 *>(mutableBytes);
        const NSInteger d1 = strides[1].integerValue;
        for (NSInteger j = 0; j < s; ++j) {
          base[j * d1] = static_cast<__fp16>(j < n ? 0.0009765625f : 0.0f);
        }
      }];
      provider = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
        @"inputs_embeds" : inputs,
        @"band_bias" : band_bias,
        @"key_bias" : key_bias,
        @"pool" : pool
      } error:&alloc_error];
    }
    if (provider == nil) {
      if (error) *error = "cannot build Core ML input provider for " + function_name + ": " + ns_error(alloc_error);
      return EmbedResultKind::kInternalError;
    }
    NSError *prediction_error = nil;
    id<MLFeatureProvider> output = [model predictionFromFeatures:provider error:&prediction_error];
    if (output == nil) {
      if (error) *error = "Core ML " + function_name + " prediction failed: " + ns_error(prediction_error);
      return EmbedResultKind::kInternalError;
    }
    MLFeatureValue *feature_value = [output featureValueForName:@"embedding"];
    embedding = feature_value.multiArrayValue;
    const NSInteger expected_rows = static_cast<NSInteger>(slots);
    if (embedding == nil || embedding.dataType != MLMultiArrayDataTypeFloat32 || embedding.shape.count != 2 ||
        embedding.shape[0].integerValue != expected_rows || embedding.shape[1].integerValue != 768) {
      if (error) *error = "Core ML " + function_name + " returned an unexpected embedding feature";
      return EmbedResultKind::kInternalError;
    }
    const NSInteger col_stride = embedding.strides[1].integerValue;
    std::vector<float> result(kEmbeddingDim, 0.0f);
    float *sink = result.data();
    [embedding getBytesWithHandler:^(const void *bytes, NSInteger size) {
      (void)size;
      const float *base = static_cast<const float *>(bytes);
      for (std::size_t k = 0; k < kEmbeddingDim; ++k) sink[k] = base[static_cast<NSInteger>(k) * col_stride];
    }];
    double norm_squared = 0.0;
    for (const float value : result) {
      if (!std::isfinite(value)) {
        if (error) *error = "Core ML " + function_name + " returned a non-finite embedding value";
        return EmbedResultKind::kInternalError;
      }
      norm_squared += static_cast<double>(value) * static_cast<double>(value);
    }
    const double norm = std::sqrt(norm_squared);
    if (!(norm >= 0.9 && norm <= 1.1)) {
      if (error) {
        char buffer[128];
        std::snprintf(buffer, sizeof(buffer), "Core ML %s output is not L2-normalized (norm %.6f)",
                      function_name.c_str(), norm);
        *error = buffer;
      }
      return EmbedResultKind::kInternalError;
    }
    if (values) *values = std::move(result);
    return EmbedResultKind::kOk;
  }
}


EmbedResultKind GemmaEmbeddingEngine::embed_images(const MultimodalRequest &request, EmbeddingVector *out,
                                                   std::string *error) const {
  constexpr int64_t kImageTokenId = 258880;  // <|image|> placeholder
  constexpr int64_t kBoiTokenId = 255999;    // <|image>
  constexpr int64_t kEoiTokenId = 258882;    // <image|>
  constexpr std::size_t kImageMinBucketTokens = 512;
  using Clock = std::chrono::steady_clock;
  auto elapsed_ms = [](Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  };
  if (impl_ == nullptr || impl_->tokenizer == nullptr || !impl_->has_loaded_buckets() ||
      impl_->embedding_table == nullptr) {
    if (error) *error = "embedding engine is not loaded";
    return EmbedResultKind::kInternalError;
  }
  std::vector<std::string> sources = request.images;
  if (sources.empty() && !request.image.empty()) sources.push_back(request.image);
  if (sources.empty()) {
    if (error) *error = "image input rejected: request contains no image source";
    return EmbedResultKind::kRejected;
  }
  std::optional<ModalityIdleController::Lease> media_lease;
  if (impl_->idle) media_lease.emplace(impl_->idle->lock_media());
  if (!impl_->vision_available || impl_->vision == nullptr) {
    if (error) {
      *error = "image input is not available: this model instance has no vision resources (EmbeddingGemma2Vision.mlpackage "
               "and position_embeddings.f16). Start with -m <model-dir> containing the vision pack or pass -mm/--mmproj "
               "<path>; text-only requests remain fully available";
    }
    return EmbedResultKind::kNotImplemented;
  }
  TokenizeOptions tokenize_options;
  tokenize_options.add_special = true;
  tokenize_options.parse_special = true;
  const std::vector<int64_t> token_ids = impl_->tokenizer->encode(request.text, tokenize_options);
  if (token_ids.empty()) {
    if (error) *error = "tokenizer produced no tokens for the multimodal prompt";
    return EmbedResultKind::kRejected;
  }
  int placeholders = 0;
  for (const int64_t id : token_ids) {
    if (id == kImageTokenId) ++placeholders;
    if (id < 0 || static_cast<std::uint64_t>(id) >= kVocabularySize) {
      if (error) *error = "tokenizer produced an out-of-vocabulary token id";
      return EmbedResultKind::kRejected;
    }
  }
  if (placeholders != static_cast<int>(sources.size())) {
    if (error) {
      *error = "multimodal prompt must contain exactly " + std::to_string(sources.size()) +
               " <|image|> placeholder" + (sources.size() == 1 ? "" : "s") + " (found " + std::to_string(placeholders) +
               ") so every image maps to its own position in order";
    }
    return EmbedResultKind::kRejected;
  }
  std::vector<std::vector<float>> encoded_tokens(sources.size());
  std::vector<int> soft_tokens_per_image(sources.size(), 0);
  double preprocess_ms = 0.0;
  double vision_ms = 0.0;
  for (std::size_t i = 0; i < sources.size(); ++i) {
    DecodedImage decoded;
    std::string decode_error;
    if (!decode_image_source(sources[i], &decoded, &decode_error)) {
      if (error) {
        *error = sources.size() == 1 ? "image input rejected: " + decode_error
                                     : "image input rejected: image at index " + std::to_string(i) + ": " + decode_error;
      }
      return EmbedResultKind::kRejected;
    }
    std::string vision_error;
    const bool vision_ok =
        impl_->vision->encode_image(decoded, &encoded_tokens[i], &soft_tokens_per_image[i], &vision_error);
    if (impl_->idle) {
      impl_->idle->note_loaded(ModalityIdleController::Resource::kVision, impl_->vision->loaded());
    }
    impl_->sync_modality_towers();
    if (!vision_ok) {
      if (error) *error = "vision tower failed: " + vision_error;
      return EmbedResultKind::kInternalError;
    }
    const GemmaVisionInfo &vision_info = impl_->vision->info();
    preprocess_ms += vision_info.last_preprocess_ms;
    vision_ms += vision_info.last_vision_ms;
    const int soft_tokens = soft_tokens_per_image[i];
    if (soft_tokens <= 0 || encoded_tokens[i].size() != static_cast<std::size_t>(soft_tokens) * kHiddenSize) {
      if (error) *error = "tower returned an inconsistent image token count";
      return EmbedResultKind::kInternalError;
    }
  }
  // T54a2: the pure multi-image path shares the T38 planner so every image
  // block counts against the configured context limit and explicit
  // --allow-truncate drops only ordinary text tokens, never image soft tokens
  // or their paired <|image>..<image|> markers.
  std::vector<GemmaMediaGeometry> geometries;
  geometries.reserve(soft_tokens_per_image.size());
  for (const int soft_tokens : soft_tokens_per_image) {
    geometries.push_back(GemmaMediaGeometry{GemmaMediaKind::kImage, soft_tokens, 1});
  }
  std::size_t effective_limit = impl_->context_limit;
  if ((impl_->info.raw_safetensors_mode || impl_->info.gguf_mode || impl_->info.mlx_mode) && impl_->configured_ctx_size == 0 && effective_limit < 512) {
    effective_limit = 512;
  }
  const GemmaSharedContextPlan plan = plan_gemma_shared_context(
      gemma_known_text_buckets(), effective_limit, impl_->allow_truncate, token_ids, geometries);
  if (!plan.ok) {
    if (error) *error = plan.error;
    return EmbedResultKind::kRejected;
  }
  const std::size_t total_rows = plan.evaluated_rows;
  const GemmaTextBucket *selected = nullptr;
  for (const GemmaTextBucket &bucket : gemma_known_text_buckets()) {
    if (bucket.tokens >= std::max(total_rows, kImageMinBucketTokens)) {
      selected = &bucket;
      break;
    }
  }
  if (selected == nullptr) {
    if (error) {
      *error = "image input is too long: " + std::to_string(total_rows) +
               " evaluated tokens exceeds the 8192-token long sequence supported by this build";
    }
    return EmbedResultKind::kRejected;
  }
  std::vector<float> input_rows(total_rows * kHiddenSize, 0.0f);
  const std::uint16_t *table = impl_->embedding_table;
  const float scale = std::sqrt(static_cast<float>(kHiddenSize));
  std::size_t row = 0;
  auto append_scaled_token = [&](int64_t id) {
    const std::uint16_t *source = table + static_cast<std::size_t>(id) * kHiddenSize;
    float *destination = input_rows.data() + row * kHiddenSize;
    for (std::size_t k = 0; k < kHiddenSize; ++k) destination[k] = bf16_to_float(source[k]) * scale;
    ++row;
  };
  std::size_t image_index = 0;
  for (const int64_t id : plan.evaluated_token_ids) {
    if (id != kImageTokenId) {
      append_scaled_token(id);
      continue;
    }
    append_scaled_token(kBoiTokenId);
    const int soft_tokens = soft_tokens_per_image[image_index];
    for (int r = 0; r < soft_tokens; ++r) {
      const float *source = encoded_tokens[image_index].data() + static_cast<std::size_t>(r) * kHiddenSize;
      float *destination = input_rows.data() + row * kHiddenSize;
      std::memcpy(destination, source, kHiddenSize * sizeof(float));
      ++row;
    }
    append_scaled_token(kEoiTokenId);
    ++image_index;
  }
  if (row != total_rows || image_index != sources.size()) {
    if (error) *error = "internal multi-image sequence assembly mismatch";
    return EmbedResultKind::kInternalError;
  }
  std::vector<float> values;
  const auto text_start = Clock::now();
  const EmbedResultKind text_kind = run_media_rows(*selected, input_rows, total_rows, &values, error);
  const double text_ms = elapsed_ms(text_start);
  if (text_kind != EmbedResultKind::kOk) return text_kind;
  std::string soft_list;
  for (std::size_t i = 0; i < soft_tokens_per_image.size(); ++i) {
    if (i != 0) soft_list.push_back(',');
    soft_list += std::to_string(soft_tokens_per_image[i]);
  }
  std::fprintf(stderr,
               "%s: gemma image encode: images=%zu vision_function=%s soft_tokens=[%s] token_rows=%zu "
               "text_function=%s text_bucket_tokens=%zu preprocess_ms=%.3f vision_ms=%.3f text_ms=%.3f "
               "truncated=%s original_tokens=%zu text_rows_dropped=%zu\n",
               "ghost-ane-embed", sources.size(), kGemmaVisionFunctionName, soft_list.c_str(), total_rows,
               selected->function.c_str(), selected->tokens, preprocess_ms, vision_ms, text_ms,
               plan.truncated ? "true" : "false", plan.original_rows, plan.text_rows_dropped);
  out->values = std::move(values);
  out->token_count = total_rows;
  out->original_token_count = plan.original_rows;
  out->truncated = plan.truncated;
  out->function_name = selected->function;
  out->bucket_tokens = selected->tokens;
  return EmbedResultKind::kOk;
}
}  // namespace ghostane
