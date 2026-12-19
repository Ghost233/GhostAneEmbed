#include "gemma_vision.h"

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "coreml_cache.h"
#include "gemma_vision_converter.h"
#include "gemma_mlx_media.h"
#include "json_dom.h"
#include "metrics.h"
#include "wemm_weights.h"

@interface GAEGemmaVisionCoreMlHolder : NSObject
@property(nonatomic, strong) MLModel *model;
@end
@implementation GAEGemmaVisionCoreMlHolder
@end

namespace ghostane {
namespace {

namespace fs = std::filesystem;

constexpr int kPatchSize = kGemmaVisionPatchSize;
constexpr int kPoolingKernel = kGemmaVisionPoolingKernelSize;
constexpr int kSideMultiple = kGemmaVisionSideMultiple;
constexpr int kPosRows = kGemmaVisionPositionRows;
constexpr int kHidden = kGemmaVisionPositionHidden;
constexpr int kTextHidden = 512;
constexpr const char *kVisionPackageName = "EmbeddingGemma2Vision.mlpackage";
constexpr const char *kPositionTableName = "position_embeddings.f16";

bool vision_budget(const char *function_name, int max_soft_tokens) {
  if (function_name == nullptr || max_soft_tokens <= 0) return false;
  if (max_soft_tokens == kGemmaVisionMaxSoftTokens) return std::strcmp(function_name, kGemmaVisionFunctionName) == 0;
  if (max_soft_tokens == kGemmaVisionVideoMaxSoftTokens) {
    return std::strcmp(function_name, kGemmaVisionVideoFunctionName) == 0;
  }
  return false;
}

bool is_regular_nonempty(const fs::path &path) {
  std::error_code ec;
  const fs::file_status status = fs::symlink_status(path, ec);
  if (ec) return false;
  if (!fs::is_regular_file(status)) return false;
  const std::uint64_t size = fs::file_size(path, ec);
  return !ec && size > 0;
}

std::string read_small_text_file(const fs::path &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

bool validate_vision_package_dir(const fs::path &package, std::string *reason) {
  auto fail = [&](const std::string &message) {
    if (reason) *reason = message;
    return false;
  };
  std::error_code ec;
  if (!fs::is_directory(package, ec)) return fail("missing vision package directory '" + package.string() + "'");
  const char *required[] = {"Manifest.json", "Data/com.apple.CoreML/model.mlmodel",
                            "Data/com.apple.CoreML/weights/weight.bin"};
  for (const char *relative : required) {
    if (!is_regular_nonempty(package / relative)) {
      return fail("vision package '" + package.string() + "' is missing or has empty '" + relative + "'");
    }
  }
  // T54c1: companion media packages share the same Core ML package manifest
  // shape; identify the actual tower by the ML Program function markers in
  // model.mlmodel so an audio/text package cannot be misread as vision.
  try {
    const Json manifest = Json::parse(read_small_text_file(package / "Manifest.json"));
    if (!manifest.is_object()) {
      return fail("vision package '" + package.string() + "' has a non-object Manifest.json");
    }
  } catch (const std::exception &exception) {
    return fail("vision package '" + package.string() + "' has invalid Manifest.json: " + exception.what());
  }
  std::string model_bytes;
  try {
    model_bytes = read_small_text_file(package / "Data/com.apple.CoreML/model.mlmodel");
  } catch (const std::exception &exception) {
    return fail("cannot read vision package model.mlmodel '" + package.string() + "': " + exception.what());
  }
  if (model_bytes.find("vision_140") == std::string::npos ||
      model_bytes.find("vision_280") == std::string::npos) {
    return fail("vision package '" + package.string() +
                "' model.mlmodel does not declare vision_140 and vision_280 functions (wrong or corrupted "
                "companion media package; expected EmbeddingGemma2Vision.mlpackage)");
  }
  return true;
}

bool validate_position_table(const fs::path &position, std::string *reason) {
  std::error_code ec;
  if (!fs::is_regular_file(position, ec)) {
    if (reason) *reason = "missing vision position table '" + position.string() + "'";
    return false;
  }
  const std::uint64_t size = fs::file_size(position, ec);
  if (ec || size != kGemmaVisionPositionTableBytes) {
    if (reason) {
      *reason = "vision position table '" + position.string() + "' has " + std::to_string(ec ? 0 : size) +
                " bytes; expected " + std::to_string(kGemmaVisionPositionTableBytes);
    }
    return false;
  }
  return true;
}

// Validates a generated raw-safetensors vision bundle before it is reused as
// a cache hit. The report binds the raw source fingerprint and the exact
// package/position bytes; any mismatch selects a fresh conversion.
bool validate_generated_vision_bundle(const fs::path &root, const std::string &raw_fingerprint,
                                      std::string *reason, std::string *report_path) {
  auto fail = [&](const std::string &message) {
    if (reason) *reason = message;
    return false;
  };
  const fs::path package = root / kVisionPackageName;
  const fs::path position = root / kPositionTableName;
  const fs::path report = root / "conversion_report.json";
  if (!validate_vision_package_dir(package, reason)) return false;
  if (!validate_position_table(position, reason)) return false;
  if (!is_regular_nonempty(report)) return fail("generated vision conversion report is missing or empty");
  try {
    const Json doc = Json::parse(read_small_text_file(report));
    if (!doc.is_object()) return fail("generated vision conversion report is not a JSON object");
    const Json *format = doc.find("format");
    if (format == nullptr || !format->is_string() || format->as_string() != kGemmaVisionConvReportFormat) {
      return fail("generated vision conversion report has an unexpected format");
    }
    const Json *fingerprint = doc.find("raw_source_fingerprint");
    if (fingerprint == nullptr || !fingerprint->is_string() || fingerprint->as_string() != raw_fingerprint) {
      return fail("generated vision conversion report raw_source_fingerprint does not match the current source");
    }
    const Json *pkg = doc.find("package");
    const Json *pos = doc.find("position_table");
    if (pkg == nullptr || !pkg->is_object() || pos == nullptr || !pos->is_object()) {
      return fail("generated vision conversion report is missing package/position_table metadata");
    }
    auto expect_digest = [&](const Json &object, const char *bytes_key, const char *sha_key, const fs::path &file,
                             const char *label) -> bool {
      const Json *bytes = object.find(bytes_key);
      const Json *sha = object.find(sha_key);
      if (bytes == nullptr || !bytes->is_number() || sha == nullptr || !sha->is_string()) {
        return fail(std::string("generated vision report is missing ") + label + " byte/hash metadata");
      }
      std::error_code size_ec;
      const std::uint64_t actual_bytes = fs::file_size(file, size_ec);
      if (size_ec || static_cast<std::uint64_t>(bytes->as_int64()) != actual_bytes) {
        return fail(std::string("generated vision ") + label + " byte size does not match the conversion report");
      }
      if (sha256_file(file.string()) != sha->as_string()) {
        return fail(std::string("generated vision ") + label + " SHA-256 does not match the conversion report");
      }
      return true;
    };
    const fs::path model_file = package / "Data/com.apple.CoreML/model.mlmodel";
    const fs::path weight_file = package / "Data/com.apple.CoreML/weights/weight.bin";
    if (!expect_digest(*pkg, "model_mlmodel_bytes", "model_mlmodel_sha256", model_file, "model.mlmodel")) return false;
    if (!expect_digest(*pkg, "weight_bin_bytes", "weight_bin_sha256", weight_file, "weight.bin")) return false;
    if (!expect_digest(*pos, "bytes", "sha256", position, "position_embeddings.f16")) return false;
    const Json *ops = pkg->find("operations_by_function");
    if (ops == nullptr || !ops->is_object() || !ops->contains("vision_140") || !ops->contains("vision_280")) {
      return fail("generated vision package report does not declare vision_140 and vision_280 functions");
    }
  } catch (const std::exception &e) {
    return fail(std::string("cannot validate generated vision conversion report: ") + e.what());
  }
  if (report_path != nullptr) *report_path = report.string();
  if (reason != nullptr) reason->clear();
  return true;
}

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

MLModel *load_model_from_compiled(NSString *compiled_path, MLModelConfiguration *configuration,
                                  std::string *error) {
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
}

bool compile_package_into(NSString *package_path, const std::string &staging_destination, std::string *error) {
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
    if (error) *error = "vision Core ML package compilation failed: " + ns_error(compile_error);
    return false;
  }
  std::error_code ec;
  fs::remove_all(staging_destination, ec);
  NSFileManager *manager = [NSFileManager defaultManager];
  NSError *copy_error = nil;
  if (![manager copyItemAtURL:compiled_url
                           toURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:staging_destination.c_str()]]
                          error:&copy_error]) {
    if (error) *error = "cannot stage compiled vision Core ML model at '" + staging_destination + "': " + ns_error(copy_error);
    fs::remove_all(staging_destination, ec);
    return false;
  }
  return true;
}

bool check_multi_array_feature(MLFeatureDescription *feature, const char *name, const std::vector<NSInteger> &shape,
                               MLMultiArrayDataType dtype, std::string *error) {
  if (feature == nil || feature.type != MLFeatureTypeMultiArray || feature.multiArrayConstraint == nil) {
    if (error) *error = std::string("incompatible vision Core ML package: missing multi-array feature '") + name + "'";
    return false;
  }
  MLMultiArrayConstraint *constraint = feature.multiArrayConstraint;
  if (constraint.dataType != dtype || constraint.shape.count != shape.size()) {
    if (error) {
      *error = std::string("incompatible vision Core ML package: feature '") + name +
               "' has an unexpected data type or rank";
    }
    return false;
  }
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (constraint.shape[i].integerValue != shape[i]) {
      if (error) *error = std::string("incompatible vision Core ML package: feature '") + name + "' has an unexpected shape";
      return false;
    }
  }
  return true;
}

bool inspect_compute_plan(NSURL *compiled_url, MLModelConfiguration *configuration, const char *function_name,
                          GemmaVisionInfo *info, std::string *error) {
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
    if (error) *error = "cannot inspect vision Core ML compute plan: " + ns_error(plan_error);
    return false;
  }
  MLModelStructureProgram *program = plan.modelStructure.program;
  if (program == nil) {
    if (error) *error = "vision Core ML package is not an ML Program; cannot inspect compute plan";
    return false;
  }
  NSString *function_key = [NSString stringWithUTF8String:function_name];
  MLModelStructureProgramFunction *function = function_key != nil ? program.functions[function_key] : nil;
  if (function == nil) {
    if (error) *error = std::string("vision Core ML package does not provide the ") + function_name + " function";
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
  const auto unassigned = devices.find("unassigned");
  info->compute_plan_unassigned_ops = unassigned == devices.end() ? 0 : unassigned->second.first;
  std::string summary = std::string("compute plan: function=") + function_name + " ops=" + std::to_string(total_ops);
  for (const auto &entry : devices) {
    char buffer[96];
    std::snprintf(buffer, sizeof(buffer), " ops=%zu weight=%.6f", entry.second.first, entry.second.second);
    summary += "; " + entry.first + buffer;
  }
  info->compute_plan_summary = summary;
  return true;
}

// T39a/T39b: bounded retry for Apple CoreML's transient MLComputePlan internal
// failure (documented in T39a evidence) so a media reload under host
// contention succeeds; persistent failures keep the real diagnostic.
bool inspect_compute_plan_with_retry(NSURL *compiled_url, MLModelConfiguration *configuration, const char *function_name,
                                     GemmaVisionInfo *info, std::string *error) {
  for (int attempt = 1; attempt <= 3; ++attempt) {
    std::string attempt_error;
    if (inspect_compute_plan(compiled_url, configuration, function_name, info, &attempt_error)) return true;
    const bool transient =
        attempt_error.find("Failed to construct compute plan, internal failure") != std::string::npos;
    std::fprintf(stderr,
                 "%s: gemma vision tower compute plan inspection failed: attempt=%d/3 function=%s transient=%s "
                 "error=%s\n",
                 "ghost-ane-embed", attempt, function_name, transient ? "yes" : "no", attempt_error.c_str());
    if (!transient || attempt == 3) {
      if (error) *error = attempt_error;
      return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
  }
  return false;
}

float half_bits_to_float(std::uint16_t bits) {
  __fp16 value;
  std::memcpy(&value, &bits, sizeof(value));
  return static_cast<float>(value);
}

// Pillow/torchvision uint8 bicubic (a=-0.5) separable resample with
// antialias support and uint8 intermediate rounding.
double bicubic_filter(double x) {
  const double ax = std::fabs(x);
  if (ax <= 1.0) return ((1.5 * ax - 2.5) * ax) * ax + 1.0;
  if (ax < 2.0) return ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0;
  return 0.0;
}

struct Tap {
  int index;
  double weight;
};

std::vector<std::vector<Tap>> build_taps(int in_size, int out_size) {
  const double scale = static_cast<double>(in_size) / static_cast<double>(out_size);
  const double support = 2.0 * std::max(scale, 1.0);
  std::vector<std::vector<Tap>> taps(static_cast<std::size_t>(out_size));
  for (int i = 0; i < out_size; ++i) {
    const double center = (static_cast<double>(i) + 0.5) * scale - 0.5;
    const int lo = static_cast<int>(std::floor(center - support));
    const int hi = static_cast<int>(std::floor(center + support));
    std::vector<double> weights;
    std::vector<int> indices;
    double sum = 0.0;
    for (int j = lo; j <= hi; ++j) {
      const double w = bicubic_filter(center - static_cast<double>(j));
      if (w == 0.0) continue;
      indices.push_back(std::clamp(j, 0, in_size - 1));
      weights.push_back(w);
      sum += w;
    }
    if (sum == 0.0) {
      taps[static_cast<std::size_t>(i)].push_back({std::clamp(static_cast<int>(std::floor(center)), 0, in_size - 1), 1.0});
      continue;
    }
    for (std::size_t k = 0; k < indices.size(); ++k) {
      taps[static_cast<std::size_t>(i)].push_back({indices[k], weights[k] / sum});
    }
  }
  return taps;
}

std::uint8_t clamp_rounded(double value) {
  if (value <= 0.0) return 0;
  if (value >= 255.0) return 255;
  const double rounded = std::floor(value + 0.5);
  return static_cast<std::uint8_t>(std::clamp(rounded, 0.0, 255.0));
}

std::vector<std::uint8_t> resize_bicubic_antialias(const DecodedImage &image, int target_width, int target_height) {
  if (target_width == image.width && target_height == image.height) return image.rgb;
  const int in_w = image.width;
  const int in_h = image.height;
  const auto x_taps = build_taps(in_w, target_width);
  const auto y_taps = build_taps(in_h, target_height);
  // Horizontal pass: uint8 -> double -> uint8.
  std::vector<std::uint8_t> horizontal(static_cast<std::size_t>(in_h) * target_width * 3, 0);
  for (int y = 0; y < in_h; ++y) {
    const std::uint8_t *src_row = image.rgb.data() + static_cast<std::size_t>(y) * in_w * 3;
    for (int x = 0; x < target_width; ++x) {
      double acc[3] = {0.0, 0.0, 0.0};
      for (const Tap &tap : x_taps[static_cast<std::size_t>(x)]) {
        const std::uint8_t *pixel = src_row + static_cast<std::size_t>(tap.index) * 3;
        acc[0] += tap.weight * pixel[0];
        acc[1] += tap.weight * pixel[1];
        acc[2] += tap.weight * pixel[2];
      }
      std::uint8_t *dst = horizontal.data() + (static_cast<std::size_t>(y) * target_width + x) * 3;
      dst[0] = clamp_rounded(acc[0]);
      dst[1] = clamp_rounded(acc[1]);
      dst[2] = clamp_rounded(acc[2]);
    }
  }
  // Vertical pass: uint8 -> double -> uint8.
  std::vector<std::uint8_t> output(static_cast<std::size_t>(target_height) * target_width * 3, 0);
  for (int y = 0; y < target_height; ++y) {
    for (int x = 0; x < target_width; ++x) {
      double acc[3] = {0.0, 0.0, 0.0};
      for (const Tap &tap : y_taps[static_cast<std::size_t>(y)]) {
        const std::uint8_t *pixel =
            horizontal.data() + (static_cast<std::size_t>(tap.index) * target_width + x) * 3;
        acc[0] += tap.weight * pixel[0];
        acc[1] += tap.weight * pixel[1];
        acc[2] += tap.weight * pixel[2];
      }
      std::uint8_t *dst = output.data() + (static_cast<std::size_t>(y) * target_width + x) * 3;
      dst[0] = clamp_rounded(acc[0]);
      dst[1] = clamp_rounded(acc[1]);
      dst[2] = clamp_rounded(acc[2]);
    }
  }
  return output;
}

// Build the Core ML cache source fingerprint for the vision package and the
// position table. The material format matches coreml_cache.cpp aggregate.
bool compute_vision_source_fingerprint(const fs::path &package, const fs::path &position,
                                       CoreMlSourceFingerprint *out, std::string *error) {
  std::vector<std::pair<std::string, std::string>> found;
  std::error_code ec;
  fs::recursive_directory_iterator it(package, fs::directory_options::none, ec);
  const fs::recursive_directory_iterator end;
  if (ec) {
    if (error) *error = "cannot scan vision package '" + package.string() + "': " + ec.message();
    return false;
  }
  const std::string prefix = std::string(kVisionPackageName) + "/";
  for (; it != end; it.increment(ec)) {
    if (ec) {
      if (error) *error = "cannot scan vision package '" + package.string() + "': " + ec.message();
      return false;
    }
    std::error_code status_ec;
    const fs::file_status status = it->symlink_status(status_ec);
    if (status_ec) {
      if (error) *error = "cannot stat vision source '" + it->path().string() + "': " + status_ec.message();
      return false;
    }
    if (!fs::is_regular_file(status)) continue;
    const fs::path relative = it->path().lexically_relative(package);
    found.emplace_back(prefix + relative.generic_string(), it->path().string());
  }
  found.emplace_back(std::string(kPositionTableName), position.string());
  std::sort(found.begin(), found.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
  std::vector<CoreMlFileDigest> files;
  files.reserve(found.size());
  for (const auto &[relative, absolute] : found) {
    const std::uint64_t bytes = fs::file_size(absolute, ec);
    if (ec) {
      if (error) *error = "cannot stat vision source '" + absolute + "': " + ec.message();
      return false;
    }
    std::string digest;
    try {
      digest = sha256_file(absolute);
    } catch (const std::exception &exception) {
      if (error) *error = std::string("cannot hash vision source '") + absolute + "': " + exception.what();
      return false;
    }
    files.push_back(CoreMlFileDigest{relative, bytes, digest});
  }
  std::string material = "ghostane-embed-coreml-source-fingerprint/1\n";
  for (const CoreMlFileDigest &file : files) {
    material += file.path;
    material.push_back('\0');
    material += std::to_string(file.bytes);
    material.push_back('\0');
    material += file.sha256;
    material.push_back('\n');
  }
  out->sha256 = sha256_bytes(material);
  out->files = std::move(files);
  return true;
}

bool read_position_table(const fs::path &path, std::vector<std::uint16_t> *table, std::string *error) {
  std::error_code ec;
  const std::uint64_t bytes = fs::file_size(path, ec);
  if (ec || bytes != kGemmaVisionPositionTableBytes) {
    if (error) *error = "vision position table '" + path.string() + "' has an unexpected size";
    return false;
  }
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    if (error) *error = "cannot open vision position table '" + path.string() + "'";
    return false;
  }
  table->resize(kGemmaVisionPositionTableBytes / 2);
  in.read(reinterpret_cast<char *>(table->data()), static_cast<std::streamsize>(kGemmaVisionPositionTableBytes));
  if (!in) {
    if (error) *error = "cannot read vision position table '" + path.string() + "'";
    return false;
  }
  return true;
}

}  // namespace

bool resolve_gemma_vision_resources(const GemmaVisionOptions &options, GemmaVisionResources *out,
                                    std::string *error) {
  if (out == nullptr) {
    if (error) *error = "vision resources output is null";
    return false;
  }
  *out = GemmaVisionResources{};
  std::error_code ec;
  const fs::path model_dir(options.model_dir);
  // T54c1: a GGUF text pack is a regular file, so its companion media
  // resources are auto-discovered in the containing directory. Directory
  // model sources keep their existing behavior (search_dir == model_dir).
  const fs::path search_dir = fs::is_regular_file(model_dir, ec) ? model_dir.parent_path() : model_dir;
  const fs::path auto_package = search_dir / kVisionPackageName;
  const fs::path auto_position = search_dir / kPositionTableName;

  if (!options.mmproj.empty()) {
    const fs::path input(options.mmproj);
    bool audio_only_mmproj = false;
    if (fs::is_directory(input, ec)) {
      if (!fs::is_directory(input / kVisionPackageName, ec)) {
        const bool audio_package_dir =
            input.filename() == "EmbeddingGemma2Audio.mlpackage" &&
            fs::is_regular_file(input / "Data/com.apple.CoreML/model.mlmodel", ec);
        const bool contains_audio_package =
            fs::is_directory(input / "EmbeddingGemma2Audio.mlpackage", ec);
        if (audio_package_dir || contains_audio_package) {
          // An explicit --mmproj pointing at an audio-only package (or a media
          // directory that only provides audio) is not a vision error; fall
          // through to auto-discovery for vision and report honestly.
          audio_only_mmproj = true;
        }
      }
    } else {
      const bool exists = fs::exists(input, ec);
      if (error) {
        *error = exists ? "--mmproj path '" + options.mmproj +
                              "' is not a directory or EmbeddingGemma2Vision.mlpackage (expected a companion media "
                              "package directory, not a plain file)"
                        : "--mmproj path '" + options.mmproj + "' does not exist";
      }
      return false;
    }
    if (!audio_only_mmproj) {
      fs::path package;
      fs::path base;
      if (fs::is_directory(input, ec)) {
        if (fs::is_directory(input / kVisionPackageName, ec)) {
          package = input / kVisionPackageName;
          base = input;
        } else {
          package = input;
          base = input.parent_path();
        }
      } else {
        package = input;
        base = input.parent_path();
      }
      std::string reason;
      if (!validate_vision_package_dir(package, &reason)) {
        if (error) *error = "--mmproj is invalid: " + reason;
        return false;
      }
      fs::path position = base / kPositionTableName;
      if (!validate_position_table(position, &reason)) {
        if (validate_position_table(auto_position, &reason)) position = auto_position;
      }
      if (!validate_position_table(position, &reason)) {
        if (error) *error = "--mmproj is missing a usable position_embeddings.f16: " + reason;
        return false;
      }
      out->available = true;
      out->package_path = package.string();
      out->position_embeddings_path = position.string();
      out->source = "explicit";
      out->detail = "explicit --mmproj";
      return true;
    }
  }

  const bool package_present = fs::exists(auto_package, ec);
  const bool position_present = fs::exists(auto_position, ec);
  if (options.mlx_source) {
    GemmaMlxMediaInspection inspection;
    std::string inspection_error;
    if (!inspect_gemma_mlx_media(options.model_dir, &inspection, &inspection_error)) {
      if (error) *error = "MLX vision source inspection failed: " + inspection_error;
      return false;
    }
    if (package_present || position_present) {
      std::string reason;
      if (!validate_vision_package_dir(auto_package, &reason) || !validate_position_table(auto_position, &reason)) {
        if (error) *error = "incomplete companion vision resources in MLX source directory: " + reason;
        return false;
      }
      out->available = true;
      out->package_path = auto_package.string();
      out->position_embeddings_path = auto_position.string();
      out->source = "auto";
      out->detail = "auto-discovered companion vision package beside MLX model.safetensors";
      return true;
    }
    if (inspection.vision.present) {
      if (!inspection.vision.valid) {
        if (error) *error = "MLX vision tower is invalid: " + inspection.vision.first_problem;
        return false;
      }
      out->available = true;
      out->needs_conversion = true;
      out->source = "mlx-native";
      out->detail = inspection.vision.detail;
      out->source_dtype = inspection.vision.source_dtype;
      out->quantized_modules = inspection.vision.quantized_modules;
      out->high_precision_modules = inspection.vision.high_precision_modules;
      if (!options.mlx_source_fingerprint.empty() && !options.cache_dir.empty()) {
        const fs::path root =
            fs::path(options.cache_dir) / "vision_generated_mlx" / options.mlx_source_fingerprint;
        out->package_path = (root / kVisionPackageName).string();
        out->position_embeddings_path = (root / kPositionTableName).string();
      }
      return true;
    }
    out->available = false;
    out->source = "unavailable";
    out->detail = "MLX source contains no vision_tower/embed_vision weights and no companion " +
                  std::string(kVisionPackageName) + " + " + kPositionTableName;
    return true;
  }
  if (!package_present && !position_present) {
    if (options.raw_safetensors && looks_like_gemma_vision_safetensors_directory(options.model_dir)) {
      out->available = true;
      out->needs_conversion = true;
      out->source = "raw-safetensors";
      out->detail = "native conversion from read-only official model.safetensors on first image/video request";
      if (!options.raw_source_fingerprint.empty() && !options.cache_dir.empty()) {
        const fs::path root = fs::path(options.cache_dir) / "vision_generated" / options.raw_source_fingerprint;
        out->package_path = (root / kVisionPackageName).string();
        out->position_embeddings_path = (root / kPositionTableName).string();
      }
      return true;
    }
    out->available = false;
    out->source = "unavailable";
    out->detail = "no " + std::string(kVisionPackageName) + " or " + kPositionTableName + " in model directory";
    if (!options.mmproj.empty()) {
      out->detail += " (explicit --mmproj provides no vision package; audio-only media directory)";
    }
    if (options.raw_safetensors && looks_like_gemma_safetensors_directory(options.model_dir)) {
      std::string vision_error;
      validate_gemma_vision_safetensors_source(options.model_dir, &vision_error);
      out->detail += " and no convertible vision weights (" + vision_error + ")";
    }
    return true;
  }
  std::string reason;
  if (!validate_vision_package_dir(auto_package, &reason) || !validate_position_table(auto_position, &reason)) {
    out->available = false;
    out->source = "unavailable";
    out->detail = "incomplete vision resources: " + reason;
    return true;
  }
  out->available = true;
  out->package_path = auto_package.string();
  out->position_embeddings_path = auto_position.string();
  out->source = "auto";
  out->detail = "auto-discovered in model directory";
  return true;
}

bool gemma_vision_target_size_for_budget(int width, int height, int max_soft_tokens, int *target_width,
                                               int *target_height, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  const char *function_name = max_soft_tokens == kGemmaVisionMaxSoftTokens ? kGemmaVisionFunctionName
                              : max_soft_tokens == kGemmaVisionVideoMaxSoftTokens ? kGemmaVisionVideoFunctionName
                                                                                   : nullptr;
  if (!vision_budget(function_name, max_soft_tokens)) {
    return fail("unsupported vision soft-token budget " + std::to_string(max_soft_tokens) +
                " (supported budgets are 280 images and 140 video frames)");
  }
  if (width <= 0 || height <= 0) return fail("image dimensions must be positive");
  if (target_width == nullptr || target_height == nullptr) return fail("target size output is null");
  const int max_patches = max_soft_tokens * kPoolingKernel * kPoolingKernel;
  const double total_px = static_cast<double>(width) * static_cast<double>(height);
  const double target_px = static_cast<double>(max_patches) * (kPatchSize * kPatchSize);
  const double factor = std::sqrt(target_px / total_px);
  const double ideal_width = factor * static_cast<double>(width);
  const double ideal_height = factor * static_cast<double>(height);
  int target_w = static_cast<int>(std::floor(ideal_width / kSideMultiple)) * kSideMultiple;
  int target_h = static_cast<int>(std::floor(ideal_height / kSideMultiple)) * kSideMultiple;
  if (target_w == 0 && target_h == 0) {
    return fail("aspect-preserving resize rounded both dimensions to 0 px");
  }
  const int max_side_length = max_soft_tokens * kSideMultiple;
  if (target_h == 0) {
    target_h = kSideMultiple;
    target_w = std::min(static_cast<int>(std::floor(static_cast<double>(width) / height)) * kSideMultiple,
                        max_side_length);
  } else if (target_w == 0) {
    target_w = kSideMultiple;
    target_h = std::min(static_cast<int>(std::floor(static_cast<double>(height) / width)) * kSideMultiple,
                        max_side_length);
  }
  if (static_cast<double>(target_h) * target_w > target_px) {
    return fail("resized image exceeds the " + std::to_string(max_patches) + "-patch vision budget");
  }
  if (target_w / kPatchSize > kPosRows || target_h / kPatchSize > kPosRows) {
    return fail("resized image exceeds the 1024-row vision position table");
  }
  *target_width = target_w;
  *target_height = target_h;
  return true;
}

bool gemma_vision_target_size(int width, int height, int *target_width, int *target_height, std::string *error) {
  return gemma_vision_target_size_for_budget(width, height, kGemmaVisionMaxSoftTokens, target_width, target_height,
                                             error);
}

bool prepare_gemma_vision_inputs_for_budget(const DecodedImage &image,
                                            const std::vector<std::uint16_t> *position_table_f16,
                                            int max_soft_tokens, GemmaVisionPreparedInputs *out,
                                            std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  const char *function_name = max_soft_tokens == kGemmaVisionMaxSoftTokens ? kGemmaVisionFunctionName
                              : max_soft_tokens == kGemmaVisionVideoMaxSoftTokens ? kGemmaVisionVideoFunctionName
                                                                                   : nullptr;
  if (!vision_budget(function_name, max_soft_tokens)) {
    return fail("unsupported vision soft-token budget " + std::to_string(max_soft_tokens) +
                " (supported budgets are 280 images and 140 video frames)");
  }
  if (out == nullptr) return fail("vision prepared inputs output is null");
  if (image.width <= 0 || image.height <= 0 ||
      image.rgb.size() != static_cast<std::size_t>(image.width) * image.height * 3) {
    return fail("decoded image RGB buffer is invalid");
  }
  if (position_table_f16 != nullptr &&
      position_table_f16->size() != static_cast<std::size_t>(kPosRows) * 2 * kHidden) {
    return fail("position_embeddings.f16 must contain 2*1024*768 fp16 values");
  }
  int target_w = 0;
  int target_h = 0;
  std::string size_error;
  if (!gemma_vision_target_size_for_budget(image.width, image.height, max_soft_tokens, &target_w, &target_h,
                                           &size_error)) {
    return fail(size_error);
  }
  const int max_patches = max_soft_tokens * kPoolingKernel * kPoolingKernel;
  const int cols = target_w / kPatchSize;
  const int rows = target_h / kPatchSize;
  const int valid_patches = cols * rows;
  if (cols % kPoolingKernel != 0 || rows % kPoolingKernel != 0 || valid_patches > max_patches ||
      valid_patches % (kPoolingKernel * kPoolingKernel) != 0) {
    return fail("resized dimensions do not produce a valid patch grid");
  }
  const int soft_tokens = valid_patches / (kPoolingKernel * kPoolingKernel);
  if (soft_tokens <= 0 || soft_tokens > max_soft_tokens) {
    return fail(std::string("soft token count exceeds ") + function_name + " budget");
  }

  std::vector<std::uint8_t> resized = resize_bicubic_antialias(image, target_w, target_h);

  GemmaVisionPreparedInputs prepared;
  prepared.resized_width = target_w;
  prepared.resized_height = target_h;
  prepared.patch_cols = cols;
  prepared.patch_rows = rows;
  prepared.valid_patches = valid_patches;
  prepared.soft_tokens = soft_tokens;
  prepared.patches.assign(static_cast<std::size_t>(max_patches) * kHidden, 0.0f);
  prepared.positions.assign(static_cast<std::size_t>(max_patches) * 2, -1.0f);
  prepared.position_embeddings.assign(static_cast<std::size_t>(max_patches) * kHidden, 0.0f);
  prepared.valid.assign(static_cast<std::size_t>(max_patches), 0.0f);
  prepared.pool.assign(static_cast<std::size_t>(max_soft_tokens) * max_patches, 0.0f);
  const float inv255 = 1.0f / 255.0f;
  const float inv9 = 1.0f / 9.0f;
  const int pooled_cols = cols / kPoolingKernel;
  for (int py = 0; py < rows; ++py) {
    for (int px = 0; px < cols; ++px) {
      const int p = py * cols + px;
      prepared.positions[static_cast<std::size_t>(p) * 2] = static_cast<float>(px);
      prepared.positions[static_cast<std::size_t>(p) * 2 + 1] = static_cast<float>(py);
      prepared.valid[static_cast<std::size_t>(p)] = 1.0f;
      const int token_row = (px / kPoolingKernel) + pooled_cols * (py / kPoolingKernel);
      prepared.pool[static_cast<std::size_t>(token_row) * max_patches + p] = inv9;
      float *patch_out = prepared.patches.data() + static_cast<std::size_t>(p) * (kPatchSize * kPatchSize * 3);
      for (int r = 0; r < kPatchSize; ++r) {
        for (int c = 0; c < kPatchSize; ++c) {
          const std::uint8_t *pixel =
              resized.data() +
              (static_cast<std::size_t>(py * kPatchSize + r) * target_w + (px * kPatchSize + c)) * 3;
          float *dst = patch_out + (static_cast<std::size_t>(r) * kPatchSize + c) * 3;
          dst[0] = static_cast<float>(pixel[0]) * inv255;
          dst[1] = static_cast<float>(pixel[1]) * inv255;
          dst[2] = static_cast<float>(pixel[2]) * inv255;
        }
      }
      if (position_table_f16 != nullptr) {
        const std::vector<std::uint16_t> &table = *position_table_f16;
        const std::size_t x_offset = static_cast<std::size_t>(px) * kHidden;
        const std::size_t y_offset = static_cast<std::size_t>(kPosRows + py) * kHidden;
        float *pe = prepared.position_embeddings.data() + static_cast<std::size_t>(p) * kHidden;
        for (int k = 0; k < kHidden; ++k) {
          pe[k] = half_bits_to_float(table[x_offset + static_cast<std::size_t>(k)]) +
                  half_bits_to_float(table[y_offset + static_cast<std::size_t>(k)]);
        }
      }
    }
  }
  *out = std::move(prepared);
  return true;
}

bool prepare_gemma_vision_inputs(const DecodedImage &image,
                                 const std::vector<std::uint16_t> *position_table_f16,
                                 GemmaVisionPreparedInputs *out, std::string *error) {
  return prepare_gemma_vision_inputs_for_budget(image, position_table_f16, kGemmaVisionMaxSoftTokens, out, error);
}

struct GemmaVisionTower::Impl {
  GemmaVisionOptions options;
  GemmaVisionResources resources;
  mutable std::mutex mutex;
  bool loaded = false;
  bool video_loaded = false;
  std::string load_error;
  void *model_handle = nullptr;
  void *video_model_handle = nullptr;
  bool position_loaded = false;
  std::vector<std::uint16_t> position_table;
  GemmaVisionInfo info;
  GemmaVisionInfo video_info;
  struct GeneratedState {
    bool ready = false;
    std::string raw_source_fingerprint;
    std::string root;
    std::string conversion_decision = "not-applicable";
    int conversion_calls = 0;
    double conversion_ms = 0.0;
    std::string conversion_report_path;
  };
  GeneratedState generated;

  // Requires mutex held by caller. Loads the Core ML tower on first call.
  bool ensure_loaded_locked(bool preload, std::string *error);
  // Requires mutex held by caller. For raw official safetensors sources,
  // reuses a validated content-addressed generated package or converts once
  // into a staging directory and publishes it atomically.
  bool ensure_generated_locked(std::string *error);

  ~Impl() {
    if (model_handle != nullptr) {
      GAEGemmaVisionCoreMlHolder *holder = (__bridge_transfer GAEGemmaVisionCoreMlHolder *)model_handle;
      (void)holder;
      model_handle = nullptr;
    }
    if (video_model_handle != nullptr) {
      GAEGemmaVisionCoreMlHolder *holder = (__bridge_transfer GAEGemmaVisionCoreMlHolder *)video_model_handle;
      (void)holder;
      video_model_handle = nullptr;
    }
  }
};

GemmaVisionTower::GemmaVisionTower() : impl_(std::make_unique<Impl>()) {}
GemmaVisionTower::~GemmaVisionTower() = default;

bool GemmaVisionTower::Impl::ensure_generated_locked(std::string *error) {
  auto fail = [&](const std::string &message) {
    load_error = message;
    if (error != nullptr) *error = message;
    return false;
  };
  if (!resources.needs_conversion) return true;
  if (generated.ready) return true;
  using Clock = std::chrono::steady_clock;
  auto elapsed_ms = [](Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  };
  std::string fingerprint = options.mlx_source ? options.mlx_source_fingerprint : options.raw_source_fingerprint;
  if (fingerprint.empty()) {
    CoreMlSourceFingerprint source_fingerprint;
    std::string fingerprint_error;
    const bool computed = options.mlx_source
                              ? compute_gemma_mlx_source_fingerprint(options.model_dir, &source_fingerprint,
                                                                     &fingerprint_error)
                              : compute_gemma_raw_source_fingerprint(options.model_dir, &source_fingerprint,
                                                                     &fingerprint_error);
    if (!computed) {
      return fail(std::string("cannot fingerprint read-only ") +
                  (options.mlx_source ? "MLX multi-tower" : "vision safetensors") + " source: " + fingerprint_error);
    }
    fingerprint = source_fingerprint.sha256;
  }
  if (fingerprint.empty()) return fail("vision source fingerprint is empty");
  const fs::path generated_parent =
      fs::path(options.cache_dir) / (options.mlx_source ? "vision_generated_mlx" : "vision_generated");
  const fs::path root = generated_parent / fingerprint;
  const fs::path final_package = root / kVisionPackageName;
  const fs::path final_position = root / kPositionTableName;
  const fs::path final_report = root / "conversion_report.json";
  auto apply_conversion_paths = [&]() {
    resources.package_path = final_package.string();
    resources.position_embeddings_path = final_position.string();
    info.package_path = final_package.string();
    info.position_embeddings_path = final_position.string();
    video_info.package_path = final_package.string();
    video_info.position_embeddings_path = final_position.string();
  };
  auto apply_conversion_state = [&]() {
    info.raw_source_fingerprint = generated.raw_source_fingerprint;
    info.conversion_decision = generated.conversion_decision;
    info.conversion_calls = generated.conversion_calls;
    info.conversion_ms = generated.conversion_ms;
    info.conversion_report_path = generated.conversion_report_path;
    video_info.raw_source_fingerprint = generated.raw_source_fingerprint;
    video_info.conversion_decision = generated.conversion_decision;
    video_info.conversion_calls = generated.conversion_calls;
    video_info.conversion_ms = generated.conversion_ms;
    video_info.conversion_report_path = generated.conversion_report_path;
  };

  std::string existing_reason;
  if (validate_generated_vision_bundle(root, fingerprint, &existing_reason, nullptr)) {
    generated.ready = true;
    generated.raw_source_fingerprint = fingerprint;
    generated.root = root.string();
    generated.conversion_decision = "cache-hit";
    generated.conversion_calls = 0;
    generated.conversion_ms = 0.0;
    generated.conversion_report_path = final_report.string();
    apply_conversion_paths();
    apply_conversion_state();
    std::fprintf(stderr,
                 "%s: gemma vision native conversion: decision=cache-hit calls=0 raw_source_fingerprint=%s "
                 "package=%s report=%s%s\n",
                 "ghost-ane-embed", fingerprint.c_str(), final_package.string().c_str(), final_report.string().c_str(),
                 options.mlx_source ? " source_mode=mlx-multitower-directory" : "");
    return true;
  }

  std::error_code ec;
  fs::create_directories(generated_parent, ec);
  if (ec) {
    return fail("cannot create vision conversion cache directory '" + generated_parent.string() + "': " + ec.message());
  }
  const fs::path staging = generated_parent / (".staging-" + fingerprint + "-" + std::to_string(::getpid()));
  fs::remove_all(staging, ec);
  std::fprintf(stderr,
               "%s: gemma vision native conversion requested: source=%s raw_source_fingerprint=%s "
               "budgets=vision_140,vision_280 functions=2 staging=%s prior_state=\"%s\"\n",
               "ghost-ane-embed", options.model_dir.c_str(), fingerprint.c_str(), staging.string().c_str(),
               existing_reason.c_str());
  const auto convert_start = Clock::now();
  GemmaVisionConversionReport report;
  std::string convert_error;
  const bool converted =
      options.mlx_source ? generate_gemma_mlx_vision_package(options.model_dir, staging.string(), fingerprint, &report,
                                                             &convert_error)
                         : generate_gemma_vision_coreml_package(options.model_dir, staging.string(), fingerprint,
                                                               &report, &convert_error);
  if (!converted) {
    std::error_code cleanup_ec;
    fs::remove_all(staging, cleanup_ec);
    return fail(convert_error);
  }
  const double convert_ms = elapsed_ms(convert_start);
  std::string staged_reason;
  if (!validate_generated_vision_bundle(staging, fingerprint, &staged_reason, nullptr)) {
    std::error_code cleanup_ec;
    fs::remove_all(staging, cleanup_ec);
    return fail("generated vision cache entry failed validation: " + staged_reason);
  }
  const fs::path backup = fs::path(root.string() + ".old-" + std::to_string(::getpid()));
  const bool had_old = fs::exists(root, ec) && !ec;
  if (had_old) {
    std::error_code backup_ec;
    fs::remove_all(backup, backup_ec);
    fs::rename(root, backup, backup_ec);
    if (backup_ec) {
      std::error_code cleanup_ec;
      fs::remove_all(staging, cleanup_ec);
      return fail("cannot move previous generated vision cache aside at '" + root.string() + "': " + backup_ec.message());
    }
  }
  std::error_code publish_ec;
  fs::rename(staging, root, publish_ec);
  if (publish_ec) {
    std::error_code restore_ec;
    if (had_old) fs::rename(backup, root, restore_ec);
    std::error_code cleanup_ec;
    fs::remove_all(staging, cleanup_ec);
    return fail("cannot publish generated vision cache entry at '" + root.string() + "': " + publish_ec.message());
  }
  if (had_old) {
    std::error_code cleanup_ec;
    fs::remove_all(backup, cleanup_ec);
  }
  generated.ready = true;
  generated.raw_source_fingerprint = fingerprint;
  generated.root = root.string();
  generated.conversion_decision = "generated";
  generated.conversion_calls = 1;
  generated.conversion_ms = convert_ms;
  generated.conversion_report_path = final_report.string();
  apply_conversion_paths();
  apply_conversion_state();
  std::fprintf(stderr,
               "%s: gemma vision native conversion ready: decision=generated calls=1 raw_source_fingerprint=%s "
               "budgets=140,280 functions=2 layers=%d weight_tensors=%llu weight_elements=%llu overflow=%llu "
               "nonfinite=%llu max_abs=%.9g position_table_bytes=%llu ops=%zu blobs=%zu model_bytes=%llu "
               "weight_bytes=%llu conversion_ms=%.3f package=%s report=%s%s\n",
               "ghost-ane-embed", fingerprint.c_str(), report.layers,
               static_cast<unsigned long long>(report.weights.weight_tensors),
               static_cast<unsigned long long>(report.weights.weight_elements),
               static_cast<unsigned long long>(report.weights.overflow_count),
               static_cast<unsigned long long>(report.weights.nonfinite_count), report.weights.max_abs,
               static_cast<unsigned long long>(report.position_table_bytes), report.operation_count,
               report.weight_blob_count, static_cast<unsigned long long>(report.model_bytes),
               static_cast<unsigned long long>(report.weight_bytes), convert_ms, final_package.string().c_str(),
               final_report.string().c_str(),
               options.mlx_source
                   ? (" source_mode=" + report.source_mode + " source_dtype=" + report.source_dtype +
                      " quantized_modules=" + std::to_string(report.quantized_modules) +
                      " high_precision_modules=" + std::to_string(report.high_precision_modules)).c_str()
                   : "");
  return true;
}

bool GemmaVisionTower::Impl::ensure_loaded_locked(bool preload, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    load_error = message;
    if (options.metrics != nullptr) options.metrics->set_modality_tower("vision", "unloaded", true);
    return false;
  };
  if (loaded) return true;
    using Clock = std::chrono::steady_clock;
    auto elapsed_ms = [](Clock::time_point start) {
      return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };
    const auto total_start = Clock::now();
    std::fprintf(stderr, "%s: gemma vision tower %s: state=unloaded -> loading function=%s package=%s\n",
                 "ghost-ane-embed", preload ? "preload requested" : "lazy load requested", kGemmaVisionFunctionName,
                 resources.package_path.c_str());
    if (options.metrics != nullptr) options.metrics->set_modality_tower("vision", "loading", true);
    if (!ensure_generated_locked(error)) {
      return fail(load_error.empty() ? std::string("vision safetensors conversion failed") : load_error);
    }
    std::string table_error;
    if (!read_position_table(resources.position_embeddings_path, &position_table, &table_error)) {
      load_error = table_error;
      return fail(table_error);
    }
    CoreMlCacheConfig config;
    config.model_name = "embeddinggemma-2-vision";
    config.function_name = kGemmaVisionFunctionName;
    constexpr int kSoftTokens = kGemmaVisionMaxSoftTokens;
    constexpr int kMaxPatches = kSoftTokens * kPoolingKernel * kPoolingKernel;
    config.bucket_tokens = kSoftTokens;
    config.compute_units = "cpuAndNeuralEngine";
    config.profile = "fp16";
    config.requested_quant = options.requested_quant.empty() ? "original" : options.requested_quant;
    NSString *os_version = [[NSProcessInfo processInfo] operatingSystemVersionString];
    config.os_version = os_version != nil ? std::string(os_version.UTF8String) : "";
    CoreMlSourceFingerprint source;
    std::string fingerprint_error;
    if (!compute_vision_source_fingerprint(resources.package_path, resources.position_embeddings_path,
                                          &source, &fingerprint_error)) {
      load_error = fingerprint_error;
      return fail(fingerprint_error);
    }
    const std::string cache_key = compute_coreml_cache_key(source, config);
    const CoreMlCachePaths cache_paths = coreml_cache_paths(options.cache_dir, cache_key);
    info.cache_key = cache_key;
    info.cache_source_fingerprint = source.sha256;
    info.cache_manifest_path = cache_paths.manifest_path;
    const std::string artifact_path = cache_paths.artifact_dir;
    MLModelConfiguration *configuration = [[MLModelConfiguration alloc] init];
    configuration.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    configuration.functionName = @"vision_280";
    configuration.modelDisplayName = @"GhostAneEmbed Gemma vision_280";
    NSString *compiled_ns = [NSString stringWithUTF8String:artifact_path.c_str()];

    const auto validate_start = Clock::now();
    std::string reason;
    const CoreMlCacheValidation validation =
        validate_coreml_cache_entry(cache_paths, source, config, &reason);
    info.cache_validate_ms = elapsed_ms(validate_start);
    std::string decision = validation == CoreMlCacheValidation::kHit
                               ? "hit"
                               : (validation == CoreMlCacheValidation::kMiss ? "miss" : "invalid");
    std::string action = validation == CoreMlCacheValidation::kHit ? "load" : "compile";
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
        reason = "cached vision Core ML model load failed despite valid manifest: " + cached_error;
      }
    }
    if (model == nil) {
      std::string staging_path;
      std::string cache_error;
      if (!prepare_coreml_staging_path(cache_paths, &staging_path, &cache_error)) {
        load_error = cache_error.empty() ? "cannot prepare vision Core ML cache staging directory" : cache_error;
        return fail(load_error);
      }
      const auto compile_start = Clock::now();
      ++compile_calls;
      std::string compile_error;
      const bool compiled = compile_package_into(
          [NSString stringWithUTF8String:resources.package_path.c_str()], staging_path, &compile_error);
      compile_ms = elapsed_ms(compile_start);
      if (!compiled) {
        discard_coreml_staging(staging_path);
        load_error = compile_error + " (cache entry '" + cache_paths.entry_dir + "')";
        return fail(load_error);
      }
      CoreMlCacheManifest manifest;
      if (!build_coreml_cache_manifest(source, config, staging_path, &manifest, &cache_error)) {
        discard_coreml_staging(staging_path);
        load_error = "cannot record compiled vision Core ML cache manifest: " + cache_error;
        return fail(load_error);
      }
      if (!publish_coreml_cache_entry(cache_paths, staging_path, manifest, &cache_error)) {
        discard_coreml_staging(staging_path);
        load_error = cache_error.empty() ? "cannot publish compiled vision Core ML cache entry" : cache_error;
        return fail(load_error);
      }
      const auto load_start = Clock::now();
      model = load_model_from_compiled(compiled_ns, configuration, &cached_error);
      load_ms = elapsed_ms(load_start);
      if (model == nil) {
        load_error = "failed to load vision_280 from '" + artifact_path + "' after compiling: " + cached_error;
        return fail(load_error);
      }
    }
    GAEGemmaVisionCoreMlHolder *holder = [[GAEGemmaVisionCoreMlHolder alloc] init];
    holder.model = model;
    model_handle = (__bridge_retained void *)holder;
    auto discard_loaded_model = [this]() {
      if (model_handle == nullptr) return;
      @autoreleasepool {
        GAEGemmaVisionCoreMlHolder *loaded_holder =
            (__bridge_transfer GAEGemmaVisionCoreMlHolder *)model_handle;
        model_handle = nullptr;
        loaded_holder.model = nil;
      }
    };

    MLModelDescription *description = model.modelDescription;
    std::string description_error;
    if (!check_multi_array_feature(description.inputDescriptionsByName[@"patches"], "patches",
                                   {1, kMaxPatches, kHidden}, MLMultiArrayDataTypeFloat16, &description_error) ||
        !check_multi_array_feature(description.inputDescriptionsByName[@"positions"], "positions",
                                   {1, kMaxPatches, 2}, MLMultiArrayDataTypeFloat16, &description_error) ||
        !check_multi_array_feature(description.inputDescriptionsByName[@"pool"], "pool",
                                   {kSoftTokens, kMaxPatches}, MLMultiArrayDataTypeFloat16, &description_error) ||
        !check_multi_array_feature(description.inputDescriptionsByName[@"valid"], "valid",
                                   {1, kMaxPatches}, MLMultiArrayDataTypeFloat16, &description_error) ||
        !check_multi_array_feature(description.inputDescriptionsByName[@"position_embeddings"],
                                   "position_embeddings", {1, kMaxPatches, kHidden},
                                   MLMultiArrayDataTypeFloat16, &description_error) ||
        !check_multi_array_feature(description.outputDescriptionsByName[@"image_tokens"], "image_tokens",
                                   {1, kSoftTokens, kTextHidden}, MLMultiArrayDataTypeFloat16, &description_error)) {
      load_error = description_error;
      discard_loaded_model();
      return fail(description_error);
    }
    std::string plan_error;
    if (!inspect_compute_plan_with_retry([NSURL fileURLWithPath:compiled_ns], configuration,
                                         kGemmaVisionFunctionName, &info, &plan_error)) {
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
    if (options.metrics != nullptr) options.metrics->set_modality_tower("vision", "loaded", true);
    std::fprintf(stderr,
                 "%s: gemma vision tower ready: state=%s function=vision_280 profile=fp16 "
                 "compute_units=cpuAndNeuralEngine cache_decision=%s cache_action=%s key=%s manifest=%s artifact=%s "
                 "validate_ms=%.3f compile_ms=%.3f load_ms=%.3f total_ms=%.3f compile_calls=%d "
                 "conversion_decision=%s conversion_calls=%d conversion_ms=%.3f reason=\"%s\"\n",
                 "ghost-ane-embed", preload ? "preloaded" : "lazy-loaded", decision.c_str(), action.c_str(), cache_key.c_str(),
                 cache_paths.manifest_path.c_str(),
                 artifact_path.c_str(), info.cache_validate_ms, compile_ms, load_ms, info.cache_total_ms,
                 compile_calls, info.conversion_decision.c_str(), info.conversion_calls, info.conversion_ms,
                 reason.c_str());
    std::fprintf(stderr, "%s: %s\n", "ghost-ane-embed", info.compute_plan_summary.c_str());
  return true;
}

std::unique_ptr<GemmaVisionTower> GemmaVisionTower::create(const GemmaVisionOptions &options,
                                                           const GemmaVisionResources &resources,
                                                           std::string *error) {
  if (!resources.available) {
    if (error) *error = "vision resources are not available";
    return nullptr;
  }
  if (options.cache_dir.empty()) {
    if (error) *error = "vision tower requires a cache directory";
    return nullptr;
  }
  auto tower = std::unique_ptr<GemmaVisionTower>(new GemmaVisionTower());
  tower->impl_->options = options;
  tower->impl_->resources = resources;
  tower->impl_->info.loaded = false;
  tower->impl_->info.package_path = resources.package_path;
  tower->impl_->info.position_embeddings_path = resources.position_embeddings_path;
  tower->impl_->video_info.loaded = false;
  tower->impl_->video_info.package_path = resources.package_path;
  tower->impl_->video_info.position_embeddings_path = resources.position_embeddings_path;
  tower->impl_->video_info.function_name = kGemmaVisionVideoFunctionName;
  return tower;
}

bool GemmaVisionTower::loaded() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->loaded;
}

bool GemmaVisionTower::preload(std::string *error) {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->ensure_loaded_locked(true, error);
}

bool GemmaVisionTower::unload(std::string *error) {
  (void)error;
  std::lock_guard<std::mutex> lock(impl_->mutex);
  @autoreleasepool {
    if (impl_->model_handle != nullptr) {
      GAEGemmaVisionCoreMlHolder *holder =
          (__bridge_transfer GAEGemmaVisionCoreMlHolder *)impl_->model_handle;
      impl_->model_handle = nullptr;
      holder.model = nil;
      impl_->loaded = false;
      impl_->info.loaded = false;
    }
    if (impl_->video_model_handle != nullptr) {
      GAEGemmaVisionCoreMlHolder *holder =
          (__bridge_transfer GAEGemmaVisionCoreMlHolder *)impl_->video_model_handle;
      impl_->video_model_handle = nullptr;
      holder.model = nil;
      impl_->video_loaded = false;
      impl_->video_info.loaded = false;
    }
  }
  impl_->position_table.clear();
  impl_->position_table.shrink_to_fit();
  impl_->position_loaded = false;
  return true;
}

bool GemmaVisionTower::video_loaded() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->video_loaded;
}

const GemmaVisionInfo &GemmaVisionTower::info() const { return impl_->info; }
const GemmaVisionInfo &GemmaVisionTower::video_info() const { return impl_->video_info; }

bool GemmaVisionTower::encode_image(const DecodedImage &image, std::vector<float> *out_tokens,
                                    int *out_soft_tokens, std::string *error) {
  return encode_with_budget(image, kGemmaVisionMaxSoftTokens, out_tokens, out_soft_tokens, error);
}

bool GemmaVisionTower::encode_video_frame(const DecodedImage &image, std::vector<float> *out_tokens,
                                          int *out_soft_tokens, std::string *error) {
  return encode_with_budget(image, kGemmaVisionVideoMaxSoftTokens, out_tokens, out_soft_tokens, error);
}

bool GemmaVisionTower::encode_with_budget(const DecodedImage &image, int max_soft_tokens, std::vector<float> *out_tokens,
                                          int *out_soft_tokens, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  const char *function_name =
      max_soft_tokens == kGemmaVisionMaxSoftTokens
          ? kGemmaVisionFunctionName
          : (max_soft_tokens == kGemmaVisionVideoMaxSoftTokens ? kGemmaVisionVideoFunctionName : nullptr);
  if (!vision_budget(function_name, max_soft_tokens)) {
    return fail("unsupported vision soft-token budget " + std::to_string(max_soft_tokens));
  }
  const int max_patches = max_soft_tokens * kPoolingKernel * kPoolingKernel;
  std::lock_guard<std::mutex> lock(impl_->mutex);
  GemmaVisionInfo &info = max_soft_tokens == kGemmaVisionMaxSoftTokens ? impl_->info : impl_->video_info;
  void *&model_handle = max_soft_tokens == kGemmaVisionMaxSoftTokens ? impl_->model_handle : impl_->video_model_handle;
  bool &budget_loaded = max_soft_tokens == kGemmaVisionMaxSoftTokens ? impl_->loaded : impl_->video_loaded;
  if (max_soft_tokens == kGemmaVisionMaxSoftTokens) {
    if (!impl_->ensure_loaded_locked(false, error)) return false;
  } else if (!budget_loaded) {
    using Clock = std::chrono::steady_clock;
    auto elapsed_ms = [](Clock::time_point start) {
      return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };
    const auto total_start = Clock::now();
    std::fprintf(stderr, "%s: gemma vision tower lazy load requested: state=unloaded -> loading function=%s package=%s\n",
                 "ghost-ane-embed", function_name, impl_->resources.package_path.c_str());
    if (!impl_->ensure_generated_locked(error)) return false;
    if (!impl_->position_loaded) {
      std::string table_error;
      if (!read_position_table(impl_->resources.position_embeddings_path, &impl_->position_table, &table_error)) {
        impl_->load_error = table_error;
        return fail(table_error);
      }
      impl_->position_loaded = true;
    }
    CoreMlCacheConfig config;
    config.model_name = "embeddinggemma-2-vision";
    config.function_name = function_name;
    config.bucket_tokens = static_cast<std::size_t>(max_soft_tokens);
    config.compute_units = "cpuAndNeuralEngine";
    config.profile = "fp16";
    config.requested_quant = impl_->options.requested_quant.empty() ? "original" : impl_->options.requested_quant;
    NSString *os_version = [[NSProcessInfo processInfo] operatingSystemVersionString];
    config.os_version = os_version != nil ? std::string(os_version.UTF8String) : "";
    CoreMlSourceFingerprint source;
    std::string fingerprint_error;
    if (!compute_vision_source_fingerprint(impl_->resources.package_path, impl_->resources.position_embeddings_path,
                                          &source, &fingerprint_error)) {
      impl_->load_error = fingerprint_error;
      return fail(fingerprint_error);
    }
    const std::string cache_key = compute_coreml_cache_key(source, config);
    const CoreMlCachePaths cache_paths = coreml_cache_paths(impl_->options.cache_dir, cache_key);
    info.cache_key = cache_key;
    info.cache_source_fingerprint = source.sha256;
    info.cache_manifest_path = cache_paths.manifest_path;
    const std::string artifact_path = cache_paths.artifact_dir;
    MLModelConfiguration *configuration = [[MLModelConfiguration alloc] init];
    configuration.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    configuration.functionName = [NSString stringWithUTF8String:function_name];
    configuration.modelDisplayName = [NSString stringWithFormat:@"GhostAneEmbed Gemma %s", function_name];
    NSString *compiled_ns = [NSString stringWithUTF8String:artifact_path.c_str()];

    const auto validate_start = Clock::now();
    std::string reason;
    const CoreMlCacheValidation validation =
        validate_coreml_cache_entry(cache_paths, source, config, &reason);
    info.cache_validate_ms = elapsed_ms(validate_start);
    std::string decision = validation == CoreMlCacheValidation::kHit
                               ? "hit"
                               : (validation == CoreMlCacheValidation::kMiss ? "miss" : "invalid");
    std::string action = validation == CoreMlCacheValidation::kHit ? "load" : "compile";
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
        reason = "cached vision Core ML model load failed despite valid manifest: " + cached_error;
      }
    }
    if (model == nil) {
      std::string staging_path;
      std::string cache_error;
      if (!prepare_coreml_staging_path(cache_paths, &staging_path, &cache_error)) {
        impl_->load_error = cache_error.empty() ? "cannot prepare vision Core ML cache staging directory" : cache_error;
        return fail(impl_->load_error);
      }
      const auto compile_start = Clock::now();
      ++compile_calls;
      std::string compile_error;
      const bool compiled = compile_package_into(
          [NSString stringWithUTF8String:impl_->resources.package_path.c_str()], staging_path, &compile_error);
      compile_ms = elapsed_ms(compile_start);
      if (!compiled) {
        discard_coreml_staging(staging_path);
        impl_->load_error = compile_error + " (cache entry '" + cache_paths.entry_dir + "')";
        return fail(impl_->load_error);
      }
      CoreMlCacheManifest manifest;
      if (!build_coreml_cache_manifest(source, config, staging_path, &manifest, &cache_error)) {
        discard_coreml_staging(staging_path);
        impl_->load_error = "cannot record compiled vision Core ML cache manifest: " + cache_error;
        return fail(impl_->load_error);
      }
      if (!publish_coreml_cache_entry(cache_paths, staging_path, manifest, &cache_error)) {
        discard_coreml_staging(staging_path);
        impl_->load_error = cache_error.empty() ? "cannot publish compiled vision Core ML cache entry" : cache_error;
        return fail(impl_->load_error);
      }
      const auto load_start = Clock::now();
      model = load_model_from_compiled(compiled_ns, configuration, &cached_error);
      load_ms = elapsed_ms(load_start);
      if (model == nil) {
        impl_->load_error = std::string("failed to load ") + function_name + " from '" + artifact_path +
                            "' after compiling: " + cached_error;
        return fail(impl_->load_error);
      }
    }
    GAEGemmaVisionCoreMlHolder *holder = [[GAEGemmaVisionCoreMlHolder alloc] init];
    holder.model = model;
    model_handle = (__bridge_retained void *)holder;
    auto discard_budget_model = [&]() {
      if (model_handle == nullptr) return;
      @autoreleasepool {
        GAEGemmaVisionCoreMlHolder *loaded_holder =
            (__bridge_transfer GAEGemmaVisionCoreMlHolder *)model_handle;
        model_handle = nullptr;
        loaded_holder.model = nil;
      }
    };

    MLModelDescription *description = model.modelDescription;
    std::string description_error;
    if (!check_multi_array_feature(description.inputDescriptionsByName[@"patches"], "patches",
                                   {1, max_patches, kHidden}, MLMultiArrayDataTypeFloat16, &description_error) ||
        !check_multi_array_feature(description.inputDescriptionsByName[@"positions"], "positions",
                                   {1, max_patches, 2}, MLMultiArrayDataTypeFloat16, &description_error) ||
        !check_multi_array_feature(description.inputDescriptionsByName[@"pool"], "pool",
                                   {max_soft_tokens, max_patches}, MLMultiArrayDataTypeFloat16, &description_error) ||
        !check_multi_array_feature(description.inputDescriptionsByName[@"valid"], "valid",
                                   {1, max_patches}, MLMultiArrayDataTypeFloat16, &description_error) ||
        !check_multi_array_feature(description.inputDescriptionsByName[@"position_embeddings"],
                                   "position_embeddings", {1, max_patches, kHidden},
                                   MLMultiArrayDataTypeFloat16, &description_error) ||
        !check_multi_array_feature(description.outputDescriptionsByName[@"image_tokens"], "image_tokens",
                                   {1, max_soft_tokens, kTextHidden}, MLMultiArrayDataTypeFloat16, &description_error)) {
      impl_->load_error = description_error;
      discard_budget_model();
      return fail(description_error);
    }
    std::string plan_error;
    if (!inspect_compute_plan_with_retry([NSURL fileURLWithPath:compiled_ns], configuration, function_name, &info,
                                         &plan_error)) {
      impl_->load_error = plan_error;
      discard_budget_model();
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
    budget_loaded = true;
    if (impl_->options.metrics != nullptr) impl_->options.metrics->set_modality_tower("vision", "loaded", true);
    std::fprintf(stderr,
                 "%s: gemma vision tower ready: state=lazy-loaded function=%s profile=fp16 "
                 "compute_units=cpuAndNeuralEngine cache_decision=%s cache_action=%s key=%s manifest=%s artifact=%s "
                 "validate_ms=%.3f compile_ms=%.3f load_ms=%.3f total_ms=%.3f compile_calls=%d "
                 "conversion_decision=%s conversion_calls=%d conversion_ms=%.3f reason=\"%s\"\n",
                 "ghost-ane-embed", function_name, decision.c_str(), action.c_str(), cache_key.c_str(),
                 cache_paths.manifest_path.c_str(), artifact_path.c_str(), info.cache_validate_ms, compile_ms, load_ms,
                 info.cache_total_ms, compile_calls, info.conversion_decision.c_str(), info.conversion_calls,
                 info.conversion_ms, reason.c_str());
    std::fprintf(stderr, "%s: %s\n", "ghost-ane-embed", info.compute_plan_summary.c_str());
  }
  using Clock = std::chrono::steady_clock;
  const auto preprocess_start = Clock::now();
  GemmaVisionPreparedInputs prepared;
  std::string preprocess_error;
  if (!prepare_gemma_vision_inputs_for_budget(image, &impl_->position_table, max_soft_tokens, &prepared,
                                              &preprocess_error)) {
    return fail("image preprocessing failed: " + preprocess_error);
  }
  info.last_preprocess_ms = std::chrono::duration<double, std::milli>(Clock::now() - preprocess_start).count();

  @autoreleasepool {
    GAEGemmaVisionCoreMlHolder *holder = (__bridge GAEGemmaVisionCoreMlHolder *)model_handle;
    MLModel *model = holder.model;
    if (model == nil) return fail("vision Core ML model is no longer available");
    NSError *alloc_error = nil;
    MLMultiArray *patches = [[MLMultiArray alloc] initWithShape:@[ @1, @(max_patches), @768 ]
                                                       dataType:MLMultiArrayDataTypeFloat16
                                                          error:&alloc_error];
    MLMultiArray *positions = [[MLMultiArray alloc] initWithShape:@[ @1, @(max_patches), @2 ]
                                                         dataType:MLMultiArrayDataTypeFloat16
                                                            error:&alloc_error];
    MLMultiArray *pool = [[MLMultiArray alloc] initWithShape:@[ @(max_soft_tokens), @(max_patches) ]
                                                    dataType:MLMultiArrayDataTypeFloat16
                                                       error:&alloc_error];
    MLMultiArray *valid = [[MLMultiArray alloc] initWithShape:@[ @1, @(max_patches) ]
                                                     dataType:MLMultiArrayDataTypeFloat16
                                                        error:&alloc_error];
    MLMultiArray *position_embeddings = [[MLMultiArray alloc] initWithShape:@[ @1, @(max_patches), @768 ]
                                                                    dataType:MLMultiArrayDataTypeFloat16
                                                                       error:&alloc_error];
    if (patches == nil || positions == nil || pool == nil || valid == nil || position_embeddings == nil) {
      return fail("cannot allocate vision Core ML input arrays: " + ns_error(alloc_error));
    }
    auto fill = [](MLMultiArray *array, const std::vector<float> &source, std::size_t cols) {
      [array getMutableBytesWithHandler:^(void *mutableBytes, NSInteger size, NSArray<NSNumber *> *strides) {
        (void)size;
        __fp16 *base = static_cast<__fp16 *>(mutableBytes);
        const NSInteger d1 = strides[1].integerValue;
        const NSInteger d2 = strides[2].integerValue;
        const std::size_t rows = source.size() / cols;
        for (std::size_t r = 0; r < rows; ++r) {
          for (std::size_t c = 0; c < cols; ++c) {
            base[static_cast<NSInteger>(r) * d1 + static_cast<NSInteger>(c) * d2] =
                static_cast<__fp16>(source[r * cols + c]);
          }
        }
      }];
    };
    [valid getMutableBytesWithHandler:^(void *mutableBytes, NSInteger size, NSArray<NSNumber *> *strides) {
      (void)size;
      (void)strides;
      __fp16 *base = static_cast<__fp16 *>(mutableBytes);
      for (std::size_t i = 0; i < prepared.valid.size(); ++i) base[i] = static_cast<__fp16>(prepared.valid[i]);
    }];
    auto fill_2d_flat = [](MLMultiArray *array, const std::vector<float> &source, std::size_t rows, std::size_t cols) {
      [array getMutableBytesWithHandler:^(void *mutableBytes, NSInteger size, NSArray<NSNumber *> *strides) {
        (void)size;
        __fp16 *base = static_cast<__fp16 *>(mutableBytes);
        for (std::size_t r = 0; r < rows; ++r) {
          for (std::size_t c = 0; c < cols; ++c) {
            base[r * strides[0].integerValue + c * strides[1].integerValue] =
                static_cast<__fp16>(source[r * cols + c]);
          }
        }
      }];
    };
    [positions getMutableBytesWithHandler:^(void *mutableBytes, NSInteger size, NSArray<NSNumber *> *strides) {
      (void)size;
      __fp16 *base = static_cast<__fp16 *>(mutableBytes);
      const NSInteger d1 = strides[1].integerValue;
      const NSInteger d2 = strides[2].integerValue;
      for (int r = 0; r < max_patches; ++r) {
        for (int c = 0; c < 2; ++c) {
          base[static_cast<NSInteger>(r) * d1 + static_cast<NSInteger>(c) * d2] =
              static_cast<__fp16>(prepared.positions[static_cast<std::size_t>(r) * 2 + c]);
        }
      }
    }];
    fill_2d_flat(pool, prepared.pool, static_cast<std::size_t>(max_soft_tokens), static_cast<std::size_t>(max_patches));
    fill(patches, prepared.patches, kHidden);
    fill(position_embeddings, prepared.position_embeddings, kHidden);

    NSDictionary<NSString *, id> *features = @{
      @"patches" : patches,
      @"positions" : positions,
      @"pool" : pool,
      @"valid" : valid,
      @"position_embeddings" : position_embeddings
    };
    NSError *provider_error = nil;
    MLDictionaryFeatureProvider *provider =
        [[MLDictionaryFeatureProvider alloc] initWithDictionary:features error:&provider_error];
    if (provider == nil) return fail("cannot build vision Core ML input provider: " + ns_error(provider_error));
    const auto inference_start = Clock::now();
    NSError *prediction_error = nil;
    id<MLFeatureProvider> output = [model predictionFromFeatures:provider error:&prediction_error];
    info.last_vision_ms = std::chrono::duration<double, std::milli>(Clock::now() - inference_start).count();
    if (output == nil) return fail(std::string("Core ML ") + function_name + " prediction failed: " + ns_error(prediction_error));
    MLFeatureValue *feature_value = [output featureValueForName:@"image_tokens"];
    MLMultiArray *image_tokens = feature_value.multiArrayValue;
    if (image_tokens == nil || image_tokens.dataType != MLMultiArrayDataTypeFloat16 ||
        image_tokens.shape.count != 3 || image_tokens.shape[0].integerValue != 1 ||
        image_tokens.shape[1].integerValue != max_soft_tokens || image_tokens.shape[2].integerValue != kTextHidden) {
      return fail(std::string("Core ML ") + function_name + " returned an unexpected image_tokens feature");
    }
    const int soft_tokens = prepared.soft_tokens;
    std::vector<float> tokens(static_cast<std::size_t>(soft_tokens) * kTextHidden, 0.0f);
    const NSInteger row_stride = image_tokens.strides[1].integerValue;
    const NSInteger col_stride = image_tokens.strides[2].integerValue;
    float *sink = tokens.data();
    [image_tokens getBytesWithHandler:^(const void *bytes, NSInteger size) {
      (void)size;
      const __fp16 *base = static_cast<const __fp16 *>(bytes);
      for (int r = 0; r < soft_tokens; ++r) {
        for (int c = 0; c < kTextHidden; ++c) {
          sink[static_cast<std::size_t>(r) * kTextHidden + c] =
              static_cast<float>(base[static_cast<NSInteger>(r) * row_stride + static_cast<NSInteger>(c) * col_stride]);
        }
      }
    }];
    for (const float value : tokens) {
      if (!std::isfinite(value)) {
        return fail(std::string("Core ML ") + function_name + " returned a non-finite image token value");
      }
    }
    if (out_tokens) *out_tokens = std::move(tokens);
    if (out_soft_tokens) *out_soft_tokens = soft_tokens;
    ++info.loaded_images;
    return true;
  }
}

}  // namespace ghostane
