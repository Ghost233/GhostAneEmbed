#include "gemma_embedding.h"

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "tokenizer.h"
#include "wemm_weights.h"

// Small ARC holder keeps the Objective-C model reference out of the C++ header.
@interface GAEGemmaCoreMlHolder : NSObject
@property(nonatomic, strong) MLModel *model;
@end
@implementation GAEGemmaCoreMlHolder
@end

namespace ghostane {
namespace {

constexpr std::size_t kBucketTokens = 64;
constexpr std::size_t kHiddenSize = 512;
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

bool compile_package_into(NSString *package_path, const std::string &destination, std::string *error) {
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
  const std::filesystem::path destination_path(destination);
  std::filesystem::create_directories(destination_path.parent_path(), ec);
  if (ec) {
    if (error) *error = "cannot create cache directory '" + destination_path.parent_path().string() + "': " + ec.message();
    return false;
  }
  const std::string staged = destination + ".tmp-" + std::to_string(static_cast<long>(::getpid()));
  std::filesystem::remove_all(staged, ec);
  NSFileManager *manager = [NSFileManager defaultManager];
  NSError *copy_error = nil;
  if (![manager copyItemAtURL:compiled_url toURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:staged.c_str()]]
                          error:&copy_error]) {
    if (error) *error = "cannot cache compiled Core ML model: " + ns_error(copy_error);
    std::filesystem::remove_all(staged, ec);
    return false;
  }
  std::filesystem::remove_all(destination_path, ec);
  ec.clear();
  std::filesystem::rename(staged, destination_path, ec);
  if (ec) {
    if (error) *error = "cannot publish compiled Core ML model at '" + destination + "': " + ec.message();
    std::filesystem::remove_all(staged, ec);
    return false;
  }
  return true;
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

bool inspect_compute_plan(NSURL *compiled_url, MLModelConfiguration *configuration, GemmaEmbeddingInfo *info,
                          std::string *error) {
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
  MLModelStructureProgramFunction *function = program.functions[@"embed_64"];
  if (function == nil) {
    if (error) *error = "Core ML package does not provide the embed_64 function";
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
  std::string summary = "compute plan: function=embed_64 ops=" + std::to_string(total_ops);
  for (const auto &entry : devices) {
    char buffer[96];
    std::snprintf(buffer, sizeof(buffer), " ops=%zu weight=%.6f", entry.second.first, entry.second.second);
    summary += "; " + entry.first + buffer;
  }
  info->compute_plan_summary = summary;
  return true;
}

float bf16_to_float(std::uint16_t bits) {
  const std::uint32_t widened = static_cast<std::uint32_t>(bits) << 16;
  float value = 0.0f;
  std::memcpy(&value, &widened, sizeof(value));
  return value;
}

}  // namespace

struct GemmaEmbeddingEngine::Impl {
  std::shared_ptr<const GemmaTokenizer> tokenizer;
  void *model_handle = nullptr;
  const std::uint16_t *embedding_table = nullptr;
  void *table_mapping = MAP_FAILED;
  std::size_t table_mapping_size = 0;
  GemmaEmbeddingInfo info;
  ModelMetadata metadata;

  ~Impl() {
    if (table_mapping != MAP_FAILED && table_mapping != nullptr) {
      ::munmap(table_mapping, table_mapping_size);
      table_mapping = nullptr;
      embedding_table = nullptr;
    }
    if (model_handle != nullptr) {
      GAEGemmaCoreMlHolder *holder = (__bridge_transfer GAEGemmaCoreMlHolder *)model_handle;
      (void)holder;
      model_handle = nullptr;
    }
  }
};

GemmaEmbeddingEngine::GemmaEmbeddingEngine() : impl_(std::make_unique<Impl>()) {}
GemmaEmbeddingEngine::~GemmaEmbeddingEngine() = default;

bool validate_gemma_model_directory(const std::string &model_dir, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  std::error_code ec;
  const std::filesystem::path root(model_dir);
  if (!std::filesystem::is_directory(root, ec)) {
    return fail("'" + model_dir + "' is not a directory");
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

  @autoreleasepool {
    auto engine = std::shared_ptr<GemmaEmbeddingEngine>(new GemmaEmbeddingEngine());
    Impl &impl = *engine->impl_;
    const std::string root = options.model_dir;
    const std::string package_path = root + "/" + kPackageDirName;

    std::string tokenizer_error;
    impl.tokenizer = GemmaTokenizer::load_from_tokenizer_json(root + "/tokenizer.json", &tokenizer_error);
    if (!impl.tokenizer) return fail(tokenizer_error);

    const std::string table_path = root + "/embeddings.bf16";
    const int fd = ::open(table_path.c_str(), O_RDONLY);
    if (fd < 0) {
      return fail("cannot open '" + table_path + "': " + std::strerror(errno));
    }
    struct stat table_stat {};
    if (::fstat(fd, &table_stat) != 0 || static_cast<std::uint64_t>(table_stat.st_size) != kEmbeddingTableBytes) {
      ::close(fd);
      return fail("'" + table_path + "' does not have the expected " + std::to_string(kEmbeddingTableBytes) +
                  " bytes");
    }
    void *mapping = ::mmap(nullptr, static_cast<std::size_t>(table_stat.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapping == MAP_FAILED) {
      return fail("cannot map '" + table_path + "': " + std::strerror(errno));
    }
    impl.table_mapping = mapping;
    impl.table_mapping_size = static_cast<std::size_t>(table_stat.st_size);
    impl.embedding_table = static_cast<const std::uint16_t *>(mapping);

    // Compile into a content-addressed cache directory; the source model
    // directory is only ever read.
    const std::string manifest_sha = sha256_file(package_path + "/Manifest.json");
    const std::string model_sha = sha256_file(package_path + "/Data/com.apple.CoreML/model.mlmodel");
    const std::string weight_sha = sha256_file(package_path + "/Data/com.apple.CoreML/weights/weight.bin");
    // The read-only source fingerprint covers the Core ML package files, the
    // external embedding table and the tokenizer that define the vector space.
    const std::string embeddings_sha = sha256_file(table_path);
    const std::string tokenizer_sha = sha256_file(root + "/tokenizer.json");
    impl.metadata.model = kModelName;
    impl.metadata.context_length = kBucketTokens;
    impl.metadata.modalities = {"text"};
    impl.metadata.default_dimensions = kEmbeddingDim;
    impl.metadata.mrl_dimensions = {128, 256, 512, 768};
    impl.metadata.normalization = "l2";
    impl.metadata.profile = "fp16";
    impl.metadata.compute_units = "cpuAndNeuralEngine";
    impl.metadata.function_name = kFunctionName;
    impl.metadata.bucket_tokens = kBucketTokens;
    impl.metadata.weight_source_files = {
        {"EmbeddingGemma2Text.mlpackage/Manifest.json", manifest_sha},
        {"EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel", model_sha},
        {"EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/weights/weight.bin", weight_sha},
        {"embeddings.bf16", embeddings_sha},
        {"tokenizer.json", tokenizer_sha},
    };
    impl.metadata.weight_source_sha256 = compute_weight_source_sha256(impl.metadata.weight_source_files);
    NSString *os_version = [[NSProcessInfo processInfo] operatingSystemVersionString];
    const std::string cache_key = sha256_bytes("GhostAneEmbed|coreml-cache-v1|embed_64|cpuAndNeuralEngine|" +
                                               manifest_sha + "|" + model_sha + "|" + weight_sha + "|" +
                                               (os_version != nil ? std::string(os_version.UTF8String) : ""));
    std::error_code ec;
    const std::filesystem::path cache_root = std::filesystem::path(options.cache_dir) / "coreml" / cache_key;
    std::filesystem::create_directories(cache_root, ec);
    if (ec) {
      return fail("cannot create cache directory '" + cache_root.string() + "': " + ec.message());
    }
    const std::string compiled_path = (cache_root / "EmbeddingGemma2Text.mlmodelc").string();
    impl.info.package_path = package_path;
    impl.info.compiled_model_path = compiled_path;
    impl.info.model_name = kModelName;
    impl.info.function_name = kFunctionName;
    impl.info.bucket_tokens = kBucketTokens;

    MLModelConfiguration *configuration = [[MLModelConfiguration alloc] init];
    configuration.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    configuration.functionName = @"embed_64";
    configuration.modelDisplayName = @"GhostAneEmbed Gemma embed_64";
    NSString *compiled_ns = [NSString stringWithUTF8String:compiled_path.c_str()];
    NSFileManager *manager = [NSFileManager defaultManager];
    MLModel *model = nil;
    std::string cached_error;
    if ([manager fileExistsAtPath:compiled_ns]) {
      model = load_model_from_compiled(compiled_ns, configuration, &cached_error);
    }
    if (model == nil) {
      std::string compile_error;
      if (!compile_package_into([NSString stringWithUTF8String:package_path.c_str()], compiled_path, &compile_error)) {
        return fail(cached_error.empty() ? compile_error : compile_error + " (cached load: " + cached_error + ")");
      }
      model = load_model_from_compiled(compiled_ns, configuration, &cached_error);
      if (model == nil) {
        return fail("failed to load Core ML function embed_64 from '" + compiled_path + "': " + cached_error);
      }
    }

    GAEGemmaCoreMlHolder *holder = [[GAEGemmaCoreMlHolder alloc] init];
    holder.model = model;
    impl.model_handle = (__bridge_retained void *)holder;

    MLModelDescription *description = model.modelDescription;
    std::string description_error;
    if (!check_multi_array_feature(description.inputDescriptionsByName[@"inputs_embeds"], "inputs_embeds",
                                   {1, 64, 512}, MLMultiArrayDataTypeFloat16, &description_error) ||
        !check_multi_array_feature(description.inputDescriptionsByName[@"global_bias"], "global_bias",
                                   {1, 1, 64, 64}, MLMultiArrayDataTypeFloat16, &description_error) ||
        !check_multi_array_feature(description.inputDescriptionsByName[@"local_bias"], "local_bias",
                                   {1, 1, 64, 64}, MLMultiArrayDataTypeFloat16, &description_error) ||
        !check_multi_array_feature(description.inputDescriptionsByName[@"pool"], "pool", {8, 64},
                                   MLMultiArrayDataTypeFloat16, &description_error) ||
        !check_multi_array_feature(description.outputDescriptionsByName[@"embedding"], "embedding",
                                   {8, 768}, MLMultiArrayDataTypeFloat32, &description_error)) {
      return fail(description_error);
    }

    std::string plan_error;
    if (!inspect_compute_plan([NSURL fileURLWithPath:compiled_ns], configuration, &impl.info, &plan_error)) {
      return fail(plan_error);
    }
    return engine;
  }
}

const std::string &GemmaEmbeddingEngine::model_name() const { return impl_->metadata.model; }
const ModelMetadata &GemmaEmbeddingEngine::metadata() const { return impl_->metadata; }

const GemmaTokenizer *GemmaEmbeddingEngine::tokenizer() const { return impl_->tokenizer.get(); }
const GemmaEmbeddingInfo &GemmaEmbeddingEngine::info() const { return impl_->info; }
const std::string &GemmaEmbeddingEngine::compute_plan_summary() const { return impl_->info.compute_plan_summary; }

EmbedResultKind GemmaEmbeddingEngine::embed_raw_text(const std::string &text, EmbeddingVector *out,
                                                     std::string *error) const {
  if (impl_ == nullptr || impl_->tokenizer == nullptr || impl_->model_handle == nullptr ||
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
  if (token_ids.size() > kBucketTokens) {
    if (error) {
      *error = "input is too long: " + std::to_string(token_ids.size()) +
               " tokens exceeds the 64-token short bucket supported by this build";
    }
    return EmbedResultKind::kRejected;
  }
  for (const int64_t id : token_ids) {
    if (id < 0 || static_cast<std::uint64_t>(id) >= kVocabularySize) {
      if (error) *error = "tokenizer produced an out-of-vocabulary token id";
      return EmbedResultKind::kInternalError;
    }
  }

  @autoreleasepool {
    GAEGemmaCoreMlHolder *holder = (__bridge GAEGemmaCoreMlHolder *)impl_->model_handle;
    MLModel *model = holder.model;
    if (model == nil) {
      if (error) *error = "Core ML model is no longer available";
      return EmbedResultKind::kInternalError;
    }
    NSError *alloc_error = nil;
    MLMultiArray *inputs = [[MLMultiArray alloc] initWithShape:@[@1, @64, @512]
                                                    dataType:MLMultiArrayDataTypeFloat16
                                                       error:&alloc_error];
    MLMultiArray *global_bias = [[MLMultiArray alloc] initWithShape:@[@1, @1, @64, @64]
                                                         dataType:MLMultiArrayDataTypeFloat16
                                                            error:&alloc_error];
    MLMultiArray *local_bias = [[MLMultiArray alloc] initWithShape:@[@1, @1, @64, @64]
                                                        dataType:MLMultiArrayDataTypeFloat16
                                                           error:&alloc_error];
    MLMultiArray *pool = [[MLMultiArray alloc] initWithShape:@[@8, @64]
                                             dataType:MLMultiArrayDataTypeFloat16
                                                error:&alloc_error];
    if (inputs == nil || global_bias == nil || local_bias == nil || pool == nil) {
      if (error) *error = "cannot allocate Core ML input arrays: " + ns_error(alloc_error);
      return EmbedResultKind::kInternalError;
    }

    const std::uint16_t *table = impl_->embedding_table;
    const int n = static_cast<int>(token_ids.size());
    const int64_t *ids = token_ids.data();
    const float scale = std::sqrt(static_cast<float>(kHiddenSize));
    [inputs getMutableBytesWithHandler:^(void *mutableBytes, NSInteger size, NSArray<NSNumber *> *strides) {
      (void)size;
      __fp16 *base = static_cast<__fp16 *>(mutableBytes);
      const NSInteger row_stride = strides[1].integerValue;
      const NSInteger col_stride = strides[2].integerValue;
      for (int row = 0; row < static_cast<int>(kBucketTokens); ++row) {
        if (row >= n) {
          for (std::size_t k = 0; k < kHiddenSize; ++k) base[row * row_stride + k * col_stride] = 0;
          continue;
        }
        const std::uint16_t *source = table + static_cast<std::size_t>(ids[row]) * kHiddenSize;
        for (std::size_t k = 0; k < kHiddenSize; ++k) {
          base[row * row_stride + k * col_stride] = static_cast<__fp16>(bf16_to_float(source[k]) * scale);
        }
      }
    }];
    auto fill_bias = [&](MLMultiArray *array) {
      [array getMutableBytesWithHandler:^(void *mutableBytes, NSInteger size, NSArray<NSNumber *> *strides) {
        (void)size;
        __fp16 *base = static_cast<__fp16 *>(mutableBytes);
        const NSInteger row_stride = strides[2].integerValue;
        const NSInteger col_stride = strides[3].integerValue;
        for (int i = 0; i < static_cast<int>(kBucketTokens); ++i) {
          for (int j = 0; j < static_cast<int>(kBucketTokens); ++j) {
            base[i * row_stride + j * col_stride] = static_cast<__fp16>((i < n && j < n) ? 0.0f : -10000.0f);
          }
        }
      }];
    };
    fill_bias(global_bias);
    fill_bias(local_bias);
    [pool getMutableBytesWithHandler:^(void *mutableBytes, NSInteger size, NSArray<NSNumber *> *strides) {
      (void)size;
      __fp16 *base = static_cast<__fp16 *>(mutableBytes);
      const NSInteger row_stride = strides[0].integerValue;
      const NSInteger col_stride = strides[1].integerValue;
      const float weight = 1.0f / static_cast<float>(n);
      for (int slot = 0; slot < static_cast<int>(kSlots); ++slot) {
        for (int j = 0; j < static_cast<int>(kBucketTokens); ++j) {
          base[slot * row_stride + j * col_stride] =
              static_cast<__fp16>((slot == 0 && j < n) ? weight : 0.0f);
        }
      }
    }];

    NSDictionary<NSString *, id> *features = @{
      @"inputs_embeds" : inputs,
      @"global_bias" : global_bias,
      @"local_bias" : local_bias,
      @"pool" : pool
    };
    NSError *provider_error = nil;
    MLDictionaryFeatureProvider *provider = [[MLDictionaryFeatureProvider alloc] initWithDictionary:features
                                                                                              error:&provider_error];
    if (provider == nil) {
      if (error) *error = "cannot build Core ML input provider: " + ns_error(provider_error);
      return EmbedResultKind::kInternalError;
    }
    NSError *prediction_error = nil;
    id<MLFeatureProvider> output = [model predictionFromFeatures:provider error:&prediction_error];
    if (output == nil) {
      if (error) *error = "Core ML embed_64 prediction failed: " + ns_error(prediction_error);
      return EmbedResultKind::kInternalError;
    }
    MLFeatureValue *feature_value = [output featureValueForName:@"embedding"];
    MLMultiArray *embedding = feature_value.multiArrayValue;
    if (embedding == nil || embedding.dataType != MLMultiArrayDataTypeFloat32 ||
        embedding.shape.count != 2 || embedding.shape[0].integerValue != 8 ||
        embedding.shape[1].integerValue != 768) {
      if (error) *error = "Core ML embed_64 returned an unexpected embedding feature";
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
        if (error) *error = "Core ML embed_64 returned a non-finite embedding value";
        return EmbedResultKind::kInternalError;
      }
      norm_squared += static_cast<double>(value) * static_cast<double>(value);
    }
    const double norm = std::sqrt(norm_squared);
    if (!(norm >= 0.9 && norm <= 1.1)) {
      if (error) {
        char buffer[96];
        std::snprintf(buffer, sizeof(buffer), "%.6f", norm);
        *error = std::string("Core ML embed_64 output is not L2-normalized (norm ") + buffer + ")";
      }
      return EmbedResultKind::kInternalError;
    }
    out->values = std::move(values);
    out->token_count = token_ids.size();
    return EmbedResultKind::kOk;
  }
}

}  // namespace ghostane
