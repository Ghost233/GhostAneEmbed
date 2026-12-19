#include "ane_private.h"

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <objc/message.h>
#import <objc/runtime.h>
#import <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <unistd.h>

#include "wemm_weights.h"

// Private AppleNeuralEngine classes are resolved dynamically. This file never
// links AppleNeuralEngine. It is entered by the offline T22 ANE segment
// self-check and by the formal T23 WeMM ANE serving trunk; Gemma Core ML
// serving, T01/T02 and T20 CPU reference paths never load it.
@interface GhostAnePrivateKernel : NSObject {
 @public
  id _model;
  NSString *_tempDir;
  IOSurfaceRef _ioIn;
  IOSurfaceRef _ioOut;
  id _wIn;
  id _wOut;
  id _request;
  BOOL _loaded;
}
- (void)cleanup;
@end

@implementation GhostAnePrivateKernel
- (void)cleanup {
  if (_loaded && _model != nil) {
    NSError *error = nil;
    ((BOOL(*)(id, SEL, unsigned int, NSError **))objc_msgSend)(
        _model, @selector(unloadWithQoS:error:), 21u, &error);
    _loaded = NO;
  }
  _model = nil;
  _wIn = nil;
  _wOut = nil;
  _request = nil;
  if (_ioIn != nullptr) {
    CFRelease(_ioIn);
    _ioIn = nullptr;
  }
  if (_ioOut != nullptr) {
    CFRelease(_ioOut);
    _ioOut = nullptr;
  }
  if (_tempDir != nil) {
    [[NSFileManager defaultManager] removeItemAtPath:_tempDir error:nil];
    _tempDir = nil;
  }
}
- (void)dealloc {
  [self cleanup];
}
@end

namespace ghostane {
namespace ane_private {
namespace {

constexpr const char *kFrameworkPath =
    "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine";

struct ClassRequirement {
  const char *name;
};

const ClassRequirement kRequiredClasses[] = {
    {"_ANEClient"},
    {"_ANEInMemoryModelDescriptor"},
    {"_ANEInMemoryModel"},
    {"_ANERequest"},
    {"_ANEIOSurfaceObject"},
};

struct SelectorRequirement {
  const char *class_name;
  const char *selector_name;
  bool class_method;
  SEL selector;
};

const SelectorRequirement kSelectorRequirements[] = {
    {"_ANEClient", "sharedConnection", true, @selector(sharedConnection)},
    {"_ANEInMemoryModelDescriptor", "modelWithMILText:weights:optionsPlist:", true,
     @selector(modelWithMILText:weights:optionsPlist:)},
    {"_ANEInMemoryModel", "inMemoryModelWithDescriptor:", true,
     @selector(inMemoryModelWithDescriptor:)},
    {"_ANEInMemoryModel", "hexStringIdentifier", false, @selector(hexStringIdentifier)},
    {"_ANEInMemoryModel", "compileWithQoS:options:error:", false,
     @selector(compileWithQoS:options:error:)},
    {"_ANEInMemoryModel", "loadWithQoS:options:error:", false,
     @selector(loadWithQoS:options:error:)},
    {"_ANEInMemoryModel", "evaluateWithQoS:options:request:error:", false,
     @selector(evaluateWithQoS:options:request:error:)},
    {"_ANEInMemoryModel", "unloadWithQoS:error:", false, @selector(unloadWithQoS:error:)},
    {"_ANERequest",
     "requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:",
     true,
     @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:)},
    {"_ANEIOSurfaceObject", "objectWithIOSurface:", true, @selector(objectWithIOSurface:)},
};

std::string ns_to_string(NSString *value) {
  if (value == nil) return {};
  const char *utf8 = [value UTF8String];
  return utf8 == nullptr ? std::string() : std::string(utf8);
}

std::string error_to_string(NSError *error) {
  if (error == nil) return "no NSError reported";
  return ns_to_string([error description]);
}

std::string ns_exception_to_string(NSException *exception) {
  std::string name = ns_to_string([exception name]);
  std::string reason = ns_to_string([exception reason]);
  return name + ": " + reason;
}

double now_ms() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

void write_u32(std::uint8_t *dst, std::uint32_t value) {
  std::memcpy(dst, &value, sizeof(value));
}

std::string make_mil_program(int input_features, int output_features, int sequence_length) {
  const char *format =
      "program(1.3)\n"
      "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
      "{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
      "{\"coremltools-version\", \"9.0\"}})]\n"
      "{\n"
      "    func main<ios18>(tensor<fp32, [1, %d, 1, %d]> x) {\n"
      "        string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
      "        tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1, 1])];\n"
      "        tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0, 0, 0, 0])];\n"
      "        tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1, 1])];\n"
      "        int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
      "        string to16 = const()[name=string(\"to16\"), val=string(\"fp16\")];\n"
      "        tensor<fp16, [1, %d, 1, %d]> x16 = cast(dtype=to16, x=x)[name=string(\"cast_in\")];\n"
      "        tensor<fp16, [%d, %d, 1, 1]> W = const()[name=string(\"W\"), "
      "val=tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), "
      "offset=uint64(64)))];\n"
      "        tensor<fp16, [1, %d, 1, %d]> y16 = conv(dilations=dl, groups=gr, pad=pd, "
      "pad_type=pt, strides=st, weight=W, x=x16)[name=string(\"conv\")];\n"
      "        string to32 = const()[name=string(\"to32\"), val=string(\"fp32\")];\n"
      "        tensor<fp32, [1, %d, 1, %d]> y = cast(dtype=to32, x=y16)[name=string(\"cast_out\")];\n"
      "    } -> (y);\n"
      "}\n";
  char buffer[4096];
  std::snprintf(buffer, sizeof(buffer), format, input_features, sequence_length, input_features,
                sequence_length, output_features, input_features, output_features, input_features,
                output_features, sequence_length, output_features, sequence_length);
  return std::string(buffer);
}

std::vector<std::uint16_t> encode_fp16_bits(const std::vector<float> &weight) {
  std::vector<std::uint16_t> bits(weight.size(), 0);
  for (std::size_t i = 0; i < weight.size(); ++i) {
    const _Float16 half = static_cast<_Float16>(weight[i]);
    std::memcpy(&bits[i], &half, sizeof(bits[i]));
  }
  return bits;
}

std::vector<std::uint8_t> build_fp16_weight_blob_from_bits(const std::vector<std::uint16_t> &weight_bits,
                                                           std::size_t count) {
  if (weight_bits.size() != count) {
    throw AneBackendError("validate", "FP16 weight bit count mismatch for [out, in]");
  }
  const std::size_t weight_bytes = count * sizeof(std::uint16_t);
  const std::size_t total = 128 + weight_bytes;
  std::vector<std::uint8_t> blob(total, 0);
  // Header layout verified against real ANE compilation: 64-byte outer header,
  // 64-byte blob header at offset 64, FP16 payload at offset 128.
  blob[0] = 0x01;
  blob[4] = 0x02;
  blob[64] = 0xEF;
  blob[65] = 0xBE;
  blob[66] = 0xAD;
  blob[67] = 0xDE;
  blob[68] = 0x01;
  write_u32(blob.data() + 72, static_cast<std::uint32_t>(weight_bytes));
  write_u32(blob.data() + 80, 128u);
  if (count != 0) std::memcpy(blob.data() + 128, weight_bits.data(), weight_bytes);
  return blob;
}

std::vector<std::uint8_t> build_fp16_weight_blob(const std::vector<float> &weight,
                                                 int input_features, int output_features) {
  const std::size_t count = static_cast<std::size_t>(output_features) * input_features;
  if (weight.size() != count) {
    throw AneBackendError("validate", "weight element count mismatch for [out, in]");
  }
  return build_fp16_weight_blob_from_bits(encode_fp16_bits(weight), count);
}

IOSurfaceRef create_io_surface(std::size_t bytes) {
  NSDictionary *properties = @{
    (id)kIOSurfaceWidth : @(bytes),
    (id)kIOSurfaceHeight : @1,
    (id)kIOSurfaceBytesPerElement : @1,
    (id)kIOSurfaceBytesPerRow : @(bytes),
    (id)kIOSurfaceAllocSize : @(bytes),
    (id)kIOSurfacePixelFormat : @0,
  };
  return IOSurfaceCreate((__bridge CFDictionaryRef)properties);
}

std::string missing_classes_detail(const RuntimeProbe &probe) {
  std::string message = "AppleNeuralEngine private classes missing:";
  for (const ClassRequirement &req : kRequiredClasses) {
    bool found = false;
    for (const std::string &name : probe.resolved_classes) {
      if (name == req.name) found = true;
    }
    if (!found) {
      message += " ";
      message += req.name;
    }
  }
  message += " (library=" + probe.library_path + ")";
  return message;
}

void query_device_info(RuntimeProbe &probe) {
  probe.device.queried = true;
  Class device_class = NSClassFromString(@"_ANEDeviceInfo");
  if (device_class == Nil) {
    probe.device.error = "_ANEDeviceInfo class not found";
    return;
  }
  @try {
    if (class_getClassMethod(device_class, @selector(hasANE)) != nullptr) {
      probe.device.has_ane =
          ((bool(*)(Class, SEL))objc_msgSend)(device_class, @selector(hasANE));
    }
    if (class_getClassMethod(device_class, @selector(numANEs)) != nullptr) {
      probe.device.num_anes =
          ((unsigned long(*)(Class, SEL))objc_msgSend)(device_class, @selector(numANEs));
    }
    if (class_getClassMethod(device_class, @selector(numANECores)) != nullptr) {
      probe.device.num_ane_cores =
          ((unsigned long(*)(Class, SEL))objc_msgSend)(device_class, @selector(numANECores));
    }
    if (class_getClassMethod(device_class, @selector(aneArchitectureType)) != nullptr) {
      id architecture =
          ((id(*)(Class, SEL))objc_msgSend)(device_class, @selector(aneArchitectureType));
      probe.device.architecture_type = ns_to_string([architecture description]);
    }
    if (class_getClassMethod(device_class, @selector(productName)) != nullptr) {
      id product = ((id(*)(Class, SEL))objc_msgSend)(device_class, @selector(productName));
      probe.device.product_name = ns_to_string([product description]);
    }
  } @catch (NSException *exception) {
    probe.device.error = ns_exception_to_string(exception);
  }
}

}  // namespace

AneBackendError::AneBackendError(const std::string &stage, const std::string &detail)
    : std::runtime_error("ANE private backend error [stage=" + stage + "]: " + detail +
                         " (private AppleNeuralEngine backend unavailable or failed; WeMM ANE "
                         "segment/serving never falls back to CPU; Core ML and T01/T02/T20 "
                         "reference paths are unaffected)"),
      stage_(stage) {}

std::vector<std::uint16_t> encode_fp16_weights(const std::vector<float> &weight) {
  return encode_fp16_bits(weight);
}

std::string default_library_path() {
  const char *override_path = std::getenv("GHOSTANE_ANE_LIBRARY_PATH");
  if (override_path != nullptr && override_path[0] != '\0') return std::string(override_path);
  return std::string(kFrameworkPath);
}

int padded_spatial(int sequence_length) {
  if (sequence_length <= 0) return 0;
  return ((sequence_length + 15) / 16) * 16;
}

RuntimeProbe probe_runtime(const std::string &library_path_override) {
  RuntimeProbe probe;
  probe.library_path =
      library_path_override.empty() ? default_library_path() : library_path_override;
  @autoreleasepool {
    void *handle = dlopen(probe.library_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
      const char *error = dlerror();
      probe.stage = "dlopen";
      probe.detail = "dlopen failed for '" + probe.library_path + "': " +
                     (error != nullptr ? std::string(error) : std::string("unknown dlerror"));
      return probe;
    }
    @try {
      for (const ClassRequirement &req : kRequiredClasses) {
        // Verify the opened library handle itself exports the class symbol;
        // CoreML links AppleNeuralEngine transitively into the global ObjC
        // runtime, so NSClassFromString alone would ignore handle isolation.
        const std::string symbol = std::string("OBJC_CLASS_$_") + req.name;
        void *exported = dlsym(handle, symbol.c_str());
        Class cls = NSClassFromString([NSString stringWithUTF8String:req.name]);
        if (exported != nullptr && cls != Nil) probe.resolved_classes.emplace_back(req.name);
      }
      if (probe.resolved_classes.size() != sizeof(kRequiredClasses) / sizeof(kRequiredClasses[0])) {
        probe.stage = "resolve_classes";
        probe.detail = missing_classes_detail(probe);
        dlclose(handle);
        return probe;
      }
      std::string missing_selectors;
      for (const SelectorRequirement &req : kSelectorRequirements) {
        Class cls = NSClassFromString([NSString stringWithUTF8String:req.class_name]);
        Method method = req.class_method ? class_getClassMethod(cls, req.selector)
                                         : class_getInstanceMethod(cls, req.selector);
        if (cls == Nil || method == nullptr) {
          if (!missing_selectors.empty()) missing_selectors += ", ";
          missing_selectors += req.class_name;
          missing_selectors += req.class_method ? " +" : " -";
          missing_selectors += req.selector_name;
        }
      }
      if (!missing_selectors.empty()) {
        probe.stage = "resolve_selectors";
        probe.detail = "AppleNeuralEngine private selectors missing: " + missing_selectors +
                       " (library=" + probe.library_path + ")";
        dlclose(handle);
        return probe;
      }
      Class client_class = NSClassFromString(@"_ANEClient");
      id connection =
          ((id(*)(Class, SEL))objc_msgSend)(client_class, @selector(sharedConnection));
      if (connection == nil) {
        probe.stage = "connection";
        probe.detail = "-_ANEClient sharedConnection returned nil (library=" + probe.library_path + ")";
        return probe;
      }
      probe.shared_connection = true;
      query_device_info(probe);
      probe.available = true;
      probe.stage.clear();
      probe.detail.clear();
    } @catch (NSException *exception) {
      probe.available = false;
      probe.stage = "objc_exception";
      probe.detail = "private ANE runtime probe raised " + ns_exception_to_string(exception);
    }
  }
  return probe;
}

LinearProjectionResult run_linear_projection_ane(const std::vector<float> &weight,
                                                 const std::vector<float> &input,
                                                 int sequence_length,
                                                 int input_features,
                                                 int output_features,
                                                 int eval_repeats,
                                                 const std::string &library_path_override) {
  if (sequence_length <= 0 || input_features <= 0 || output_features <= 0) {
    throw AneBackendError("validate", "sequence_length/input_features/output_features must be positive");
  }
  if (eval_repeats < 1) throw AneBackendError("validate", "eval_repeats must be >= 1");
  const std::size_t weight_elements =
      static_cast<std::size_t>(output_features) * static_cast<std::size_t>(input_features);
  const std::size_t input_elements =
      static_cast<std::size_t>(sequence_length) * static_cast<std::size_t>(input_features);
  if (weight.size() != weight_elements) {
    throw AneBackendError("validate", "weight element count mismatch for [out, in]");
  }
  if (input.size() != input_elements) {
    throw AneBackendError("validate", "input element count mismatch for [seq, in]");
  }
  const RuntimeProbe probe = probe_runtime(library_path_override);
  if (!probe.available) throw AneBackendError(probe.stage, probe.detail);

  const int padded = padded_spatial(sequence_length);
  const std::string mil = make_mil_program(input_features, output_features, sequence_length);
  LinearProjectionResult result;
  result.mil_program_sha256 = sha256_bytes(mil);
  result.timings.input_features = input_features;
  result.timings.output_features = output_features;
  result.timings.sequence_length = sequence_length;
  result.timings.padded_spatial = padded;
  result.timings.eval_samples = eval_repeats;

  @autoreleasepool {
    Class descriptor_class = NSClassFromString(@"_ANEInMemoryModelDescriptor");
    Class model_class = NSClassFromString(@"_ANEInMemoryModel");
    Class request_class = NSClassFromString(@"_ANERequest");
    Class io_class = NSClassFromString(@"_ANEIOSurfaceObject");
    if (descriptor_class == Nil || model_class == Nil || request_class == Nil || io_class == Nil) {
      throw AneBackendError("resolve_classes", "private classes vanished after runtime probe");
    }
    GhostAnePrivateKernel *kernel = [[GhostAnePrivateKernel alloc] init];
    auto fail = [&](const std::string &stage, const std::string &detail) -> void {
      [kernel cleanup];
      throw AneBackendError(stage, detail);
    };
    @try {
      const std::vector<std::uint8_t> weight_blob =
          build_fp16_weight_blob(weight, input_features, output_features);
      NSData *mil_data = [NSData dataWithBytes:mil.data() length:mil.size()];
      NSData *weight_data = [NSData dataWithBytes:weight_blob.data() length:weight_blob.size()];
      NSDictionary *weights = @{
        @"@model_path/weights/weight.bin" : @{@"offset" : @0, @"data" : weight_data},
      };
      id descriptor =
          ((id(*)(Class, SEL, id, id, id))objc_msgSend)(
              descriptor_class, @selector(modelWithMILText:weights:optionsPlist:),
              mil_data, weights, nil);
      if (descriptor == nil) fail("descriptor", "modelWithMILText:weights:optionsPlist: returned nil");
      id model = ((id(*)(Class, SEL, id))objc_msgSend)(
          model_class, @selector(inMemoryModelWithDescriptor:), descriptor);
      if (model == nil) fail("model", "inMemoryModelWithDescriptor: returned nil");
      kernel->_model = model;
      id identifier = ((id(*)(id, SEL))objc_msgSend)(model, @selector(hexStringIdentifier));
      NSString *identifier_string = [identifier description];
      if (identifier_string == nil || identifier_string.length == 0) {
        fail("descriptor", "hexStringIdentifier returned an empty identifier");
      }
      NSString *temp_dir =
          [NSTemporaryDirectory() stringByAppendingPathComponent:identifier_string];
      if (temp_dir == nil) fail("temp_dir", "NSTemporaryDirectory returned nil");
      kernel->_tempDir = temp_dir;
      NSFileManager *file_manager = [NSFileManager defaultManager];
      NSError *file_error = nil;
      NSString *weights_dir = [temp_dir stringByAppendingPathComponent:@"weights"];
      [file_manager createDirectoryAtPath:weights_dir
              withIntermediateDirectories:YES
                               attributes:nil
                                    error:&file_error];
      NSString *mil_path = [temp_dir stringByAppendingPathComponent:@"model.mil"];
      NSString *weights_path = [weights_dir stringByAppendingPathComponent:@"weight.bin"];
      if (![mil_data writeToFile:mil_path atomically:YES] ||
          ![weight_data writeToFile:weights_path atomically:YES]) {
        fail("temp_dir", "failed to write MIL or weight blob into ANE temp dir '" + ns_to_string(temp_dir) + "'");
      }
      NSDictionary *empty_options = @{};
      const double compile_start = now_ms();
      NSError *error = nil;
      BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
          kernel->_model, @selector(compileWithQoS:options:error:), 21u, empty_options, &error);
      result.timings.compile_ms = now_ms() - compile_start;
      if (!ok) {
        const std::string detail = "compileWithQoS failed: " + error_to_string(error);
        fail("compile", detail);
      }
      const double load_start = now_ms();
      ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
          kernel->_model, @selector(loadWithQoS:options:error:), 21u, empty_options, &error);
      if (!ok) {
        const std::string first_error = error_to_string(error);
        usleep(100000);
        error = nil;
        ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
            kernel->_model, @selector(loadWithQoS:options:error:), 21u, empty_options, &error);
        if (!ok) {
          fail("load", "loadWithQoS failed after retry: " + first_error + "; retry: " +
                          error_to_string(error));
        }
      }
      kernel->_loaded = YES;
      result.timings.load_ms = now_ms() - load_start;

      const std::size_t input_bytes =
          static_cast<std::size_t>(input_features) * padded * sizeof(float);
      const std::size_t output_bytes =
          static_cast<std::size_t>(output_features) * padded * sizeof(float);
      kernel->_ioIn = create_io_surface(input_bytes);
      kernel->_ioOut = create_io_surface(output_bytes);
      if (kernel->_ioIn == nullptr || kernel->_ioOut == nullptr) {
        fail("io_surface", "IOSurfaceCreate failed for input/output surfaces");
      }
      kernel->_wIn = ((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(
          io_class, @selector(objectWithIOSurface:), kernel->_ioIn);
      kernel->_wOut = ((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(
          io_class, @selector(objectWithIOSurface:), kernel->_ioOut);
      if (kernel->_wIn == nil || kernel->_wOut == nil) {
        fail("io_surface", "_ANEIOSurfaceObject objectWithIOSurface: returned nil");
      }
      kernel->_request = ((id(*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(
          request_class,
          @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
          @[kernel->_wIn], @[@0], @[kernel->_wOut], @[@0], nil, nil, @0);
      if (kernel->_request == nil) {
        fail("request", "requestWithInputs:...: returned nil");
      }

      std::vector<float> packed(static_cast<std::size_t>(input_features) * padded, 0.0f);
      for (int t = 0; t < sequence_length; ++t) {
        for (int k = 0; k < input_features; ++k) {
          packed[static_cast<std::size_t>(k) * padded + t] =
              input[static_cast<std::size_t>(t) * input_features + k];
        }
      }
      IOReturn lock_status = IOSurfaceLock(kernel->_ioIn, 0, nullptr);
      if (lock_status != kIOReturnSuccess) fail("io_surface", "IOSurfaceLock(input) failed");
      void *base_in = IOSurfaceGetBaseAddress(kernel->_ioIn);
      if (base_in == nullptr) {
        IOSurfaceUnlock(kernel->_ioIn, 0, nullptr);
        fail("io_surface", "IOSurfaceGetBaseAddress(input) returned nil");
      }
      std::memcpy(base_in, packed.data(), input_bytes);
      IOSurfaceUnlock(kernel->_ioIn, 0, nullptr);

      std::vector<double> eval_ms;
      eval_ms.reserve(static_cast<std::size_t>(eval_repeats));
      for (int repeat = 0; repeat < eval_repeats; ++repeat) {
        NSError *eval_error = nil;
        const double eval_start = now_ms();
        BOOL eval_ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
            kernel->_model, @selector(evaluateWithQoS:options:request:error:), 21u,
            empty_options, kernel->_request, &eval_error);
        const double elapsed = now_ms() - eval_start;
        if (!eval_ok) {
          fail("evaluate", "evaluateWithQoS failed: " + error_to_string(eval_error));
        }
        if (repeat == 0) result.timings.first_eval_ms = elapsed;
        eval_ms.push_back(elapsed);
      }
      double sum = 0.0;
      for (const double value : eval_ms) sum += value;
      std::sort(eval_ms.begin(), eval_ms.end());
      result.timings.eval_min_ms = eval_ms.front();
      result.timings.eval_max_ms = eval_ms.back();
      result.timings.eval_mean_ms = sum / static_cast<double>(eval_ms.size());
      result.timings.eval_total_ms = sum;
      const std::size_t middle = eval_ms.size() / 2;
      result.timings.eval_median_ms =
          eval_ms.size() % 2 == 0 ? (eval_ms[middle - 1] + eval_ms[middle]) / 2.0 : eval_ms[middle];
      const std::size_t p95_index = static_cast<std::size_t>(
          std::ceil(0.95 * static_cast<double>(eval_ms.size() - 1)));
      result.timings.eval_p95_ms = eval_ms[std::min(p95_index, eval_ms.size() - 1)];

      std::vector<float> raw_output(static_cast<std::size_t>(output_features) * padded, 0.0f);
      lock_status = IOSurfaceLock(kernel->_ioOut, kIOSurfaceLockReadOnly, nullptr);
      if (lock_status != kIOReturnSuccess) fail("io_surface", "IOSurfaceLock(output) failed");
      void *base_out = IOSurfaceGetBaseAddress(kernel->_ioOut);
      if (base_out == nullptr) {
        IOSurfaceUnlock(kernel->_ioOut, kIOSurfaceLockReadOnly, nullptr);
        fail("io_surface", "IOSurfaceGetBaseAddress(output) returned nil");
      }
      std::memcpy(raw_output.data(), base_out, output_bytes);
      IOSurfaceUnlock(kernel->_ioOut, kIOSurfaceLockReadOnly, nullptr);
      result.output.assign(static_cast<std::size_t>(sequence_length) * output_features, 0.0f);
      for (int t = 0; t < sequence_length; ++t) {
        for (int n = 0; n < output_features; ++n) {
          result.output[static_cast<std::size_t>(t) * output_features + n] =
              raw_output[static_cast<std::size_t>(n) * padded + t];
        }
      }
      [kernel cleanup];
      return result;
    } @catch (NSException *exception) {
      fail("objc_exception", ns_exception_to_string(exception));
    }
  }
  throw AneBackendError("internal", "unreachable ANE projection state");
}

// ---------------------------------------------------------------------------
// T30b shared weightless unit-scale activation int8 qdq kernel.
// ---------------------------------------------------------------------------

struct SharedActivationKernel::Impl {
  __strong GhostAnePrivateKernel *kernel = nil;
  int input_features = 0;
  int spatial_length = 0;
  std::string tag;
  std::string identifier;
  KernelTimings timings;
  bool loaded = false;

  ~Impl() {
    if (kernel != nil) {
      [kernel cleanup];
      kernel = nil;
    }
    loaded = false;
  }
};

SharedActivationKernel::SharedActivationKernel() : impl_(std::make_unique<Impl>()) {}
SharedActivationKernel::~SharedActivationKernel() = default;
SharedActivationKernel::SharedActivationKernel(SharedActivationKernel &&other) noexcept = default;
SharedActivationKernel &SharedActivationKernel::operator=(SharedActivationKernel &&other) noexcept = default;

bool SharedActivationKernel::loaded() const { return impl_ != nullptr && impl_->loaded; }
int SharedActivationKernel::input_features() const { return impl_ == nullptr ? 0 : impl_->input_features; }
int SharedActivationKernel::spatial_length() const { return impl_ == nullptr ? 0 : impl_->spatial_length; }
const std::string &SharedActivationKernel::tag() const { return impl_->tag; }
const std::string &SharedActivationKernel::identifier() const { return impl_->identifier; }
const KernelTimings &SharedActivationKernel::timings() const { return impl_->timings; }
void *SharedActivationKernel::raw_kernel_handle() const {
  if (impl_ == nullptr || impl_->kernel == nil) return nullptr;
  return (__bridge void *)impl_->kernel;
}

void SharedActivationKernel::load(int input_features, int spatial_length, const std::string &instance_tag,
                                  const std::string &library_path_override) {
  if (impl_ == nullptr) impl_ = std::make_unique<Impl>();
  if (input_features <= 0 || spatial_length <= 0) {
    throw AneBackendError("validate", "SharedActivationKernel requires positive input_features and spatial_length");
  }
  if (spatial_length % 16 != 0) {
    throw AneBackendError("validate", "SharedActivationKernel spatial_length must be a multiple of 16");
  }
  Impl &state = *impl_;
  if (state.kernel != nil) {
    [state.kernel cleanup];
    state.kernel = nil;
    state.loaded = false;
  }
  const RuntimeProbe probe = probe_runtime(library_path_override);
  if (!probe.available) throw AneBackendError(probe.stage, probe.detail);
  state.input_features = input_features;
  state.spatial_length = spatial_length;
  state.tag = instance_tag;
  state.loaded = false;
  state.timings = KernelTimings{};
  state.timings.input_features = input_features;
  state.timings.output_features = input_features;
  state.timings.sequence_length = spatial_length;
  state.timings.padded_spatial = spatial_length;

  ane_w8a8::ActivationQuantParams unit_scale;
  unit_scale.scale_fp16 = 0x3c00;  // fp16 1.0: host pre-scales by 1/calibrated_scale
  unit_scale.zero_point = 0;
  std::string mil;
  try {
    mil = ane_w8a8::make_activation_mil_program(input_features, spatial_length, unit_scale, instance_tag);
  } catch (const std::invalid_argument &error) {
    throw AneBackendError("validate", error.what());
  }
  const std::size_t surface_bytes =
      static_cast<std::size_t>(input_features) * static_cast<std::size_t>(spatial_length) * sizeof(float);
  @autoreleasepool {
    Class descriptor_class = NSClassFromString(@"_ANEInMemoryModelDescriptor");
    Class model_class = NSClassFromString(@"_ANEInMemoryModel");
    Class request_class = NSClassFromString(@"_ANERequest");
    Class io_class = NSClassFromString(@"_ANEIOSurfaceObject");
    if (descriptor_class == Nil || model_class == Nil || request_class == Nil || io_class == Nil) {
      throw AneBackendError("resolve_classes", "private classes vanished after runtime probe");
    }
    __strong GhostAnePrivateKernel *kernel = [[GhostAnePrivateKernel alloc] init];
    auto fail = [&](const std::string &stage, const std::string &detail) -> void {
      [kernel cleanup];
      kernel = nil;
      throw AneBackendError(stage, detail);
    };
    @try {
      NSData *mil_data = [NSData dataWithBytes:mil.data() length:mil.size()];
      NSDictionary *empty_weights = @{};
      id descriptor = ((id(*)(Class, SEL, id, id, id))objc_msgSend)(
          descriptor_class, @selector(modelWithMILText:weights:optionsPlist:), mil_data, empty_weights, nil);
      if (descriptor == nil) {
        fail("activation_descriptor", "activation modelWithMILText:weights:optionsPlist: returned nil");
      }
      id model = ((id(*)(Class, SEL, id))objc_msgSend)(
          model_class, @selector(inMemoryModelWithDescriptor:), descriptor);
      if (model == nil) fail("activation_model", "inMemoryModelWithDescriptor: returned nil for activation kernel");
      kernel->_model = model;
      id identifier = ((id(*)(id, SEL))objc_msgSend)(model, @selector(hexStringIdentifier));
      NSString *identifier_string = [identifier description];
      if (identifier_string == nil || identifier_string.length == 0) {
        fail("activation_descriptor", "hexStringIdentifier returned an empty identifier for activation kernel");
      }
      state.identifier = ns_to_string(identifier_string);
      NSString *temp_dir = [NSTemporaryDirectory() stringByAppendingPathComponent:identifier_string];
      if (temp_dir == nil) fail("activation_temp_dir", "NSTemporaryDirectory returned nil");
      kernel->_tempDir = temp_dir;
      NSFileManager *file_manager = [NSFileManager defaultManager];
      NSError *file_error = nil;
      [file_manager createDirectoryAtPath:temp_dir
              withIntermediateDirectories:YES
                               attributes:nil
                                    error:&file_error];
      NSString *mil_path = [temp_dir stringByAppendingPathComponent:@"model.mil"];
      if (![mil_data writeToFile:mil_path atomically:YES]) {
        fail("activation_temp_dir", "failed to write activation model.mil into ANE temp dir '" +
                                        ns_to_string(temp_dir) + "'");
      }
      NSDictionary *empty_options = @{};
      NSError *error = nil;
      const double compile_start = now_ms();
      BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
          kernel->_model, @selector(compileWithQoS:options:error:), 21u, empty_options, &error);
      state.timings.compile_ms = now_ms() - compile_start;
      if (!ok) fail("activation_compile", "compileWithQoS failed: " + error_to_string(error));
      const double load_start = now_ms();
      error = nil;
      ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
          kernel->_model, @selector(loadWithQoS:options:error:), 21u, empty_options, &error);
      if (!ok) {
        const std::string first_error = error_to_string(error);
        usleep(100000);
        error = nil;
        ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
            kernel->_model, @selector(loadWithQoS:options:error:), 21u, empty_options, &error);
        if (!ok) {
          fail("activation_load", "loadWithQoS failed after retry: " + first_error + "; retry: " +
                                      error_to_string(error));
        }
      }
      kernel->_loaded = YES;
      state.timings.load_ms = now_ms() - load_start;
      kernel->_ioIn = create_io_surface(surface_bytes);
      kernel->_ioOut = create_io_surface(surface_bytes);
      if (kernel->_ioIn == nullptr || kernel->_ioOut == nullptr) {
        fail("activation_io_surface", "IOSurfaceCreate failed for activation input/output surfaces");
      }
      kernel->_wIn = ((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(
          io_class, @selector(objectWithIOSurface:), kernel->_ioIn);
      kernel->_wOut = ((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(
          io_class, @selector(objectWithIOSurface:), kernel->_ioOut);
      if (kernel->_wIn == nil || kernel->_wOut == nil) {
        fail("activation_io_surface", "_ANEIOSurfaceObject objectWithIOSurface: returned nil for activation kernel");
      }
      kernel->_request = ((id(*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(
          request_class,
          @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
          @[kernel->_wIn], @[@0], @[kernel->_wOut], @[@0], nil, nil, @0);
      if (kernel->_request == nil) {
        fail("activation_request", "requestWithInputs:...: returned nil for activation kernel");
      }
      state.kernel = kernel;
      state.loaded = true;
      kernel = nil;
    } @catch (NSException *exception) {
      fail("objc_exception", ns_exception_to_string(exception));
    }
  }
}

// ---------------------------------------------------------------------------
// Persistent reusable linear-projection kernel (T23 WeMM trunk serving).
// ---------------------------------------------------------------------------

struct LinearKernel::Impl {
  __strong GhostAnePrivateKernel *kernel = nil;
  const SharedActivationKernel *shared_activation = nullptr;
  bool loaded = false;
  int input_features = 0;
  int output_features = 0;
  int spatial_length = 0;
  std::string weight_precision = "fp16";
  std::string activation_precision = "fp16";
  std::vector<float> activation_inv_scales;
  std::vector<float> activation_dequant_scales;
  std::size_t cached_weight_bytes = 0;
  std::size_t fp16_equivalent_weight_bytes = 0;
  std::vector<float> packed_input;
  std::vector<float> activation_output;
  std::vector<float> raw_output;
  std::vector<double> eval_ms;
  std::string tag;
  std::string identifier;
  std::string mil_program_sha256;
  KernelTimings timings;

  void load_prepared(const std::vector<std::uint8_t> &weight_blob, const std::string &mil,
                     const std::string &precision, std::size_t cached_bytes, std::size_t fp16_bytes,
                     int input_features, int output_features, int spatial_length,
                     const std::string &tag, const std::string &library_path_override,
                     const std::string &activation_precision_value = "fp16");

  ~Impl() {
    if (kernel != nil) {
      [kernel cleanup];
      kernel = nil;
    }
    loaded = false;
  }
};

LinearKernel::LinearKernel() : impl_(std::make_unique<Impl>()) {}
LinearKernel::~LinearKernel() = default;
LinearKernel::LinearKernel(LinearKernel &&other) noexcept = default;
LinearKernel &LinearKernel::operator=(LinearKernel &&other) noexcept = default;

bool LinearKernel::loaded() const { return impl_ != nullptr && impl_->loaded; }
const std::string &LinearKernel::tag() const { return impl_->tag; }
const std::string &LinearKernel::identifier() const { return impl_->identifier; }
const std::string &LinearKernel::mil_program_sha256() const {
  return impl_->mil_program_sha256;
}
const KernelTimings &LinearKernel::timings() const { return impl_->timings; }
std::size_t LinearKernel::cached_weight_bytes() const { return impl_->cached_weight_bytes; }
std::size_t LinearKernel::fp16_equivalent_weight_bytes() const {
  return impl_->fp16_equivalent_weight_bytes;
}
const std::string &LinearKernel::weight_precision() const { return impl_->weight_precision; }
const std::string &LinearKernel::activation_precision() const { return impl_->activation_precision; }

void LinearKernel::load(const std::vector<float> &weight, int input_features,
                        int output_features, int spatial_length, const std::string &tag,
                        const std::string &library_path_override) {
  load_fp16(encode_fp16_bits(weight), input_features, output_features, spatial_length, tag,
            library_path_override);
}

void LinearKernel::Impl::load_prepared(const std::vector<std::uint8_t> &weight_blob,
                                       const std::string &mil, const std::string &precision,
                                       std::size_t cached_bytes, std::size_t fp16_bytes,
                                       int input_features, int output_features, int spatial_length,
                                       const std::string &tag, const std::string &library_path_override,
                                       const std::string &activation_precision_value) {
  Impl &state = *this;
  if (state.kernel != nil) {
    [state.kernel cleanup];
    state.kernel = nil;
    state.loaded = false;
  }
  const RuntimeProbe probe = probe_runtime(library_path_override);
  if (!probe.available) throw AneBackendError(probe.stage, probe.detail);

  state.input_features = input_features;
  state.output_features = output_features;
  state.spatial_length = spatial_length;
  state.tag = tag;
  state.weight_precision = precision;
  state.activation_precision = activation_precision_value;
  state.cached_weight_bytes = cached_bytes;
  state.fp16_equivalent_weight_bytes = fp16_bytes;
  state.eval_ms.clear();
  state.timings = KernelTimings{};
  state.timings.input_features = input_features;
  state.timings.output_features = output_features;
  state.timings.sequence_length = spatial_length;
  state.timings.padded_spatial = spatial_length;

  state.mil_program_sha256 = sha256_bytes(mil);

  @autoreleasepool {
    Class descriptor_class = NSClassFromString(@"_ANEInMemoryModelDescriptor");
    Class model_class = NSClassFromString(@"_ANEInMemoryModel");
    Class request_class = NSClassFromString(@"_ANERequest");
    Class io_class = NSClassFromString(@"_ANEIOSurfaceObject");
    if (descriptor_class == Nil || model_class == Nil || request_class == Nil || io_class == Nil) {
      throw AneBackendError("resolve_classes", "private classes vanished after runtime probe");
    }
    __strong GhostAnePrivateKernel *kernel = [[GhostAnePrivateKernel alloc] init];
    auto fail = [&](const std::string &stage, const std::string &detail) -> void {
      [kernel cleanup];
      kernel = nil;
      throw AneBackendError(stage, detail);
    };
    @try {
      NSData *mil_data = [NSData dataWithBytes:mil.data() length:mil.size()];
      NSData *weight_data = [NSData dataWithBytes:weight_blob.data() length:weight_blob.size()];
      NSDictionary *weights = @{
        @"@model_path/weights/weight.bin" : @{@"offset" : @0, @"data" : weight_data},
      };
      id descriptor = ((id(*)(Class, SEL, id, id, id))objc_msgSend)(
          descriptor_class, @selector(modelWithMILText:weights:optionsPlist:), mil_data, weights, nil);
      if (descriptor == nil) fail("descriptor", "modelWithMILText:weights:optionsPlist: returned nil");
      id model = ((id(*)(Class, SEL, id))objc_msgSend)(
          model_class, @selector(inMemoryModelWithDescriptor:), descriptor);
      if (model == nil) fail("model", "inMemoryModelWithDescriptor: returned nil");
      kernel->_model = model;
      id identifier = ((id(*)(id, SEL))objc_msgSend)(model, @selector(hexStringIdentifier));
      NSString *identifier_string = [identifier description];
      if (identifier_string == nil || identifier_string.length == 0) {
        fail("descriptor", "hexStringIdentifier returned an empty identifier");
      }
      state.identifier = ns_to_string(identifier_string);
      NSString *temp_dir = [NSTemporaryDirectory() stringByAppendingPathComponent:identifier_string];
      if (temp_dir == nil) fail("temp_dir", "NSTemporaryDirectory returned nil");
      kernel->_tempDir = temp_dir;
      NSFileManager *file_manager = [NSFileManager defaultManager];
      NSError *file_error = nil;
      NSString *weights_dir = [temp_dir stringByAppendingPathComponent:@"weights"];
      [file_manager createDirectoryAtPath:weights_dir
              withIntermediateDirectories:YES
                               attributes:nil
                                    error:&file_error];
      NSString *mil_path = [temp_dir stringByAppendingPathComponent:@"model.mil"];
      NSString *weights_path = [weights_dir stringByAppendingPathComponent:@"weight.bin"];
      if (![mil_data writeToFile:mil_path atomically:YES] ||
          ![weight_data writeToFile:weights_path atomically:YES]) {
        fail("temp_dir", "failed to write MIL or weight blob into ANE temp dir '" +
                             ns_to_string(temp_dir) + "'");
      }
      NSDictionary *empty_options = @{};
      const double compile_start = now_ms();
      NSError *error = nil;
      BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
          kernel->_model, @selector(compileWithQoS:options:error:), 21u, empty_options, &error);
      state.timings.compile_ms = now_ms() - compile_start;
      if (!ok) fail("compile", "compileWithQoS failed: " + error_to_string(error));
      const double load_start = now_ms();
      ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
          kernel->_model, @selector(loadWithQoS:options:error:), 21u, empty_options, &error);
      if (!ok) {
        const std::string first_error = error_to_string(error);
        usleep(100000);
        error = nil;
        ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
            kernel->_model, @selector(loadWithQoS:options:error:), 21u, empty_options, &error);
        if (!ok) {
          fail("load", "loadWithQoS failed after retry: " + first_error + "; retry: " +
                          error_to_string(error));
        }
      }
      kernel->_loaded = YES;
      state.timings.load_ms = now_ms() - load_start;

      const std::size_t input_bytes =
          static_cast<std::size_t>(input_features) * spatial_length * sizeof(float);
      const std::size_t output_bytes =
          static_cast<std::size_t>(output_features) * spatial_length * sizeof(float);
      kernel->_ioIn = create_io_surface(input_bytes);
      kernel->_ioOut = create_io_surface(output_bytes);
      if (kernel->_ioIn == nullptr || kernel->_ioOut == nullptr) {
        fail("io_surface", "IOSurfaceCreate failed for input/output surfaces");
      }
      kernel->_wIn = ((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(
          io_class, @selector(objectWithIOSurface:), kernel->_ioIn);
      kernel->_wOut = ((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(
          io_class, @selector(objectWithIOSurface:), kernel->_ioOut);
      if (kernel->_wIn == nil || kernel->_wOut == nil) {
        fail("io_surface", "_ANEIOSurfaceObject objectWithIOSurface: returned nil");
      }
      kernel->_request = ((id(*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(
          request_class,
          @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
          @[kernel->_wIn], @[@0], @[kernel->_wOut], @[@0], nil, nil, @0);
      if (kernel->_request == nil) {
        fail("request", "requestWithInputs:...: returned nil");
      }
      state.packed_input.assign(static_cast<std::size_t>(input_features) * spatial_length, 0.0f);
      state.raw_output.assign(static_cast<std::size_t>(output_features) * spatial_length, 0.0f);
      state.activation_output.assign(static_cast<std::size_t>(input_features) * spatial_length, 0.0f);
      state.kernel = kernel;
      state.loaded = true;
      kernel = nil;  // ownership transferred to state.kernel
    } @catch (NSException *exception) {
      fail("objc_exception", ns_exception_to_string(exception));
    }
  }
}

void LinearKernel::load_fp16(const std::vector<std::uint16_t> &weight_fp16, int input_features,
                             int output_features, int spatial_length, const std::string &tag,
                             const std::string &library_path_override) {
  if (impl_ == nullptr) impl_ = std::make_unique<Impl>();
  if (spatial_length <= 0 || input_features <= 0 || output_features <= 0) {
    throw AneBackendError("validate",
                           "spatial_length/input_features/output_features must be positive");
  }
  if (spatial_length % 16 != 0) {
    throw AneBackendError("validate", "persistent kernel spatial_length must be a multiple of 16");
  }
  const std::size_t weight_elements =
      static_cast<std::size_t>(output_features) * static_cast<std::size_t>(input_features);
  if (weight_fp16.size() != weight_elements) {
    throw AneBackendError("validate", "weight element count mismatch for [out, in]");
  }
  const std::vector<std::uint8_t> weight_blob =
      build_fp16_weight_blob_from_bits(weight_fp16, weight_elements);
  const std::string mil = make_mil_program(input_features, output_features, spatial_length);
  impl_->load_prepared(weight_blob, mil, "fp16", weight_elements * sizeof(std::uint16_t),
                       weight_elements * sizeof(std::uint16_t), input_features, output_features,
                       spatial_length, tag, library_path_override);
}

void LinearKernel::load_w8a16(const ane_w8a16::QuantizedWeight &weight, int spatial_length,
                              const std::string &tag, const std::string &library_path_override) {
  if (impl_ == nullptr) impl_ = std::make_unique<Impl>();
  const int input_features = weight.input_features;
  const int output_features = weight.output_features;
  if (spatial_length <= 0 || input_features <= 0 || output_features <= 0) {
    throw AneBackendError("validate",
                           "spatial_length/input_features/output_features must be positive");
  }
  if (spatial_length % 16 != 0) {
    throw AneBackendError("validate", "persistent kernel spatial_length must be a multiple of 16");
  }
  ane_w8a16::AneWeightFile file;
  std::string mil;
  std::size_t cached_bytes = 0;
  try {
    file = ane_w8a16::build_ane_weight_file(weight);
    mil = ane_w8a16::make_mil_program(input_features, output_features, spatial_length, file.offsets);
    cached_bytes = ane_w8a16::cache_blob_bytes(input_features, output_features);
  } catch (const std::invalid_argument &error) {
    throw AneBackendError("validate", error.what());
  }
  const std::size_t elements =
      static_cast<std::size_t>(input_features) * static_cast<std::size_t>(output_features);
  impl_->load_prepared(file.weight_bin, mil, ane_w8a16::kWeightPrecision, cached_bytes,
                       elements * sizeof(std::uint16_t), input_features, output_features,
                       spatial_length, tag, library_path_override);
}

void LinearKernel::load_w8a8(const ane_w8a16::QuantizedWeight &effective_weight,
                             const std::vector<std::uint16_t> &activation_scales_fp16,
                             const SharedActivationKernel *shared_activation, int spatial_length,
                             const std::string &tag, const std::string &library_path_override) {
  if (impl_ == nullptr) impl_ = std::make_unique<Impl>();
  const int input_features = effective_weight.input_features;
  const int output_features = effective_weight.output_features;
  if (spatial_length <= 0 || input_features <= 0 || output_features <= 0) {
    throw AneBackendError("validate", "spatial_length/input_features/output_features must be positive");
  }
  if (shared_activation == nullptr || !shared_activation->loaded() ||
      shared_activation->input_features() != input_features ||
      shared_activation->spatial_length() != spatial_length) {
    throw AneBackendError("validate",
                          "W8A8 requires a loaded SharedActivationKernel matching input_features and spatial_length");
  }
  std::string scale_error;
  if (!ane_w8a8::valid_channel_activation_scales(activation_scales_fp16, input_features, &scale_error)) {
    throw AneBackendError("validate", scale_error);
  }
  ane_w8a16::AneWeightFile file;
  std::string conv_mil;
  std::size_t cached_bytes = 0;
  try {
    file = ane_w8a16::build_ane_weight_file(effective_weight);
    conv_mil = ane_w8a8::make_conv_mil_program(input_features, output_features, spatial_length, file.offsets);
    cached_bytes = ane_w8a8::cache_blob_bytes(input_features, output_features);
  } catch (const std::invalid_argument &error) {
    throw AneBackendError("validate", error.what());
  }
  const std::size_t elements =
      static_cast<std::size_t>(input_features) * static_cast<std::size_t>(output_features);
  impl_->load_prepared(file.weight_bin, conv_mil, ane_w8a8::kWeightPrecision, cached_bytes,
                       elements * sizeof(std::uint16_t), input_features, output_features, spatial_length,
                       tag, library_path_override, ane_w8a8::kActivationPrecision);
  impl_->shared_activation = shared_activation;
  impl_->activation_inv_scales.resize(static_cast<std::size_t>(input_features));
  impl_->activation_dequant_scales.resize(static_cast<std::size_t>(input_features));
  for (int j = 0; j < input_features; ++j) {
    const float scale =
        ane_w8a16::fp16_bits_to_float(activation_scales_fp16[static_cast<std::size_t>(j)]);
    impl_->activation_inv_scales[static_cast<std::size_t>(j)] = 1.0f / scale;
    impl_->activation_dequant_scales[static_cast<std::size_t>(j)] = scale;
  }
}

void LinearKernel::load_w4a16(const ane_w4a16::GroupedWeight &weight, int spatial_length,
                              const std::string &tag, const std::string &library_path_override) {
  if (impl_ == nullptr) impl_ = std::make_unique<Impl>();
  const int input_features = weight.input_features;
  const int output_features = weight.output_features;
  if (spatial_length <= 0 || input_features <= 0 || output_features <= 0) {
    throw AneBackendError("validate",
                          "spatial_length/input_features/output_features must be positive");
  }
  ane_w4a16::AneWeightFile file;
  std::string mil;
  std::size_t cached_bytes = 0;
  try {
    file = ane_w4a16::build_ane_weight_file(weight);
    mil = ane_w4a16::make_mil_program(input_features, output_features, weight.group_size,
                                      spatial_length, file.offsets);
    cached_bytes = ane_w4a16::cache_blob_bytes(input_features, output_features, weight.group_size);
  } catch (const std::invalid_argument &error) {
    throw AneBackendError("validate", error.what());
  }
  const std::size_t elements =
      static_cast<std::size_t>(input_features) * static_cast<std::size_t>(output_features);
  impl_->load_prepared(file.weight_bin, mil, ane_w4a16::kWeightPrecision, cached_bytes,
                       elements * sizeof(std::uint16_t), input_features, output_features,
                       spatial_length, tag, library_path_override);
}

void LinearKernel::evaluate(const float *input, int sequence_length, std::vector<float> &output) {
  if (impl_ == nullptr || !impl_->loaded || impl_->kernel == nil) {
    throw AneBackendError("validate", "LinearKernel::evaluate called before a successful load");
  }
  Impl &state = *impl_;
  if (sequence_length <= 0 || sequence_length > state.spatial_length) {
    throw AneBackendError("validate", "sequence_length outside compiled spatial extent");
  }
  if (input == nullptr) throw AneBackendError("validate", "null input passed to LinearKernel::evaluate");
  const int in = state.input_features;
  const int out = state.output_features;
  const int spatial = state.spatial_length;
  GhostAnePrivateKernel *kernel = state.kernel;
  GhostAnePrivateKernel *activation_kernel =
      state.shared_activation != nullptr
          ? (__bridge GhostAnePrivateKernel *)state.shared_activation->raw_kernel_handle()
          : nullptr;

  const std::size_t input_bytes = static_cast<std::size_t>(in) * spatial * sizeof(float);
  GhostAnePrivateKernel *first_kernel = activation_kernel != nullptr ? activation_kernel : kernel;
  const double pack_start = now_ms();
  std::fill(state.packed_input.begin(), state.packed_input.end(), 0.0f);
  const bool per_channel_prescale =
      state.activation_inv_scales.size() == static_cast<std::size_t>(in);
  for (int t = 0; t < sequence_length; ++t) {
    const float *row = input + static_cast<std::size_t>(t) * in;
    for (int k = 0; k < in; ++k) {
      state.packed_input[static_cast<std::size_t>(k) * spatial + t] =
          per_channel_prescale ? row[k] * state.activation_inv_scales[static_cast<std::size_t>(k)]
                               : row[k];
    }
  }
  IOReturn lock_status = IOSurfaceLock(first_kernel->_ioIn, 0, nullptr);
  if (lock_status != kIOReturnSuccess) {
    throw AneBackendError("io_surface", "IOSurfaceLock(input) failed");
  }
  void *base_in = IOSurfaceGetBaseAddress(first_kernel->_ioIn);
  if (base_in == nullptr) {
    IOSurfaceUnlock(first_kernel->_ioIn, 0, nullptr);
    throw AneBackendError("io_surface", "IOSurfaceGetBaseAddress(input) returned nil");
  }
  std::memcpy(base_in, state.packed_input.data(), input_bytes);
  IOSurfaceUnlock(first_kernel->_ioIn, 0, nullptr);
  state.timings.pack_total_ms += now_ms() - pack_start;

  auto record_eval = [&](double elapsed) {
    state.timings.eval_samples += 1;
    if (state.timings.eval_samples == 1) state.timings.first_eval_ms = elapsed;
    state.timings.eval_total_ms += elapsed;
    state.eval_ms.push_back(elapsed);
    std::vector<double> sorted = state.eval_ms;
    std::sort(sorted.begin(), sorted.end());
    state.timings.eval_min_ms = sorted.front();
    state.timings.eval_max_ms = sorted.back();
    state.timings.eval_mean_ms = state.timings.eval_total_ms / static_cast<double>(sorted.size());
    const std::size_t middle = sorted.size() / 2;
    state.timings.eval_median_ms =
        sorted.size() % 2 == 0 ? (sorted[middle - 1] + sorted[middle]) / 2.0 : sorted[middle];
    const std::size_t p95_index =
        static_cast<std::size_t>(std::ceil(0.95 * static_cast<double>(sorted.size() - 1)));
    state.timings.eval_p95_ms = sorted[std::min(p95_index, sorted.size() - 1)];
  };
  auto evaluate_model = [&](GhostAnePrivateKernel *target, const char *stage) {
    @autoreleasepool {
      NSError *eval_error = nil;
      NSDictionary *empty_options = @{};
      const double eval_start = now_ms();
      const BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
          target->_model, @selector(evaluateWithQoS:options:request:error:), 21u, empty_options,
          target->_request, &eval_error);
      const double elapsed = now_ms() - eval_start;
      if (!ok) {
        throw AneBackendError(stage, "evaluateWithQoS failed: " + error_to_string(eval_error));
      }
      record_eval(elapsed);
    }
  };

  // Without an activation kernel this is the T23/T29b single-evaluation path.
  // With W8A8 the first evaluation is the weightless ANE int8 activation
  // quantize/dequantize kernel; its fp32 channel-first output is handed to the
  // affine-dequantized int8-weight conv kernel as its IOSurface input.
  evaluate_model(first_kernel, activation_kernel != nullptr ? "activation_evaluate" : "evaluate");
  if (activation_kernel != nullptr) {
    const double bridge_start = now_ms();
    lock_status = IOSurfaceLock(activation_kernel->_ioOut, kIOSurfaceLockReadOnly, nullptr);
    if (lock_status != kIOReturnSuccess) {
      throw AneBackendError("activation_io_surface", "IOSurfaceLock(activation output) failed");
    }
    void *activation_base = IOSurfaceGetBaseAddress(activation_kernel->_ioOut);
    if (activation_base == nullptr) {
      IOSurfaceUnlock(activation_kernel->_ioOut, kIOSurfaceLockReadOnly, nullptr);
      throw AneBackendError("activation_io_surface", "IOSurfaceGetBaseAddress(activation output) returned nil");
    }
    std::memcpy(state.activation_output.data(), activation_base, input_bytes);
    IOSurfaceUnlock(activation_kernel->_ioOut, kIOSurfaceLockReadOnly, nullptr);

    lock_status = IOSurfaceLock(kernel->_ioIn, 0, nullptr);
    if (lock_status != kIOReturnSuccess) {
      throw AneBackendError("io_surface", "IOSurfaceLock(conv input) failed");
    }
    void *conv_base_in = IOSurfaceGetBaseAddress(kernel->_ioIn);
    if (conv_base_in == nullptr) {
      IOSurfaceUnlock(kernel->_ioIn, 0, nullptr);
      throw AneBackendError("io_surface", "IOSurfaceGetBaseAddress(conv input) returned nil");
    }
    // The shared unit-scale ANE kernel has dequantized int8 q with scale 1.0
    // (exact integer fp16 values). Apply this projection's calibrated
    // per-input-channel fp16 dequant scale on the host before handing the
    // fp16 activation back to the ANE int8-weight conv kernel.
    if (state.activation_dequant_scales.size() == static_cast<std::size_t>(in)) {
      float *conv_input = static_cast<float *>(conv_base_in);
      for (int k = 0; k < in; ++k) {
        const _Float16 scale = static_cast<_Float16>(state.activation_dequant_scales[static_cast<std::size_t>(k)]);
        for (int t = 0; t < spatial; ++t) {
          const std::size_t idx = static_cast<std::size_t>(k) * static_cast<std::size_t>(spatial) + static_cast<std::size_t>(t);
          const _Float16 qh = static_cast<_Float16>(state.activation_output[idx]);
          conv_input[idx] = static_cast<float>(qh * scale);
        }
      }
    } else {
      std::memcpy(conv_base_in, state.activation_output.data(), input_bytes);
    }
    IOSurfaceUnlock(kernel->_ioIn, 0, nullptr);
    state.timings.pack_total_ms += now_ms() - bridge_start;
    evaluate_model(kernel, "evaluate");
  }

  const double unpack_start = now_ms();
  const std::size_t output_bytes = static_cast<std::size_t>(out) * spatial * sizeof(float);
  lock_status = IOSurfaceLock(kernel->_ioOut, kIOSurfaceLockReadOnly, nullptr);
  if (lock_status != kIOReturnSuccess) {
    throw AneBackendError("io_surface", "IOSurfaceLock(output) failed");
  }
  void *base_out = IOSurfaceGetBaseAddress(kernel->_ioOut);
  if (base_out == nullptr) {
    IOSurfaceUnlock(kernel->_ioOut, kIOSurfaceLockReadOnly, nullptr);
    throw AneBackendError("io_surface", "IOSurfaceGetBaseAddress(output) returned nil");
  }
  std::memcpy(state.raw_output.data(), base_out, output_bytes);
  IOSurfaceUnlock(kernel->_ioOut, kIOSurfaceLockReadOnly, nullptr);
  output.assign(static_cast<std::size_t>(sequence_length) * out, 0.0f);
  for (int t = 0; t < sequence_length; ++t) {
    float *dst = output.data() + static_cast<std::size_t>(t) * out;
    for (int n = 0; n < out; ++n) {
      dst[n] = state.raw_output[static_cast<std::size_t>(n) * spatial + t];
    }
  }
  state.timings.unpack_total_ms += now_ms() - unpack_start;
}

}  // namespace ane_private
}  // namespace ghostane
