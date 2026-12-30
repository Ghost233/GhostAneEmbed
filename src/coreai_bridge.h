#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum GhostaneCoreAiScalarType {
  GHOSTANE_COREAI_FLOAT16 = 0,
  GHOSTANE_COREAI_FLOAT32 = 1,
} GhostaneCoreAiScalarType;

typedef enum GhostaneCoreAiStatus {
  GHOSTANE_COREAI_ERROR = -1,
  GHOSTANE_COREAI_OK = 0,
  GHOSTANE_COREAI_MISS = 1,
  GHOSTANE_COREAI_INVALID = 2,
  GHOSTANE_COREAI_UNSUPPORTED = 3,
} GhostaneCoreAiStatus;

typedef struct GhostaneCoreAiTensorSpec {
  const char *name;
  int32_t scalar_type;
  int32_t rank;
  int64_t shape[4];
} GhostaneCoreAiTensorSpec;

typedef struct GhostaneCoreAiTensorInput {
  const char *name;
  int32_t rank;
  int64_t shape[4];
  const uint16_t *f16_data;
  size_t element_count;
} GhostaneCoreAiTensorInput;

int32_t ghostane_coreai_is_supported(void);
int32_t ghostane_coreai_device_arch(char *out_buf, int32_t out_cap);

// Checks AIModelCache.default.model(for:options:) with
// SpecializationOptions(preferredComputeUnitKind: .neuralEngine), calls
// loadFunction(named: function_name), and validates input/output descriptors.
// If out_handle is non-null and status is OK, caller owns the handle and must
// release it via ghostane_coreai_release.
int32_t ghostane_coreai_probe_and_load(const char *aimodel_path,
                                       const char *function_name,
                                       const GhostaneCoreAiTensorSpec *expected_inputs,
                                       int32_t expected_input_count,
                                       const GhostaneCoreAiTensorSpec *expected_output,
                                       void **out_handle,
                                       char *err_buf,
                                       int32_t err_cap);

// Calls AIModel.specialize(contentsOf:options:cache:.default,cachePolicy:.persistent),
// then loadFunction(named: function_name) and validates descriptors.
int32_t ghostane_coreai_specialize_and_load(const char *aimodel_path,
                                            const char *function_name,
                                            const GhostaneCoreAiTensorSpec *expected_inputs,
                                            int32_t expected_input_count,
                                            const GhostaneCoreAiTensorSpec *expected_output,
                                            void **out_handle,
                                            int64_t *out_compile_ms,
                                            char *err_buf,
                                            int32_t err_cap);

// Deletes cached entries for aimodel_path from AIModelCache.default.
int32_t ghostane_coreai_delete_entries(const char *aimodel_path,
                                       char *err_buf,
                                       int32_t err_cap);

// Runs a loaded InferenceFunction with float16 NDArray inputs and copies the
// first out_count float32 elements of output_name (verifying total output count
// equals expected_total_output_count).
int32_t ghostane_coreai_run_f16_to_f32(void *handle,
                                       const GhostaneCoreAiTensorInput *inputs,
                                       int32_t input_count,
                                       const char *output_name,
                                       size_t expected_total_output_count,
                                       float *out_data,
                                       size_t out_count,
                                       char *err_buf,
                                       int32_t err_cap);

void ghostane_coreai_release(void *handle);

#ifdef __cplusplus
}  // extern "C"
#endif
