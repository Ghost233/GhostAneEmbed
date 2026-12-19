#pragma once

// Minimal native writer for Core ML ML Program protobufs (model.mlmodel) and
// MIL weight blobs (weight.bin). It emits the protobuf wire format directly,
// so the runtime has no Python, coremltools or protobuf library dependency.

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ghostane {
namespace mlprogram {

// MILSpec.DataType values used by the generated Gemma graph.
inline constexpr int kDataTypeBool = 1;
inline constexpr int kDataTypeString = 2;
inline constexpr int kDataTypeFloat16 = 10;
inline constexpr int kDataTypeFloat32 = 11;
inline constexpr int kDataTypeInt8 = 21;
inline constexpr int kDataTypeInt32 = 23;
inline constexpr int kDataTypeInt4 = 25;

using Shape = std::vector<std::int64_t>;

struct TensorType {
  int data_type = 0;
  Shape shape;
};

struct Value {
  std::string name;
  int data_type = 0;
  Shape shape;
};

// One multi-array feature in the public Model.description function contract.
struct ModelFeature {
  std::string name;
  std::int64_t coreml_data_type = 0;  // ArrayFeatureType.ArrayDataType (e.g. 65552 FLOAT16)
  Shape shape;
};

struct ModelSpec {
  std::string function_name;
  std::string opset = "CoreML8";
  int specification_version = 9;
  std::vector<ModelFeature> inputs;
  std::vector<ModelFeature> outputs;
  // Single-function ML Programs can use the classic ModelDescription
  // input/output feature list (no functions/defaultFunctionName); Core ML's
  // classic loader requires the sole MLProgram.functions entry to be "main".
  // Multi-function packages keep the functions/defaultFunctionName form.
  bool classic_single_function = false;
  // T31a: emit the classic single-function ModelDescription (input/output
  // fields) instead of the iOS18+ multi-function FunctionDescription fields.
  // coremltools 9.0 emits this form for single-function ML Programs; the
  // multi-function form triggers runtime fallback/incorrect results for the
  // iOS18 constexpr blockwise weight op on this Core ML build.
  bool classic_single_function_description = false;
};

// Appends FP16 weight tensors as MIL blob v2 entries. Offsets point at each
// 64-byte blob header; data follows the header and is padded to 64 bytes.
class WeightBlobStore {
 public:
  // Returns the byte offset of the new blob's metadata header. blob_version is
  // the per-entry storage format written at header offset 4: 1 for FP16/F32
  // dense weights and 4 for INT8 compressed payloads / zero points.
  std::uint64_t append(const std::vector<std::uint8_t> &raw_bytes, std::uint32_t blob_version = 1);
  std::size_t count() const;
  std::uint64_t file_size() const;
  // Full weight.bin bytes (file header + blob headers + data).
  std::string serialize() const;

 private:
  struct Entry {
    std::uint64_t offset = 0;
    std::uint64_t size = 0;  // unpadded payload bytes
    std::uint32_t blob_version = 1;
    std::vector<std::uint8_t> data;
  };
  std::vector<Entry> entries_;
  std::uint64_t next_offset_ = 64;
};

// Builds one MIL program function and serializes a complete Core ML Model
// (specificationVersion 9, mlProgram field 502). All operations have unique
// names and explicit tensor output types.
class MilProgram {
 public:
  explicit MilProgram(std::string weight_file_name = "@model_path/weights/weight.bin");
  ~MilProgram();
  MilProgram(const MilProgram &) = delete;
  MilProgram &operator=(const MilProgram &) = delete;

  Value const_bool(bool value);
  Value const_bools(const std::vector<bool> &values);
  Value const_i32(const std::vector<std::int32_t> &values, const Shape &shape);
  Value const_f32(float value);
  Value const_string(const std::string &value);
  Value const_f16_bits(const std::vector<std::uint16_t> &bits, const Shape &shape);
  Value const_f16_bytes(const std::vector<std::uint8_t> &raw_little_endian, const Shape &shape);
  Value const_blob(WeightBlobStore &store, const std::vector<std::uint8_t> &raw_little_endian,
                   const Shape &shape, const std::string &name_hint = "W");

  // Emits MIL constexpr_affine_dequantize with signed INT8 quantized_data,
  // FP16 per-channel scale and INT8 zero_point attributes stored in
  // weight.bin. The output is a dequantized FP16 tensor with quantized_data's
  // shape; activations are not quantized. Each operation appends its own
  // quantized payload, scale and zero-point blobs.
  Value constexpr_affine_dequantize(WeightBlobStore &store,
                                    const std::vector<std::uint8_t> &quantized_int8,
                                    const Shape &shape,
                                    const std::vector<std::uint16_t> &scale_fp16_bits,
                                    const Shape &scale_shape,
                                    const std::vector<std::uint8_t> &zero_point_int8,
                                   int axis, const std::string &name_hint = "W");

  // Emits MIL constexpr_blockwise_shift_scale (CoreML8 / iOS 18) with a
  // signed INT4 nibble-packed weight tensor and FP16 block scales as native
  // external weight blobs. packed_int4_data stores two two's-complement
  // int4 values per byte, low nibble first; one fp16 scale covers each block
  // implied by data_shape / scale_shape. Symmetric quantization is expressed
  // by omitting the optional offset input (implicit zero). The output is an
  // FP16 tensor with data_shape; activations are not quantized.
  Value constexpr_blockwise_shift_scale(WeightBlobStore &store,
                                        const std::vector<std::uint8_t> &packed_int4_data,
                                        const Shape &data_shape,
                                        const std::vector<std::uint16_t> &scale_fp16_bits,
                                        const Shape &scale_shape,
                                        const std::string &name_hint = "W");

  // T30a native MIL activation quantization for W8A8. quantize_fp16_to_int8
  // emits the Core ML `quantize` op (output_dtype=int8, symmetric zero_point
  // omitted => zero, per-input-channel fp16 scale on `axis`); the result is a
  // signed INT8 tensor with the activation shape. dequantize_int8_to_fp16 emits
  // `dequantize` with the same per-channel scale and returns FP16.
  Value quantize_fp16_to_int8(const Value &input, const std::vector<std::uint16_t> &scale_fp16_bits,
                              int axis, const std::string &name_hint = "A");
  Value dequantize_int8_to_fp16(const Value &input, const std::vector<std::uint16_t> &scale_fp16_bits,
                                int axis, const std::string &name_hint = "A");
  // T30a scalar per-tensor activation quantize/dequantize (Core ML ANE accepts
  // scalar scale; per-input-channel scales are decomposed outside in fp16
  // pre/post multiplies by the converter).
  Value quantize_fp16_to_int8_scalar(const Value &input, std::uint16_t scale_fp16_bits,
                                     const std::string &name_hint = "A");
  Value dequantize_int8_to_fp16_scalar(const Value &input, std::uint16_t scale_fp16_bits,
                                       const std::string &name_hint = "A");

  using Inputs = std::vector<std::pair<std::string, std::vector<Value>>>;
  Value op(const std::string &type, const Inputs &inputs, int out_data_type, const Shape &out_shape,
           const std::string &out_name = "");

  std::size_t operation_count() const;
  std::string serialize_model(const ModelSpec &spec) const;
  // T45a multi-function packages: completes the current function body (its
  // operations are retained as one function) and starts an empty body for the
  // next function. Weight payload offsets stay shared in weight.bin, so blobs
  // referenced by several functions are stored once; each function body
  // re-emits its own const operations as Core ML requires.
  void begin_function();
  // Serializes one Core ML ML Program containing every completed function plus
  // the current body, in `specs` order. `specs.size()` must equal the number of
  // completed bodies plus one. The description lists one
  // functionDescription per function and names `default_function` as default.
  std::string serialize_multi_function_model(const std::vector<ModelSpec> &specs,
                                             const std::string &default_function) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mlprogram
}  // namespace ghostane
