#include "mlprogram_writer.h"

#include <cstring>
#include <map>
#include <stdexcept>
#include <string_view>

namespace ghostane {
namespace mlprogram {
namespace {

void append_varint(std::string &out, std::uint64_t value) {
  while (value >= 0x80) {
    out.push_back(static_cast<char>((value & 0x7f) | 0x80));
    value >>= 7;
  }
  out.push_back(static_cast<char>(value));
}

void append_tag(std::string &out, int field_number, int wire_type) {
  append_varint(out, (static_cast<std::uint64_t>(field_number) << 3) | static_cast<std::uint64_t>(wire_type));
}

void field_varint(std::string &out, int field_number, std::uint64_t value) {
  append_tag(out, field_number, 0);
  append_varint(out, value);
}

void field_message(std::string &out, int field_number, std::string_view bytes) {
  append_tag(out, field_number, 2);
  append_varint(out, bytes.size());
  out.append(bytes);
}

void append_little_u32(std::string &out, std::uint32_t value) {
  for (int i = 0; i < 4; ++i) out.push_back(static_cast<char>((value >> (8 * i)) & 0xff));
}

std::uint64_t unsigned32(std::int32_t value) {
  return static_cast<std::uint64_t>(static_cast<std::int64_t>(value));
}

std::int64_t element_count(const Shape &shape) {
  std::int64_t total = 1;
  for (const std::int64_t dim : shape) total *= dim;
  return total;
}

std::string shape_key(const Shape &shape) {
  std::string key;
  for (const std::int64_t dim : shape) {
    key.append(reinterpret_cast<const char *>(&dim), sizeof(dim));
  }
  return key;
}

// CoreML.Specification.MILSpec.ValueType { tensorType = 1 }
std::string serialize_value_type(int data_type, const Shape &shape) {
  std::string tensor;
  field_varint(tensor, 1, static_cast<std::uint64_t>(data_type));
  if (!shape.empty()) field_varint(tensor, 2, static_cast<std::uint64_t>(shape.size()));
  for (const std::int64_t dim : shape) {
    std::string constant;
    field_varint(constant, 1, static_cast<std::uint64_t>(dim));
    std::string dimension;
    field_message(dimension, 1, constant);
    field_message(tensor, 3, dimension);
  }
  std::string value_type;
  field_message(value_type, 1, tensor);
  return value_type;
}

// MILSpec.Value with a tensor immediate value (STRING scalar).
std::string serialize_string_value(const std::string &text) {
  std::string strings;
  field_message(strings, 1, text);
  std::string tensor;
  field_message(tensor, 4, strings);
  std::string immediate;
  field_message(immediate, 1, tensor);
  std::string value;
  field_message(value, 2, serialize_value_type(kDataTypeString, {}));
  field_message(value, 3, immediate);
  return value;
}

// MILSpec.Value with a tensor immediate value (INT32 scalar).
std::string serialize_i32_scalar_value(std::int32_t value) {
  std::string packed;
  append_varint(packed, unsigned32(value));
  std::string repeated;
  field_message(repeated, 1, packed);
  std::string tensor;
  field_message(tensor, 2, repeated);
  std::string immediate;
  field_message(immediate, 1, tensor);
  std::string out;
  field_message(out, 2, serialize_value_type(kDataTypeInt32, {}));
  field_message(out, 3, immediate);
  return out;
}

// MILSpec.Value with a typed tensor stored as an external weight blob.
std::string serialize_blob_value(int data_type, const Shape &shape, const std::string &file_name,
                                 std::uint64_t offset) {
  std::string out;
  field_message(out, 2, serialize_value_type(data_type, shape));
  std::string blob;
  field_message(blob, 1, file_name);
  field_varint(blob, 2, offset);
  field_message(out, 5, blob);
  return out;
}

std::string serialize_named_value_type(const std::string &name, int data_type, const Shape &shape) {
  std::string out;
  field_message(out, 1, name);
  field_message(out, 2, serialize_value_type(data_type, shape));
  return out;
}

std::string serialize_attribute_map_entry(const std::string &key, const std::string &value_bytes) {
  std::string entry;
  field_message(entry, 1, key);
  field_message(entry, 2, value_bytes);
  return entry;
}

std::string serialize_binding_name(const std::string &name) {
  std::string binding;
  field_message(binding, 1, name);
  return binding;
}

std::string serialize_argument_names(const std::vector<Value> &values) {
  std::string argument;
  for (const Value &value : values) field_message(argument, 1, serialize_binding_name(value.name));
  return argument;
}

// MILSpec.Argument with one literal binding carrying a Value. CoreML8
// constexpr ops pass their constant operands as inputs rather than attributes.
std::string serialize_literal_argument(const std::string &value_bytes) {
  std::string binding;
  field_message(binding, 2, value_bytes);
  std::string argument;
  field_message(argument, 1, binding);
  return argument;
}

// ArrayFeatureType.ArrayDataType values used by Model.description.
constexpr std::int64_t kArrayFloat16 = 65552;

std::string serialize_multi_array_type(const ModelFeature &feature) {
  std::string array;
  if (!feature.shape.empty()) {
    std::string packed;
    for (const std::int64_t dim : feature.shape) append_varint(packed, static_cast<std::uint64_t>(dim));
    field_message(array, 1, packed);
  }
  field_varint(array, 2, static_cast<std::uint64_t>(feature.coreml_data_type));
  std::string feature_type;
  field_message(feature_type, 5, array);
  return feature_type;
}

std::string serialize_feature_description(const ModelFeature &feature) {
  std::string out;
  field_message(out, 1, feature.name);
  field_message(out, 3, serialize_multi_array_type(feature));
  return out;
}

}  // namespace

std::uint64_t WeightBlobStore::append(const std::vector<std::uint8_t> &raw_bytes, std::uint32_t blob_version) {
  Entry entry;
  entry.offset = next_offset_;
  entry.size = raw_bytes.size();
  entry.blob_version = blob_version;
  entry.data = raw_bytes;
  const std::uint64_t padded = (entry.size + 63u) & ~static_cast<std::uint64_t>(63u);
  entries_.push_back(std::move(entry));
  next_offset_ += 64 + padded;
  return entries_.back().offset;
}

std::size_t WeightBlobStore::count() const { return entries_.size(); }
std::uint64_t WeightBlobStore::file_size() const { return next_offset_; }

std::string WeightBlobStore::serialize() const {
  std::string out(64, '\0');
  if (out.size() < 64) throw std::runtime_error("weight header allocation failed");
  std::uint32_t count = static_cast<std::uint32_t>(entries_.size());
  std::uint32_t version = 2;
  std::memcpy(out.data(), &count, 4);
  std::memcpy(out.data() + 4, &version, 4);
  for (const Entry &entry : entries_) {
    if (out.size() != entry.offset) throw std::runtime_error("weight blob offset invariant violated");
    std::string header(64, '\0');
    const std::uint32_t magic = 0xdeadbeefu;
    std::memcpy(header.data(), &magic, 4);
    std::memcpy(header.data() + 4, &entry.blob_version, 4);
    std::memcpy(header.data() + 8, &entry.size, 8);
    const std::uint64_t data_offset = entry.offset + 64;
    std::memcpy(header.data() + 16, &data_offset, 8);
    out += header;
    out.append(reinterpret_cast<const char *>(entry.data.data()), entry.data.size());
    const std::size_t padded = static_cast<std::size_t>((entry.size + 63u) & ~static_cast<std::uint64_t>(63u));
    out.append(padded - entry.data.size(), '\0');
  }
  if (out.size() != next_offset_) throw std::runtime_error("weight blob file size invariant violated");
  return out;
}

struct MilProgram::Impl {
  struct OpNode {
    std::string serialized;
  };
  std::string weight_file_name;
  std::vector<OpNode> operations;
  std::vector<std::vector<OpNode>> completed_functions;
  std::map<std::string, Value> immediate_cache;
  std::map<std::string, Value> blob_cache;
  // Blob payload offsets persist across functions so weights are stored once
  // in weight.bin, while blob const operations are re-emitted per function
  // body (each function block must define every value it references).
  std::map<std::string, std::uint64_t> blob_offsets;
  std::uint64_t counter = 0;

  std::string next_name() { return "op_" + std::to_string(++counter); }

  Value make_const(int data_type, const Shape &shape, const std::string &tensor_value,
                   const std::string &name_hint, const std::string &cache_key, bool cache) {
    if (cache) {
      const auto it = immediate_cache.find(cache_key);
      if (it != immediate_cache.end()) return it->second;
    }
    const std::string name = next_name();
    std::string value;
    field_message(value, 2, serialize_value_type(data_type, shape));
    std::string immediate;
    field_message(immediate, 1, tensor_value);
    field_message(value, 3, immediate);
    std::string operation;
    field_message(operation, 1, "const");
    field_message(operation, 3, serialize_named_value_type(name, data_type, shape));
    field_message(operation, 5, serialize_attribute_map_entry("val", value));
    field_message(operation, 5, serialize_attribute_map_entry("name", serialize_string_value(name)));
    (void)name_hint;
    operations.push_back({std::move(operation)});
    Value result{name, data_type, shape};
    if (cache) immediate_cache.emplace(cache_key, result);
    return result;
  }
};

MilProgram::MilProgram(std::string weight_file_name) : impl_(std::make_unique<Impl>()) {
  impl_->weight_file_name = std::move(weight_file_name);
}
MilProgram::~MilProgram() = default;

Value MilProgram::const_bool(bool value) {
  std::string repeated;
  field_message(repeated, 1, std::string(1, value ? '\x01' : '\x00'));
  std::string tensor;
  field_message(tensor, 3, repeated);
  return impl_->make_const(kDataTypeBool, {}, tensor, "bool", std::string("bool:") + (value ? "1" : "0"),
                           true);
}

Value MilProgram::const_bools(const std::vector<bool> &values) {
  std::string packed;
  for (const bool value : values) packed.push_back(value ? '\x01' : '\x00');
  std::string repeated;
  field_message(repeated, 1, packed);
  std::string tensor;
  field_message(tensor, 3, repeated);
  std::string key = "bools:" + std::to_string(values.size()) + ":";
  key += packed;
  return impl_->make_const(kDataTypeBool, {static_cast<std::int64_t>(values.size())}, tensor, "bools", key,
                           true);
}

Value MilProgram::const_i32(const std::vector<std::int32_t> &values, const Shape &shape) {
  if (element_count(shape) != static_cast<std::int64_t>(values.size())) {
    throw std::runtime_error("const_i32 value count does not match shape");
  }
  std::string packed;
  for (const std::int32_t value : values) append_varint(packed, unsigned32(value));
  std::string repeated;
  field_message(repeated, 1, packed);
  std::string tensor;
  field_message(tensor, 2, repeated);
  std::string key = "i32:" + shape_key(shape) + ":" + packed;
  return impl_->make_const(kDataTypeInt32, shape, tensor, "i32", key, true);
}

Value MilProgram::const_f32(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, 4);
  std::string packed;
  append_little_u32(packed, bits);
  std::string repeated;
  field_message(repeated, 1, packed);
  std::string tensor;
  field_message(tensor, 1, repeated);
  std::string key = "f32:" + packed;
  return impl_->make_const(kDataTypeFloat32, {}, tensor, "f32", key, true);
}

Value MilProgram::const_string(const std::string &value) {
  std::string strings;
  field_message(strings, 1, value);
  std::string tensor;
  field_message(tensor, 4, strings);
  std::string key = "str:" + value;
  return impl_->make_const(kDataTypeString, {}, tensor, "str", key, true);
}

Value MilProgram::const_f16_bytes(const std::vector<std::uint8_t> &raw_little_endian, const Shape &shape) {
  const std::int64_t expected = element_count(shape) * 2;
  if (static_cast<std::int64_t>(raw_little_endian.size()) != expected) {
    throw std::runtime_error("const_f16_bytes size does not match shape");
  }
  std::string raw(reinterpret_cast<const char *>(raw_little_endian.data()), raw_little_endian.size());
  std::string packed;
  field_message(packed, 1, raw);
  std::string tensor;
  field_message(tensor, 7, packed);
  std::string key = "f16b:" + shape_key(shape) + ":" + raw;
  return impl_->make_const(kDataTypeFloat16, shape, tensor, "f16", key, true);
}

Value MilProgram::const_f16_bits(const std::vector<std::uint16_t> &bits, const Shape &shape) {
  std::vector<std::uint8_t> raw;
  raw.reserve(bits.size() * 2);
  for (const std::uint16_t value : bits) {
    raw.push_back(static_cast<std::uint8_t>(value & 0xff));
    raw.push_back(static_cast<std::uint8_t>(value >> 8));
  }
  return const_f16_bytes(raw, shape);
}

Value MilProgram::const_blob(WeightBlobStore &store, const std::vector<std::uint8_t> &raw_little_endian,
                            const Shape &shape, const std::string &name_hint) {
  const std::int64_t expected = element_count(shape) * 2;
  if (static_cast<std::int64_t>(raw_little_endian.size()) != expected) {
    throw std::runtime_error("const_blob size does not match shape for " + name_hint);
  }
  std::string raw(reinterpret_cast<const char *>(raw_little_endian.data()), raw_little_endian.size());
  std::string key = shape_key(shape) + ":" + raw;
  const auto cached = impl_->blob_cache.find(key);
  if (cached != impl_->blob_cache.end()) return cached->second;
  const std::string name = impl_->next_name();
  std::uint64_t offset = 0;
  const auto known = impl_->blob_offsets.find(key);
  if (known != impl_->blob_offsets.end()) {
    offset = known->second;
  } else {
    offset = store.append(raw_little_endian);
    impl_->blob_offsets.emplace(key, offset);
  }
  std::string value;
  field_message(value, 2, serialize_value_type(kDataTypeFloat16, shape));
  std::string blob;
  field_message(blob, 1, impl_->weight_file_name);
  field_varint(blob, 2, offset);
  field_message(value, 5, blob);
  std::string operation;
  field_message(operation, 1, "const");
  field_message(operation, 3, serialize_named_value_type(name, kDataTypeFloat16, shape));
  field_message(operation, 5, serialize_attribute_map_entry("val", value));
  field_message(operation, 5, serialize_attribute_map_entry("name", serialize_string_value(name)));
  impl_->operations.push_back({std::move(operation)});
  Value result{name, kDataTypeFloat16, shape};
  impl_->blob_cache.emplace(std::move(key), result);
  (void)name_hint;
  return result;
}

Value MilProgram::constexpr_affine_dequantize(WeightBlobStore &store,
                                              const std::vector<std::uint8_t> &quantized_int8,
                                              const Shape &shape,
                                              const std::vector<std::uint16_t> &scale_fp16_bits,
                                              const Shape &scale_shape,
                                              const std::vector<std::uint8_t> &zero_point_int8,
                                              int axis, const std::string &name_hint) {
  (void)name_hint;
  if (shape.empty() || shape.size() != 2) {
    throw std::runtime_error("constexpr_affine_dequantize requires a non-empty 2-D quantized_data shape");
  }
  for (const std::int64_t dim : shape) {
    if (dim <= 0) throw std::runtime_error("constexpr_affine_dequantize dimensions must be positive");
  }
  int normalized_axis = axis < 0 ? axis + static_cast<int>(shape.size()) : axis;
  if (normalized_axis < 0 || normalized_axis >= static_cast<int>(shape.size())) {
    throw std::runtime_error("constexpr_affine_dequantize axis is out of range");
  }
  const std::uint64_t elements = static_cast<std::uint64_t>(element_count(shape));
  if (quantized_int8.size() != elements) {
    throw std::runtime_error("constexpr_affine_dequantize quantized_data has " +
                             std::to_string(quantized_int8.size()) + " bytes, expected " +
                             std::to_string(shape[0]) + " * " + std::to_string(shape[1]) +
                             " = " + std::to_string(elements));
  }
  if (scale_shape.size() != 1 || scale_shape[0] != shape[static_cast<std::size_t>(normalized_axis)]) {
    throw std::runtime_error("constexpr_affine_dequantize scale shape must be one-dimensional with " +
                             std::to_string(shape[static_cast<std::size_t>(normalized_axis)]) +
                             " values (one scale per channel on axis " + std::to_string(normalized_axis) + ")");
  }
  const std::size_t channels = static_cast<std::size_t>(scale_shape[0]);
  if (scale_fp16_bits.size() != channels) {
    throw std::runtime_error("constexpr_affine_dequantize scale count " +
                             std::to_string(scale_fp16_bits.size()) + " does not match scale shape " +
                             std::to_string(channels));
  }
  if (zero_point_int8.size() != channels) {
    throw std::runtime_error("constexpr_affine_dequantize zero_point count " +
                             std::to_string(zero_point_int8.size()) +
                             " does not match one zero point per channel");
  }

  // ML Program's execution-plan loader distinguishes compressed INT8 blobs
  // (entry version 4) from dense FP16 blobs (entry version 1). A mismatched
  // version compiles but fails plan construction with Core ML error -14.
  const std::uint64_t q_offset = store.append(quantized_int8, 4u);
  std::vector<std::uint8_t> scale_bytes;
  scale_bytes.reserve(channels * 2);
  for (const std::uint16_t bits : scale_fp16_bits) {
    scale_bytes.push_back(static_cast<std::uint8_t>(bits & 0xffu));
    scale_bytes.push_back(static_cast<std::uint8_t>(bits >> 8));
  }
  const std::uint64_t scale_offset = store.append(scale_bytes, 1u);
  const std::uint64_t zero_offset = store.append(zero_point_int8, 4u);

  const std::string name = impl_->next_name();
  std::string operation;
  field_message(operation, 1, "constexpr_affine_dequantize");
  field_message(operation, 3, serialize_named_value_type(name, kDataTypeFloat16, shape));
  auto add_attribute = [&](const std::string &key, const std::string &value) {
    field_message(operation, 5, serialize_attribute_map_entry(key, value));
  };
  add_attribute("axis", serialize_i32_scalar_value(normalized_axis));
  add_attribute("name", serialize_string_value(name));
  add_attribute("quantized_data", serialize_blob_value(kDataTypeInt8, shape, impl_->weight_file_name, q_offset));
  add_attribute("scale", serialize_blob_value(kDataTypeFloat16, scale_shape, impl_->weight_file_name, scale_offset));
  add_attribute("zero_point",
                serialize_blob_value(kDataTypeInt8, scale_shape, impl_->weight_file_name, zero_offset));
  impl_->operations.push_back({std::move(operation)});
  return Value{name, kDataTypeFloat16, shape};
}


Value MilProgram::quantize_fp16_to_int8(const Value &input, const std::vector<std::uint16_t> &scale_fp16_bits,
                                        int axis, const std::string &name_hint) {
  (void)name_hint;
  if (input.data_type != kDataTypeFloat16) {
    throw std::runtime_error("quantize activation input must be float16 for W8A8");
  }
  if (input.shape.empty()) throw std::runtime_error("quantize activation input must have rank >= 1");
  const int normalized_axis = axis < 0 ? axis + static_cast<int>(input.shape.size()) : axis;
  if (normalized_axis < 0 || normalized_axis >= static_cast<int>(input.shape.size())) {
    throw std::runtime_error("quantize activation axis is out of range");
  }
  const std::size_t channels = static_cast<std::size_t>(input.shape[static_cast<std::size_t>(normalized_axis)]);
  if (channels == 0 || scale_fp16_bits.size() != channels) {
    throw std::runtime_error("quantize activation per-input-channel scale count " +
                             std::to_string(scale_fp16_bits.size()) + " does not match " + std::to_string(channels) +
                             " input channels on axis " + std::to_string(normalized_axis));
  }
  for (const std::uint16_t bits : scale_fp16_bits) {
    if ((bits & 0x7c00u) == 0x7c00u || bits == 0) {
      throw std::runtime_error("quantize activation scale must be a positive finite fp16 value");
    }
  }
  const Value scale = const_f16_bits(scale_fp16_bits, {static_cast<std::int64_t>(channels)});
  const Value output_dtype = const_string("int8");
  const Value axis_value = const_i32({axis}, {});
  return op("quantize", {{"input", {input}}, {"scale", {scale}}, {"output_dtype", {output_dtype}}, {"axis", {axis_value}}},
            kDataTypeInt8, input.shape);
}

Value MilProgram::dequantize_int8_to_fp16(const Value &input, const std::vector<std::uint16_t> &scale_fp16_bits,
                                          int axis, const std::string &name_hint) {
  (void)name_hint;
  if (input.data_type != kDataTypeInt8) {
    throw std::runtime_error("dequantize activation input must be int8 for W8A8");
  }
  if (input.shape.empty()) throw std::runtime_error("dequantize activation input must have rank >= 1");
  const int normalized_axis = axis < 0 ? axis + static_cast<int>(input.shape.size()) : axis;
  if (normalized_axis < 0 || normalized_axis >= static_cast<int>(input.shape.size())) {
    throw std::runtime_error("dequantize activation axis is out of range");
  }
  const std::size_t channels = static_cast<std::size_t>(input.shape[static_cast<std::size_t>(normalized_axis)]);
  if (channels == 0 || scale_fp16_bits.size() != channels) {
    throw std::runtime_error("dequantize activation per-input-channel scale count " +
                             std::to_string(scale_fp16_bits.size()) + " does not match " + std::to_string(channels) +
                             " input channels on axis " + std::to_string(normalized_axis));
  }
  for (const std::uint16_t bits : scale_fp16_bits) {
    if ((bits & 0x7c00u) == 0x7c00u || bits == 0) {
      throw std::runtime_error("dequantize activation scale must be a positive finite fp16 value");
    }
  }
  const Value scale = const_f16_bits(scale_fp16_bits, {static_cast<std::int64_t>(channels)});
  const Value axis_value = const_i32({axis}, {});
  return op("dequantize", {{"input", {input}}, {"scale", {scale}}, {"axis", {axis_value}}}, kDataTypeFloat16,
            input.shape);
}


namespace {
void validate_scalar_scale_bits(std::uint16_t bits, const char *op) {
  if ((bits & 0x7c00u) == 0x7c00u || bits == 0) {
    throw std::runtime_error(std::string(op) + " activation scalar scale must be a positive finite fp16 value");
  }
}
}  // namespace

Value MilProgram::quantize_fp16_to_int8_scalar(const Value &input, std::uint16_t scale_fp16_bits,
                                               const std::string &name_hint) {
  (void)name_hint;
  if (input.data_type != kDataTypeFloat16) {
    throw std::runtime_error("quantize activation input must be float16 for W8A8");
  }
  if (input.shape.empty()) throw std::runtime_error("quantize activation input must have rank >= 1");
  validate_scalar_scale_bits(scale_fp16_bits, "quantize");
  const Value scale = const_f16_bits({scale_fp16_bits}, {});
  const Value output_dtype = const_string("int8");
  return op("quantize", {{"input", {input}}, {"scale", {scale}}, {"output_dtype", {output_dtype}}}, kDataTypeInt8,
            input.shape);
}

Value MilProgram::dequantize_int8_to_fp16_scalar(const Value &input, std::uint16_t scale_fp16_bits,
                                                 const std::string &name_hint) {
  (void)name_hint;
  if (input.data_type != kDataTypeInt8) {
    throw std::runtime_error("dequantize activation input must be int8 for W8A8");
  }
  if (input.shape.empty()) throw std::runtime_error("dequantize activation input must have rank >= 1");
  validate_scalar_scale_bits(scale_fp16_bits, "dequantize");
  const Value scale = const_f16_bits({scale_fp16_bits}, {});
  return op("dequantize", {{"input", {input}}, {"scale", {scale}}}, kDataTypeFloat16, input.shape);
}

Value MilProgram::constexpr_blockwise_shift_scale(WeightBlobStore &store,
                                                  const std::vector<std::uint8_t> &packed_int4_data,
                                                  const Shape &data_shape,
                                                  const std::vector<std::uint16_t> &scale_fp16_bits,
                                                  const Shape &scale_shape,
                                                  const std::string &name_hint) {
  (void)name_hint;
  if (data_shape.empty()) {
    throw std::runtime_error("constexpr_blockwise_shift_scale requires a non-empty data shape");
  }
  for (const std::int64_t dim : data_shape) {
    if (dim <= 0) throw std::runtime_error("constexpr_blockwise_shift_scale data dimensions must be positive");
  }
  if (scale_shape.size() != data_shape.size()) {
    throw std::runtime_error("constexpr_blockwise_shift_scale scale_shape must have the same rank as data_shape");
  }
  std::int64_t scale_count = 1;
  for (std::size_t i = 0; i < scale_shape.size(); ++i) {
    if (scale_shape[i] <= 0) {
      throw std::runtime_error("constexpr_blockwise_shift_scale scale dimensions must be positive");
    }
    if (data_shape[i] % scale_shape[i] != 0) {
      throw std::runtime_error("constexpr_blockwise_shift_scale scale dimensions must divide the corresponding data dimensions");
    }
    scale_count *= scale_shape[i];
  }
  const std::int64_t elements = element_count(data_shape);
  const std::size_t expected_packed = static_cast<std::size_t>((elements + 1) / 2);
  if (packed_int4_data.size() != expected_packed) {
    throw std::runtime_error("constexpr_blockwise_shift_scale packed_int4_data has " +
                             std::to_string(packed_int4_data.size()) + " bytes, expected " +
                             std::to_string(expected_packed) + " for " + std::to_string(elements) +
                             " logical int4 elements");
  }
  if (static_cast<std::int64_t>(scale_fp16_bits.size()) != scale_count) {
    throw std::runtime_error("constexpr_blockwise_shift_scale scale count " +
                             std::to_string(scale_fp16_bits.size()) + " does not match scale_shape (" +
                             std::to_string(scale_count) + " blocks)");
  }
  // Core ML weight.bin entry versions verified against coremltools 9.0:
  // nibble-packed INT4 payloads use version 8, dense FP16 uses version 1.
  const std::uint64_t data_offset = store.append(packed_int4_data, 8u);
  std::vector<std::uint8_t> scale_bytes;
  scale_bytes.reserve(scale_fp16_bits.size() * 2);
  for (const std::uint16_t bits : scale_fp16_bits) {
    scale_bytes.push_back(static_cast<std::uint8_t>(bits & 0xffu));
    scale_bytes.push_back(static_cast<std::uint8_t>(bits >> 8));
  }
  const std::uint64_t scale_offset = store.append(scale_bytes, 1u);
  const std::string name = impl_->next_name();
  std::string operation;
  field_message(operation, 1, "constexpr_blockwise_shift_scale");
  auto add_input = [&](const std::string &key, const std::string &value) {
    std::string entry;
    field_message(entry, 1, key);
    field_message(entry, 2, serialize_literal_argument(value));
    field_message(operation, 2, entry);
  };
  add_input("data", serialize_blob_value(kDataTypeInt4, data_shape, impl_->weight_file_name, data_offset));
  add_input("scale", serialize_blob_value(kDataTypeFloat16, scale_shape, impl_->weight_file_name, scale_offset));
  field_message(operation, 3, serialize_named_value_type(name, kDataTypeFloat16, data_shape));
  field_message(operation, 5, serialize_attribute_map_entry("name", serialize_string_value(name)));
  impl_->operations.push_back({std::move(operation)});
  return Value{name, kDataTypeFloat16, data_shape};
}

Value MilProgram::op(const std::string &type, const Inputs &inputs, int out_data_type, const Shape &out_shape,
                     const std::string &out_name) {
  const std::string name = out_name.empty() ? impl_->next_name() : out_name;
  std::string operation;
  field_message(operation, 1, type);
  for (const auto &[key, values] : inputs) {
    std::string entry;
    field_message(entry, 1, key);
    field_message(entry, 2, serialize_argument_names(values));
    field_message(operation, 2, entry);
  }
  field_message(operation, 3, serialize_named_value_type(name, out_data_type, out_shape));
  field_message(operation, 5, serialize_attribute_map_entry("name", serialize_string_value(name)));
  impl_->operations.push_back({std::move(operation)});
  return Value{name, out_data_type, out_shape};
}

std::size_t MilProgram::operation_count() const { return impl_->operations.size(); }

void MilProgram::begin_function() {
  impl_->completed_functions.push_back(std::move(impl_->operations));
  impl_->operations.clear();
  // Immediates and blob const operations belong to one function body; emit
  // fresh const operations for the next body while keeping weight offsets.
  impl_->immediate_cache.clear();
  impl_->blob_cache.clear();
}

namespace {

std::string serialize_function_description(const ModelSpec &spec) {
  std::string function_description;
  field_message(function_description, 1, spec.function_name);
  for (const ModelFeature &input : spec.inputs) {
    field_message(function_description, 2, serialize_feature_description(input));
  }
  for (const ModelFeature &output : spec.outputs) {
    field_message(function_description, 3, serialize_feature_description(output));
  }
  return function_description;
}

template <typename OpNode>
std::string serialize_function(const ModelSpec &spec, const std::vector<OpNode> &operations) {
  std::string function;
  for (const ModelFeature &input : spec.inputs) {
    field_message(function, 1,
                  serialize_named_value_type(input.name,
                                             static_cast<int>(input.coreml_data_type == kArrayFloat16
                                                                  ? kDataTypeFloat16
                                                                  : kDataTypeFloat32),
                                             input.shape));
  }
  field_message(function, 2, spec.opset);
  std::string block;
  for (const ModelFeature &output : spec.outputs) field_message(block, 2, output.name);
  for (const auto &op : operations) field_message(block, 3, op.serialized);
  std::string specialization_entry;
  field_message(specialization_entry, 1, spec.opset);
  field_message(specialization_entry, 2, block);
  field_message(function, 3, specialization_entry);
  return function;
}

}  // namespace

std::string MilProgram::serialize_model(const ModelSpec &spec) const {
  const std::string function = serialize_function(spec, impl_->operations);
  const bool classic = spec.classic_single_function || spec.classic_single_function_description;
  const std::string mil_function_name = classic ? "main" : spec.function_name;
  std::string program;
  field_varint(program, 1, 1);
  std::string function_entry;
  field_message(function_entry, 1, mil_function_name);
  field_message(function_entry, 2, function);
  field_message(program, 2, function_entry);
  std::string description;
  if (classic) {
    for (const ModelFeature &input : spec.inputs) {
      field_message(description, 1, serialize_feature_description(input));
    }
    for (const ModelFeature &output : spec.outputs) {
      field_message(description, 10, serialize_feature_description(output));
    }
  } else {
    field_message(description, 20, serialize_function_description(spec));
    field_message(description, 21, spec.function_name);
  }

  // CoreML.Specification.Model { int32 specificationVersion = 1; ModelDescription description = 2; mlProgram = 502; }
  std::string model;
  field_varint(model, 1, spec.specification_version);
  field_message(model, 2, description);
  field_message(model, 502, program);
  return model;
}

std::string MilProgram::serialize_multi_function_model(const std::vector<ModelSpec> &specs,
                                                       const std::string &default_function) const {
  if (specs.empty()) throw std::runtime_error("multi-function model requires at least one function");
  if (specs.size() != impl_->completed_functions.size() + 1) {
    throw std::runtime_error("multi-function model specification count does not match committed function bodies");
  }
  std::string program;
  field_varint(program, 1, 1);
  std::string description;
  for (std::size_t i = 0; i < specs.size(); ++i) {
    const auto &operations =
        i < impl_->completed_functions.size() ? impl_->completed_functions[i] : impl_->operations;
    const std::string function = serialize_function(specs[i], operations);
    std::string function_entry;
    field_message(function_entry, 1, specs[i].function_name);
    field_message(function_entry, 2, function);
    field_message(program, 2, function_entry);
    field_message(description, 20, serialize_function_description(specs[i]));
  }
  field_message(description, 21, default_function);
  std::string model;
  field_varint(model, 1, 9);
  field_message(model, 2, description);
  field_message(model, 502, program);
  return model;
}

}  // namespace mlprogram
}  // namespace ghostane