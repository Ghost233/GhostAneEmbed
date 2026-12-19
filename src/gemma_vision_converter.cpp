#include "gemma_vision_converter.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "coreml_cache.h"
#include "gemma_mlx_converter.h"
#include "json_dom.h"
#include "mlprogram_writer.h"
#include "wemm_weights.h"

namespace ghostane {
namespace {

namespace fs = std::filesystem;
namespace mlp = mlprogram;

constexpr int kHidden = kGemmaVisionConvHidden;
constexpr int kLayers = kGemmaVisionConvLayers;
constexpr int kHeads = kGemmaVisionConvHeads;
constexpr int kHeadDim = kGemmaVisionConvHeadDim;
constexpr int kIntermediate = kGemmaVisionConvIntermediate;
constexpr int kTextHidden = kGemmaVisionConvTextHidden;
constexpr int kPatchSize = kGemmaVisionConvPatchSize;
constexpr int kPooling = kGemmaVisionConvPooling;
constexpr int kPosRows = kGemmaVisionConvPosRows;
constexpr int kTableRows = kGemmaVisionConvTableRows;
constexpr double kRmsEps = 1e-6;
constexpr double kRopeTheta = 100.0;
constexpr const char *kPositionTensor = "vision_tower.patch_embedder.position_embedding_table";
constexpr const char *kPatchTensor = "vision_tower.patch_embedder.input_proj.weight";
constexpr const char *kProjectionTensor = "embed_vision.embedding_projection.weight";

bool regular_file(const std::string &path) {
  std::error_code ec;
  return fs::is_regular_file(path, ec);
}

std::string read_text_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read '" + path + "'");
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

void write_bytes_file(const std::string &path, const std::string &content) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("cannot write '" + path + "'");
  out.write(content.data(), static_cast<std::streamsize>(content.size()));
  if (!out) throw std::runtime_error("cannot write '" + path + "'");
}

const std::string &member_string(const Json &object, const char *key, const std::string &context) {
  const Json *value = object.find(key);
  if (value == nullptr || !value->is_string()) {
    throw std::runtime_error(context + ": missing string '" + key + "'");
  }
  return value->as_string();
}

int member_int(const Json &object, const char *key, const std::string &context) {
  const Json *value = object.find(key);
  if (value == nullptr || !value->is_number()) {
    throw std::runtime_error(context + ": missing integer '" + key + "'");
  }
  return value->as_int();
}

double member_number(const Json &object, const char *key, const std::string &context) {
  const Json *value = object.find(key);
  if (value == nullptr || !value->is_number()) {
    throw std::runtime_error(context + ": missing number '" + key + "'");
  }
  return value->as_number();
}

std::int64_t product(const std::vector<std::int64_t> &shape) {
  std::int64_t n = 1;
  for (std::int64_t d : shape) n *= d;
  return n;
}

mlp::Shape broadcast_shape(const mlp::Shape &a, const mlp::Shape &b) {
  mlp::Shape out;
  const std::size_t rank = std::max(a.size(), b.size());
  out.resize(rank);
  for (std::size_t i = 0; i < rank; ++i) {
    const std::int64_t da = i < a.size() ? a[a.size() - 1 - i] : 1;
    const std::int64_t db = i < b.size() ? b[b.size() - 1 - i] : 1;
    if (da != db && da != 1 && db != 1) throw std::runtime_error("incompatible tensor shapes for broadcast");
    out[rank - 1 - i] = std::max(da, db);
  }
  return out;
}

std::vector<std::uint8_t> f16_bytes(const std::vector<std::uint16_t> &bits) {
  std::vector<std::uint8_t> raw;
  raw.reserve(bits.size() * 2);
  for (std::uint16_t v : bits) {
    raw.push_back(static_cast<std::uint8_t>(v & 0xff));
    raw.push_back(static_cast<std::uint8_t>(v >> 8));
  }
  return raw;
}

std::string shape_string(const std::vector<std::int64_t> &shape) {
  std::string out = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i != 0) out += ",";
    out += std::to_string(shape[i]);
  }
  return out + "]";
}

struct VisionTensorSpec {
  std::string name;
  std::vector<std::int64_t> shape;
};

std::vector<VisionTensorSpec> vision_tensor_inventory() {
  std::vector<VisionTensorSpec> out;
  out.push_back({kPatchTensor, {kHidden, kHidden}});
  for (int li = 0; li < kLayers; ++li) {
    const std::string p = "vision_tower.encoder.layers." + std::to_string(li) + ".";
    out.push_back({p + "input_layernorm.weight", {kHidden}});
    out.push_back({p + "post_attention_layernorm.weight", {kHidden}});
    out.push_back({p + "pre_feedforward_layernorm.weight", {kHidden}});
    out.push_back({p + "post_feedforward_layernorm.weight", {kHidden}});
    out.push_back({p + "self_attn.q_proj.linear.weight", {kHidden, kHidden}});
    out.push_back({p + "self_attn.k_proj.linear.weight", {kHidden, kHidden}});
    out.push_back({p + "self_attn.v_proj.linear.weight", {kHidden, kHidden}});
    out.push_back({p + "self_attn.o_proj.linear.weight", {kHidden, kHidden}});
    out.push_back({p + "self_attn.q_norm.weight", {kHeadDim}});
    out.push_back({p + "self_attn.k_norm.weight", {kHeadDim}});
    out.push_back({p + "mlp.gate_proj.linear.weight", {kIntermediate, kHidden}});
    out.push_back({p + "mlp.up_proj.linear.weight", {kIntermediate, kHidden}});
    out.push_back({p + "mlp.down_proj.linear.weight", {kHidden, kIntermediate}});
  }
  out.push_back({kProjectionTensor, {kTextHidden, kHidden}});
  return out;
}

Json load_vision_architecture(const std::string &model_dir) {
  if (!regular_file(model_dir + "/config.json")) {
    throw std::runtime_error("EmbeddingGemma 2 safetensors source is missing 'config.json'");
  }
  if (!regular_file(model_dir + "/model.safetensors")) {
    throw std::runtime_error("EmbeddingGemma 2 safetensors source is missing 'model.safetensors'");
  }
  Json config = Json::parse(read_text_file(model_dir + "/config.json"));
  if (member_string(config, "model_type", "config") != "embedding_gemma2") {
    throw std::runtime_error("config.json is not an EmbeddingGemma 2 model (model_type != embedding_gemma2)");
  }
  const Json *vision = config.find("vision_config");
  if (vision == nullptr || !vision->is_object()) {
    throw std::runtime_error("config.json has no vision_config: source is text-only and has no convertible vision weights");
  }
  const std::string ctx = "vision_config";
  if (member_int(*vision, "hidden_size", ctx) != kHidden ||
      member_int(*vision, "num_hidden_layers", ctx) != kLayers ||
      member_int(*vision, "num_attention_heads", ctx) != kHeads ||
      member_int(*vision, "num_key_value_heads", ctx) != kHeads ||
      member_int(*vision, "head_dim", ctx) != kHeadDim ||
      member_int(*vision, "intermediate_size", ctx) != kIntermediate ||
      member_int(*vision, "patch_size", ctx) != kPatchSize ||
      member_int(*vision, "pooling_kernel_size", ctx) != kPooling ||
      member_int(*vision, "position_embedding_size", ctx) != kPosRows) {
    throw std::runtime_error("vision_config does not match the supported official EmbeddingGemma 2 vision tower dimensions");
  }
  const Json *rope = vision->find("rope_parameters");
  if (rope == nullptr || !rope->is_object()) {
    throw std::runtime_error("vision_config: missing object 'rope_parameters'");
  }
  if (member_number(*rope, "rope_theta", "vision_config.rope_parameters") != kRopeTheta) {
    throw std::runtime_error("vision_config: unsupported rope_theta (expected 100.0)");
  }
  const Json *rope_type = rope->find("rope_type");
  if (rope_type != nullptr && (!rope_type->is_string() || rope_type->as_string() != "axial")) {
    throw std::runtime_error("vision_config: unsupported rope_type (expected axial)");
  }
  const Json *standardize = vision->find("standardize");
  if (standardize != nullptr && (!standardize->is_bool() || standardize->as_bool())) {
    throw std::runtime_error("vision_config: standardize=true is not supported (official model uses false)");
  }
  const double eps = member_number(*vision, "rms_norm_eps", ctx);
  if (!(eps > 0.0) || std::fabs(eps - kRmsEps) > 1e-12) {
    throw std::runtime_error("vision_config: unsupported rms_norm_eps (expected 1e-6)");
  }
  const Json *text = config.find("text_config");
  if (text != nullptr && text->is_object() && text->contains("hidden_size") &&
      member_int(*text, "hidden_size", "text_config") != kTextHidden) {
    throw std::runtime_error("text_config hidden_size does not match EmbeddingGemma 2 (expected 512)");
  }
  return config;
}

// Shared position-table extraction for raw safetensors and MLX multi-tower
// vision sources: first 1024 rows of each axis -> FP16 IEEE RNE bits.
bool extract_vision_position_table_fp16(const SafetensorsFile &file, bool allow_f16,
                                        const std::vector<std::int64_t> &expected_shape,
                                        std::vector<std::uint16_t> *bits, std::string *error) {
  try {
    if (expected_shape != std::vector<std::int64_t>({2, kPosRows, kHidden})) {
      throw std::runtime_error("position table expected shape must be [2,10240,768]");
    }
    if (!file.contains(kPositionTensor)) {
      throw std::runtime_error("model.safetensors is missing vision tensor '" + std::string(kPositionTensor) + "'");
    }
    const SafetensorInfo info = file.info(kPositionTensor);
    const bool supported = info.dtype == "BF16" || info.dtype == "F32" || (allow_f16 && info.dtype == "F16");
    if (!supported) {
      throw std::runtime_error("tensor '" + std::string(kPositionTensor) + "' has unsupported dtype '" + info.dtype +
                               "' (expected " + (allow_f16 ? "BF16, F32 or F16" : "BF16 or F32") + ")");
    }
    if (info.shape != expected_shape) {
      throw std::runtime_error("tensor '" + std::string(kPositionTensor) + "' shape mismatch: found " +
                               shape_string(info.shape) + ", expected " + shape_string(expected_shape));
    }
    const std::vector<float> values = file.to_float32(kPositionTensor);
    if (values.size() != static_cast<std::size_t>(2 * kPosRows * kHidden)) {
      throw std::runtime_error("position table decoded element count mismatch");
    }
    bits->clear();
    bits->reserve(static_cast<std::size_t>(2 * kTableRows * kHidden));
    for (int axis = 0; axis < 2; ++axis) {
      for (int row = 0; row < kTableRows; ++row) {
        const std::size_t base = (static_cast<std::size_t>(axis) * kPosRows + row) * kHidden;
        for (int k = 0; k < kHidden; ++k) {
          const float value = values[base + static_cast<std::size_t>(k)];
          if (!std::isfinite(value)) {
            throw std::runtime_error("tensor '" + std::string(kPositionTensor) +
                                     "' contains a non-finite value in the retained position table rows");
          }
          const std::uint16_t converted = float32_to_float16_bits(value);
          if ((converted & 0x7c00u) == 0x7c00u) {
            throw std::runtime_error("tensor '" + std::string(kPositionTensor) +
                                     "' contains a value that overflows FP16 in the retained position table rows");
          }
          bits->push_back(converted);
        }
      }
    }
    return true;
  } catch (const std::exception &e) {
    if (error != nullptr) *error = e.what();
    return false;
  }
}

class SafetensorsVisionSource final : public GemmaVisionTensorSource {
 public:
  explicit SafetensorsVisionSource(const SafetensorsFile &file) : file_(file) {}

  bool read_fp16(const std::string &name, const std::vector<std::int64_t> &expected_shape,
                 std::vector<std::uint16_t> *bits, GemmaWeightStats *stats, std::string *error) const override {
    return convert_safetensors_tensor_to_fp16(file_, name, expected_shape, bits, stats, error);
  }

  bool read_position_table_fp16(const std::vector<std::int64_t> &expected_shape,
                                std::vector<std::uint16_t> *bits, std::string *error) const override {
    return extract_vision_position_table_fp16(file_, false, expected_shape, bits, error);
  }

 private:
  const SafetensorsFile &file_;
};

// T54c2: MLX multi-tower vision tensor source. Planned quantized linear
// weights are dequantized on CPU by the shared MLX decoders (affine/MXFP/
// NVFP4); remaining high-precision tensors are read directly. The position
// embedding table is always high precision.
class MlxVisionTensorSource final : public GemmaVisionTensorSource {
 public:
  MlxVisionTensorSource(const SafetensorsFile &file, const GemmaMlxQuantizationPlan &plan)
      : file_(file), plan_(plan) {}

  bool read_fp16(const std::string &name, const std::vector<std::int64_t> &expected_shape,
                 std::vector<std::uint16_t> *bits, GemmaWeightStats *stats, std::string *error) const override {
    return gemma_mlx_read_tensor_fp16(file_, plan_, name, expected_shape, bits, stats, error);
  }

  bool read_position_table_fp16(const std::vector<std::int64_t> &expected_shape,
                                std::vector<std::uint16_t> *bits, std::string *error) const override {
    return extract_vision_position_table_fp16(file_, true, expected_shape, bits, error);
  }

 private:
  const SafetensorsFile &file_;
  const GemmaMlxQuantizationPlan &plan_;
};

// Owns the shared weight blobs so both functions reference identical blobs.
class VisionWeightStore {
 public:
  VisionWeightStore(const GemmaVisionTensorSource &source, mlp::MilProgram &program, mlp::WeightBlobStore &blobs,
                    GemmaWeightStats *stats)
      : source_(source), program_(program), blobs_(blobs), stats_(stats) {}

  mlp::Value weight(const std::string &name, const mlp::Shape &shape, const std::string &hint) {
    auto found = weight_bytes_.find(name);
    if (found == weight_bytes_.end()) {
      std::vector<std::uint16_t> bits;
      std::string error;
      if (!source_.read_fp16(name, shape, &bits, stats_, &error)) throw std::runtime_error(error);
      if (static_cast<std::int64_t>(bits.size()) != product(shape)) {
        throw std::runtime_error("FP16 bits shape mismatch for tensor " + name);
      }
      found = weight_bytes_.emplace(name, f16_bytes(bits)).first;
    }
    // const_blob emits a const operation in the current function body and
    // reuses the shared payload offset when the second function references it.
    return program_.const_blob(blobs_, found->second, shape, hint);
  }

  mlp::Value zero_bias(int width) {
    const std::vector<std::uint8_t> raw(static_cast<std::size_t>(width) * 2, 0);
    return program_.const_blob(blobs_, raw, {width}, "zero_bias");
  }

 private:
  const GemmaVisionTensorSource &source_;
  mlp::MilProgram &program_;
  mlp::WeightBlobStore &blobs_;
  GemmaWeightStats *stats_;
  std::map<std::string, std::vector<std::uint8_t>> weight_bytes_;
};

class VisionGraph {
 public:
  explicit VisionGraph(mlp::MilProgram &program) : program(program) {}

  mlp::Value scalar_f16(float value) { return program.const_f16_bits({float32_to_float16_bits(value)}, {}); }
  mlp::Value scalar_f16_bits(std::uint16_t bits) { return program.const_f16_bits({bits}, {}); }
  mlp::Value scalar_i32(std::int32_t value) { return program.const_i32({value}, {}); }
  mlp::Value scalar_bool(bool value) { return program.const_bool(value); }
  mlp::Value string(const std::string &value) { return program.const_string(value); }
  mlp::Value vector_i32(const std::vector<std::int32_t> &values) {
    return program.const_i32(values, {static_cast<std::int64_t>(values.size())});
  }
  mlp::Value vector_bool(const std::vector<bool> &values) { return program.const_bools(values); }
  mlp::Value const_f16_bits(const std::vector<std::uint16_t> &bits, const mlp::Shape &shape) {
    return program.const_f16_bits(bits, shape);
  }

  mlp::Value op(const std::string &type, const mlp::MilProgram::Inputs &inputs, int dtype, const mlp::Shape &shape,
                const std::string &out_name = "") {
    return program.op(type, inputs, dtype, shape, out_name);
  }

  mlp::Value add(mlp::Value x, mlp::Value y) {
    return op("add", {{"x", {x}}, {"y", {y}}}, mlp::kDataTypeFloat16, broadcast_shape(x.shape, y.shape));
  }
  mlp::Value sub(mlp::Value x, mlp::Value y) {
    return op("sub", {{"x", {x}}, {"y", {y}}}, mlp::kDataTypeFloat16, broadcast_shape(x.shape, y.shape));
  }
  mlp::Value mul(mlp::Value x, mlp::Value y) {
    return op("mul", {{"x", {x}}, {"y", {y}}}, mlp::kDataTypeFloat16, broadcast_shape(x.shape, y.shape));
  }
  mlp::Value real_div(mlp::Value x, mlp::Value y) {
    return op("real_div", {{"x", {x}}, {"y", {y}}}, mlp::kDataTypeFloat16, broadcast_shape(x.shape, y.shape));
  }
  mlp::Value maximum(mlp::Value x, mlp::Value y) {
    return op("maximum", {{"x", {x}}, {"y", {y}}}, mlp::kDataTypeFloat16, broadcast_shape(x.shape, y.shape));
  }
  mlp::Value unary(const std::string &type, mlp::Value x) {
    return op(type, {{"x", {x}}}, mlp::kDataTypeFloat16, x.shape);
  }
  mlp::Value abs(mlp::Value x) { return unary("abs", x); }
  mlp::Value tanh(mlp::Value x) { return unary("tanh", x); }
  mlp::Value cos(mlp::Value x) { return unary("cos", x); }
  mlp::Value sin(mlp::Value x) { return unary("sin", x); }
  mlp::Value inverse(mlp::Value x) {
    return op("inverse", {{"x", {x}}, {"epsilon", {scalar_f16(0.0f)}}}, mlp::kDataTypeFloat16, x.shape);
  }
  mlp::Value rsqrt(mlp::Value x) {
    return op("rsqrt", {{"x", {x}}, {"epsilon", {scalar_f16(0.0f)}}}, mlp::kDataTypeFloat16, x.shape);
  }
  mlp::Value expand_dims(mlp::Value x, std::int32_t axis) {
    mlp::Shape out = x.shape;
    if (axis < 0 || axis > static_cast<std::int32_t>(out.size())) throw std::runtime_error("expand_dims axis out of range");
    out.insert(out.begin() + axis, 1);
    return op("expand_dims", {{"axes", {vector_i32({axis})}}, {"x", {x}}}, x.data_type, out);
  }
  mlp::Value reshape(mlp::Value x, const mlp::Shape &shape) {
    return op("reshape", {{"x", {x}}, {"shape", {vector_i32(i32(shape))}}}, mlp::kDataTypeFloat16, shape);
  }
  mlp::Value transpose(mlp::Value x, const std::vector<std::int32_t> &perm) {
    mlp::Shape out;
    for (std::int32_t axis : perm) out.push_back(x.shape[static_cast<std::size_t>(axis)]);
    return op("transpose", {{"x", {x}}, {"perm", {vector_i32(perm)}}}, mlp::kDataTypeFloat16, out);
  }
  mlp::Value concat(const std::vector<mlp::Value> &values, std::int32_t axis) {
    if (values.empty()) throw std::runtime_error("concat requires values");
    mlp::Shape out = values.front().shape;
    const std::int32_t pos = axis < 0 ? static_cast<std::int32_t>(out.size()) + axis : axis;
    if (pos < 0 || pos >= static_cast<std::int32_t>(out.size())) throw std::runtime_error("concat axis out of range");
    out[static_cast<std::size_t>(pos)] = 0;
    for (const auto &v : values) {
      if (v.shape.size() != out.size()) throw std::runtime_error("concat rank mismatch");
      for (std::size_t d = 0; d < out.size(); ++d) {
        if (static_cast<std::int32_t>(d) != pos && v.shape[d] != out[d]) {
          throw std::runtime_error("concat shape mismatch");
        }
      }
      out[static_cast<std::size_t>(pos)] += v.shape[static_cast<std::size_t>(pos)];
    }
    return op("concat", {{"values", values}, {"axis", {scalar_i32(axis)}}, {"interleave", {scalar_bool(false)}}},
              mlp::kDataTypeFloat16, out);
  }
  mlp::Value slice_by_size(mlp::Value x, const std::vector<std::int32_t> &begin,
                           const std::vector<std::int32_t> &size) {
    if (begin.size() != x.shape.size() || size.size() != x.shape.size()) {
      throw std::runtime_error("slice rank mismatch");
    }
    mlp::Shape out;
    for (std::size_t d = 0; d < x.shape.size(); ++d) {
      const std::int64_t n = size[d] < 0 ? x.shape[d] - begin[d] : size[d];
      if (begin[d] < 0 || n < 0 || begin[d] + n > x.shape[d]) throw std::runtime_error("slice out of range");
      out.push_back(n);
    }
    return op("slice_by_size", {{"x", {x}}, {"begin", {vector_i32(begin)}}, {"size", {vector_i32(size)}}},
              mlp::kDataTypeFloat16, out);
  }
  mlp::Value linear(mlp::Value x, mlp::Value weight, mlp::Value bias, const std::string &out_name = "") {
    if (weight.shape.size() != 2 || x.shape.empty() || x.shape.back() != weight.shape[1]) {
      throw std::runtime_error("linear shape mismatch");
    }
    mlp::Shape out = x.shape;
    out.back() = weight.shape[0];
    return op("linear", {{"x", {x}}, {"weight", {weight}}, {"bias", {bias}}}, mlp::kDataTypeFloat16, out, out_name);
  }
  mlp::Value matmul(mlp::Value x, mlp::Value y, bool tx, bool ty) {
    if (x.shape.size() < 2 || y.shape.size() < 2) throw std::runtime_error("matmul rank < 2");
    const std::int64_t xm = tx ? x.shape.back() : x.shape[x.shape.size() - 2];
    const std::int64_t xn = tx ? x.shape[x.shape.size() - 2] : x.shape.back();
    const std::int64_t ym = ty ? y.shape.back() : y.shape[y.shape.size() - 2];
    const std::int64_t yn = ty ? y.shape[y.shape.size() - 2] : y.shape.back();
    if (xn != ym) throw std::runtime_error("matmul inner dimension mismatch");
    mlp::Shape out = broadcast_shape(mlp::Shape(x.shape.begin(), x.shape.end() - 2),
                                     mlp::Shape(y.shape.begin(), y.shape.end() - 2));
    out.push_back(xm);
    out.push_back(yn);
    return op("matmul", {{"x", {x}}, {"y", {y}}, {"transpose_x", {scalar_bool(tx)}}, {"transpose_y", {scalar_bool(ty)}}},
              mlp::kDataTypeFloat16, out);
  }
  mlp::Value softmax(mlp::Value x) {
    return op("softmax", {{"x", {x}}, {"axis", {scalar_i32(-1)}}}, mlp::kDataTypeFloat16, x.shape);
  }
  mlp::Value reduce_last(const std::string &type, mlp::Value x, bool keep_dims) {
    mlp::Shape out = x.shape;
    if (keep_dims) {
      out.back() = 1;
    } else {
      out.pop_back();
    }
    return op(type, {{"x", {x}}, {"axes", {vector_i32({-1})}}, {"keep_dims", {scalar_bool(keep_dims)}}},
              mlp::kDataTypeFloat16, out);
  }
  mlp::Value greater(mlp::Value x, mlp::Value y) {
    return op("greater", {{"x", {x}}, {"y", {y}}}, mlp::kDataTypeBool, broadcast_shape(x.shape, y.shape));
  }
  mlp::Value select(mlp::Value a, mlp::Value b, mlp::Value cond) {
    return op("select", {{"a", {a}}, {"b", {b}}, {"cond", {cond}}}, mlp::kDataTypeFloat16, a.shape);
  }

  // FP16-stable scaled RMSNorm matching the official PyTorch reference and the
  // verified community vision package pattern.
  mlp::Value rms(mlp::Value x, std::optional<mlp::Value> weight, float eps = static_cast<float>(kRmsEps)) {
    mlp::Value magnitude = reduce_last("reduce_max", abs(x), true);
    mlp::Value scale = maximum(magnitude, scalar_f16(1.0f));
    mlp::Value y = real_div(x, scale);
    mlp::Value mean = reduce_last("reduce_mean", mul(y, y), true);
    mlp::Value inv = inverse(scale);
    mlp::Value scaled_eps = mul(inv, scalar_f16(eps));
    mlp::Value added = add(mean, real_div(scaled_eps, scale));
    mlp::Value out = mul(y, rsqrt(added));
    if (weight.has_value()) out = mul(out, *weight);
    return out;
  }

  mlp::Value gelu_tanh(mlp::Value x) {
    constexpr double kSqrt2OverPi = 0.7978845608028654;
    mlp::Value t = mul(x, scalar_f16(static_cast<float>(0.044715 * kSqrt2OverPi)));
    t = mul(t, x);
    t = add(t, scalar_f16(static_cast<float>(kSqrt2OverPi)));
    t = mul(t, x);
    t = tanh(t);
    t = mul(t, scalar_f16(0.5f));
    t = add(t, scalar_f16(0.5f));
    return mul(x, t);
  }

  mlp::Value apply_rope(mlp::Value x, mlp::Value cos_value, mlp::Value sin_value, int patches) {
    const std::vector<std::int32_t> base = {0, 0, 0, 0};
    std::vector<std::int32_t> size = {1, kHeads, patches, kHeadDim / 4};
    mlp::Value x0 = slice_by_size(x, base, size);
    std::vector<std::int32_t> begin1 = {0, 0, 0, kHeadDim / 4};
    mlp::Value x1 = slice_by_size(x, begin1, size);
    std::vector<std::int32_t> begin2 = {0, 0, 0, kHeadDim / 2};
    mlp::Value x2 = slice_by_size(x, begin2, size);
    std::vector<std::int32_t> begin3 = {0, 0, 0, 3 * kHeadDim / 4};
    mlp::Value x3 = slice_by_size(x, begin3, size);
    mlp::Value neg = scalar_f16(-1.0f);
    mlp::Value rotated = concat({mul(x1, neg), x0, mul(x3, neg), x2}, -1);
    return add(mul(x, cos_value), mul(rotated, sin_value));
  }

 private:
  static std::vector<std::int32_t> i32(const mlp::Shape &shape) {
    std::vector<std::int32_t> out;
    out.reserve(shape.size());
    for (std::int64_t d : shape) out.push_back(static_cast<std::int32_t>(d));
    return out;
  }

  mlp::MilProgram &program;
};

mlp::ModelSpec make_vision_spec(int budget, int max_patches) {
  const std::string function_name = "vision_" + std::to_string(budget);
  mlp::ModelSpec spec;
  spec.function_name = function_name;
  spec.opset = "CoreML8";
  spec.inputs = {{"patches", 65552, {1, max_patches, kHidden}},
                 {"positions", 65552, {1, max_patches, 2}},
                 {"pool", 65552, {budget, max_patches}},
                 {"valid", 65552, {1, max_patches}},
                 {"position_embeddings", 65552, {1, max_patches, kHidden}}};
  spec.outputs = {{"image_tokens", 65552, {1, budget, kTextHidden}}};
  return spec;
}

// Emits one budget's function body. Shapes are static per budget (140 or 280
// soft tokens => 1260 or 2520 patches).
mlp::Value build_vision_function(VisionGraph &g, VisionWeightStore &weights, int budget) {
  const int max_patches = budget * kPooling * kPooling;
  const std::string prefix_root = "vision_tower.encoder.layers.";
  mlp::Value patches{"patches", mlp::kDataTypeFloat16, {1, max_patches, kHidden}};
  mlp::Value positions{"positions", mlp::kDataTypeFloat16, {1, max_patches, 2}};
  mlp::Value pool{"pool", mlp::kDataTypeFloat16, {budget, max_patches}};
  mlp::Value valid{"valid", mlp::kDataTypeFloat16, {1, max_patches}};
  mlp::Value position_embeddings{"position_embeddings", mlp::kDataTypeFloat16, {1, max_patches, kHidden}};

  // Patch embedder: 2*(p-0.5) -> input_proj -> + position embeddings.
  mlp::Value x = g.mul(patches, g.scalar_f16(2.0f));
  x = g.sub(x, g.scalar_f16(1.0f));
  x = g.linear(x, weights.weight(kPatchTensor, {kHidden, kHidden}, "Wpatch"), weights.zero_bias(kHidden));
  x = g.add(x, position_embeddings);

  // Padding key bias: (valid - 1) * 10000 added to every attention score row.
  mlp::Value valid_key = g.expand_dims(g.expand_dims(valid, 1), 2);  // [1,1,1,max_patches]
  mlp::Value key_bias = g.mul(g.sub(valid_key, g.scalar_f16(1.0f)), g.scalar_f16(10000.0f));

  // Axial 2-D RoPE (theta 100, 16 frequencies per axis, recomposed H-H-W-W).
  std::vector<float> inv_freq(16);
  for (int i = 0; i < 16; ++i) {
    inv_freq[static_cast<std::size_t>(i)] = static_cast<float>(std::pow(kRopeTheta, -2.0 * i / 32.0));
  }
  std::vector<std::uint16_t> inv_freq_bits;
  for (float v : inv_freq) inv_freq_bits.push_back(float32_to_float16_bits(v));
  mlp::Value inv_freq_value = g.const_f16_bits(inv_freq_bits, {16});
  mlp::Value freqs = g.mul(g.expand_dims(positions, 3), inv_freq_value);  // [1,P,2,16]
  mlp::Value cos_all = g.cos(freqs);
  mlp::Value sin_all = g.sin(freqs);
  auto axis_slice = [&](mlp::Value value, int which) {
    mlp::Value sliced = g.slice_by_size(value, {0, 0, which, 0}, {1, max_patches, 1, 16});
    return g.reshape(sliced, {1, max_patches, 16});
  };
  mlp::Value cos_h = axis_slice(cos_all, 0);
  mlp::Value cos_w = axis_slice(cos_all, 1);
  mlp::Value sin_h = axis_slice(sin_all, 0);
  mlp::Value sin_w = axis_slice(sin_all, 1);
  mlp::Value cos64 = g.concat({cos_h, cos_h, cos_w, cos_w}, -1);  // [1,P,64]
  mlp::Value sin64 = g.concat({sin_h, sin_h, sin_w, sin_w}, -1);
  mlp::Value cos_heads = g.expand_dims(cos64, 1);  // [1,1,P,64]
  mlp::Value sin_heads = g.expand_dims(sin64, 1);

  for (int li = 0; li < kLayers; ++li) {
    const std::string p = prefix_root + std::to_string(li) + ".";
    mlp::Value residual = x;
    mlp::Value h = g.rms(x, weights.weight(p + "input_layernorm.weight", {kHidden}, "Wln"));

    mlp::Value q = g.linear(h, weights.weight(p + "self_attn.q_proj.linear.weight", {kHidden, kHidden}, "Wq"),
                            weights.zero_bias(kHidden));
    q = g.reshape(q, {1, max_patches, kHeads, kHeadDim});
    q = g.transpose(q, {0, 2, 1, 3});
    q = g.rms(q, weights.weight(p + "self_attn.q_norm.weight", {kHeadDim}, "Wqnorm"));

    mlp::Value k = g.linear(h, weights.weight(p + "self_attn.k_proj.linear.weight", {kHidden, kHidden}, "Wk"),
                            weights.zero_bias(kHidden));
    k = g.reshape(k, {1, max_patches, kHeads, kHeadDim});
    k = g.transpose(k, {0, 2, 1, 3});
    k = g.rms(k, weights.weight(p + "self_attn.k_norm.weight", {kHeadDim}, "Wknorm"));

    mlp::Value v = g.linear(h, weights.weight(p + "self_attn.v_proj.linear.weight", {kHidden, kHidden}, "Wv"),
                            weights.zero_bias(kHidden));
    v = g.reshape(v, {1, max_patches, kHeads, kHeadDim});
    v = g.transpose(v, {0, 2, 1, 3});
    v = g.rms(v, std::nullopt);

    q = g.apply_rope(q, cos_heads, sin_heads, max_patches);
    k = g.apply_rope(k, cos_heads, sin_heads, max_patches);

    mlp::Value attention = g.matmul(q, k, false, true);  // [1,12,P,P]
    attention = g.add(attention, key_bias);
    attention = g.softmax(attention);
    attention = g.matmul(attention, v, false, false);  // [1,12,P,64]
    attention = g.transpose(attention, {0, 2, 1, 3});  // [1,P,12,64]
    attention = g.reshape(attention, {1, max_patches, kHidden});
    attention = g.linear(attention, weights.weight(p + "self_attn.o_proj.linear.weight", {kHidden, kHidden}, "Wo"),
                         weights.zero_bias(kHidden));
    attention = g.rms(attention, weights.weight(p + "post_attention_layernorm.weight", {kHidden}, "Wln"));
    x = g.add(residual, attention);

    residual = x;
    h = g.rms(x, weights.weight(p + "pre_feedforward_layernorm.weight", {kHidden}, "Wln"));
    mlp::Value gate = g.linear(h, weights.weight(p + "mlp.gate_proj.linear.weight", {kIntermediate, kHidden}, "Wgate"),
                               weights.zero_bias(kIntermediate));
    mlp::Value up = g.linear(h, weights.weight(p + "mlp.up_proj.linear.weight", {kIntermediate, kHidden}, "Wup"),
                             weights.zero_bias(kIntermediate));
    mlp::Value act = g.mul(g.gelu_tanh(gate), up);
    mlp::Value down = g.linear(act, weights.weight(p + "mlp.down_proj.linear.weight", {kHidden, kIntermediate}, "Wdown"),
                               weights.zero_bias(kHidden));
    down = g.rms(down, weights.weight(p + "post_feedforward_layernorm.weight", {kHidden}, "Wln"));
    x = g.add(residual, down);
  }

  // Pool patches to soft tokens, RMS-normalize the pooled features and project
  // to text hidden 512. Empty padding rows fall back to variance 1 so rsqrt is
  // always finite.
  mlp::Value pooled = g.matmul(pool, x, false, false);  // [1,budget,768]
  mlp::Value magnitude = g.reduce_last("reduce_max", g.abs(pooled), true);
  mlp::Value scale = g.maximum(magnitude, g.scalar_f16(1.0f));
  mlp::Value unit = g.real_div(pooled, scale);
  mlp::Value mean = g.reduce_last("reduce_mean", g.mul(unit, unit), true);
  mlp::Value inv = g.inverse(g.mul(scale, scale));
  mlp::Value eps = g.mul(inv, g.scalar_f16_bits(0x0001));  // 2^-24, matching the verified package
  mlp::Value variance = g.add(mean, eps);
  mlp::Value pool_max = g.reduce_last("reduce_max", pool, false);  // [budget]
  mlp::Value nonempty = g.greater(pool_max, g.scalar_f16(0.0f));
  nonempty = g.expand_dims(g.expand_dims(nonempty, 1), 0);  // [1,budget,1]
  mlp::Value fallback = g.const_f16_bits(std::vector<std::uint16_t>(static_cast<std::size_t>(budget), 0x3c00),
                                         {1, budget, 1});
  mlp::Value selected = g.select(variance, fallback, nonempty);
  mlp::Value normalized = g.mul(unit, g.rsqrt(selected));
  mlp::Value projection = weights.weight(kProjectionTensor, {kTextHidden, kHidden}, "Wembed");
  return g.linear(normalized, projection, weights.zero_bias(kTextHidden), "image_tokens");
}

void build_model_or_throw(const GemmaVisionTensorSource &source, std::string *model_bytes,
                          std::string *weight_bytes, std::vector<std::uint8_t> *position_table_bytes,
                          GemmaVisionConversionReport *report_out) {
  GemmaVisionConversionReport report;
  report.budgets = {kGemmaVisionConvBudgetVideo, kGemmaVisionConvBudgetImage};
  report.layers = kLayers;
  report.hidden_size = kHidden;
  report.heads = kHeads;
  report.head_dim = kHeadDim;
  report.intermediate_size = kIntermediate;
  report.text_hidden_size = kTextHidden;

  std::vector<std::uint16_t> position_bits;
  std::string position_error;
  if (!source.read_position_table_fp16({2, kPosRows, kHidden}, &position_bits, &position_error)) {
    throw std::runtime_error(position_error.empty() ? "cannot read vision position embedding table" : position_error);
  }
  if (position_bits.size() != static_cast<std::size_t>(2 * kTableRows * kHidden)) {
    throw std::runtime_error("vision position table produced an unexpected element count");
  }
  const std::vector<std::uint8_t> position_raw = f16_bytes(position_bits);
  report.position_table_bytes = position_raw.size();
  report.position_table_sha256 =
      sha256_bytes(std::string(reinterpret_cast<const char *>(position_raw.data()), position_raw.size()));

  mlp::MilProgram program;
  mlp::WeightBlobStore blobs;
  VisionWeightStore weights(source, program, blobs, &report.weights);
  VisionGraph graph(program);
  std::vector<mlp::ModelSpec> specs;
  for (std::size_t index = 0; index < report.budgets.size(); ++index) {
    const int budget = report.budgets[index];
    const int max_patches = budget * kPooling * kPooling;
    build_vision_function(graph, weights, budget);
    specs.push_back(make_vision_spec(budget, max_patches));
    report.function_names.push_back(specs.back().function_name);
    const std::size_t ops = program.operation_count();
    report.function_operations.push_back(ops);
    report.operation_count += ops;
    if (index + 1 < report.budgets.size()) program.begin_function();
  }
  std::string model = program.serialize_multi_function_model(specs, "vision_280");
  std::string weight_blob_bytes = blobs.serialize();
  report.weight_blob_count = blobs.count();
  report.model_bytes = model.size();
  report.weight_bytes = weight_blob_bytes.size();
  report.model_sha256 = sha256_bytes(model);
  report.weight_sha256 = sha256_bytes(weight_blob_bytes);
  if (model_bytes != nullptr) *model_bytes = std::move(model);
  if (weight_bytes != nullptr) *weight_bytes = std::move(weight_blob_bytes);
  if (position_table_bytes != nullptr) *position_table_bytes = position_raw;
  if (report_out != nullptr) *report_out = std::move(report);
}

}  // namespace

bool validate_gemma_vision_safetensors_source(const std::string &model_dir, std::string *error) {
  try {
    load_vision_architecture(model_dir);
    const SafetensorsFile file = SafetensorsFile::open_readonly(model_dir + "/model.safetensors");
    const std::vector<VisionTensorSpec> inventory = vision_tensor_inventory();
    for (const VisionTensorSpec &spec : inventory) {
      if (!file.contains(spec.name)) {
        throw std::runtime_error("model.safetensors is missing vision tensor '" + spec.name + "'");
      }
      const SafetensorInfo info = file.info(spec.name);
      if (info.dtype != "BF16" && info.dtype != "F32") {
        throw std::runtime_error("vision tensor '" + spec.name + "' has unsupported dtype '" + info.dtype +
                                 "' (expected BF16 or F32)");
      }
      if (info.shape != spec.shape) {
        throw std::runtime_error("vision tensor '" + spec.name + "' shape mismatch: found " +
                                 shape_string(info.shape) + ", expected " + shape_string(spec.shape));
      }
    }
    if (!file.contains(kPositionTensor)) {
      throw std::runtime_error("model.safetensors is missing vision tensor '" + std::string(kPositionTensor) + "'");
    }
    const SafetensorInfo position = file.info(kPositionTensor);
    if (position.dtype != "BF16" && position.dtype != "F32") {
      throw std::runtime_error("vision tensor '" + std::string(kPositionTensor) + "' has unsupported dtype '" +
                               position.dtype + "' (expected BF16 or F32)");
    }
    if (position.shape != std::vector<std::int64_t>({2, kPosRows, kHidden})) {
      throw std::runtime_error("vision tensor '" + std::string(kPositionTensor) + "' shape mismatch: found " +
                               shape_string(position.shape) + ", expected [2,10240,768]");
    }
    if (error != nullptr) error->clear();
    return true;
  } catch (const std::exception &e) {
    if (error != nullptr) *error = std::string("invalid EmbeddingGemma 2 vision safetensors source: ") + e.what();
    return false;
  }
}

bool looks_like_gemma_vision_safetensors_directory(const std::string &model_dir) {
  return validate_gemma_vision_safetensors_source(model_dir, nullptr);
}

bool validate_gemma_vision_mlx_source(const std::string &model_dir, const GemmaMlxQuantizationPlan &plan,
                                      std::string *error) {
  try {
    if (!plan.vision_tower.present) {
      throw std::runtime_error("model.safetensors contains no vision_tower/embed_vision tensors");
    }
    load_vision_architecture(model_dir);
    const SafetensorsFile file = SafetensorsFile::open_readonly(model_dir + "/model.safetensors");
    for (const VisionTensorSpec &spec : vision_tensor_inventory()) {
      std::string effective_dtype;
      std::string describe_error;
      if (!gemma_mlx_describe_tensor(file, plan, spec.name, spec.shape, &effective_dtype, &describe_error)) {
        throw std::runtime_error(describe_error);
      }
    }
    std::string value_error;
    if (!gemma_mlx_validate_media_quantization_values(file, plan, true, &value_error)) {
      throw std::runtime_error(value_error);
    }
    if (!file.contains(kPositionTensor)) {
      throw std::runtime_error("model.safetensors is missing vision tensor '" + std::string(kPositionTensor) + "'");
    }
    const SafetensorInfo &position = file.info(kPositionTensor);
    if (position.dtype != "BF16" && position.dtype != "F32" && position.dtype != "F16") {
      throw std::runtime_error("vision tensor '" + std::string(kPositionTensor) + "' has unsupported dtype '" +
                               position.dtype + "' (expected BF16, F32 or F16)");
    }
    if (position.shape != std::vector<std::int64_t>({2, kPosRows, kHidden})) {
      throw std::runtime_error("vision tensor '" + std::string(kPositionTensor) + "' shape mismatch: found " +
                               shape_string(position.shape) + ", expected [2,10240,768]");
    }
    if (error != nullptr) error->clear();
    return true;
  } catch (const std::exception &e) {
    if (error != nullptr) {
      *error = "invalid EmbeddingGemma 2 MLX vision source: " + std::string(e.what());
    }
    return false;
  }
}

std::vector<GemmaVisionTensorSpec> gemma_vision_required_tensor_specs() {
  std::vector<GemmaVisionTensorSpec> out;
  for (const VisionTensorSpec &spec : vision_tensor_inventory()) {
    out.push_back(GemmaVisionTensorSpec{spec.name, spec.shape});
  }
  return out;
}

bool build_gemma_vision_model_from_source(const GemmaVisionTensorSource &source, std::string *model_bytes,
                                          std::string *weight_bytes,
                                          std::vector<std::uint8_t> *position_table_bytes,
                                          GemmaVisionConversionReport *report_out, std::string *error) {
  try {
    build_model_or_throw(source, model_bytes, weight_bytes, position_table_bytes, report_out);
    if (error != nullptr) error->clear();
    return true;
  } catch (const std::exception &e) {
    if (error != nullptr) *error = std::string("Gemma vision conversion failed: ") + e.what();
    return false;
  }
}

namespace {

bool generate_gemma_vision_package_from_source(const std::string &model_dir, const GemmaVisionTensorSource &source,
                                               const std::string &output_dir,
                                               const std::string &raw_source_fingerprint,
                                               const std::string &source_mode,
                                               const std::string &source_dtype_override,
                                               const std::string &tower_source_dtype,
                                               std::size_t quantized_modules,
                                               std::size_t high_precision_modules,
                                               GemmaVisionConversionReport *report_out, std::string *error) {
  try {
    std::string model_bytes;
    std::string weight_bytes;
    std::vector<std::uint8_t> position_bytes;
    GemmaVisionConversionReport report;
    build_model_or_throw(source, &model_bytes, &weight_bytes, &position_bytes, &report);

    report.source_safetensors_sha256 = sha256_file(model_dir + "/model.safetensors");
    report.source_config_sha256 = sha256_file(model_dir + "/config.json");
    if (!raw_source_fingerprint.empty()) {
      report.raw_source_fingerprint = raw_source_fingerprint;
    } else {
      CoreMlSourceFingerprint fingerprint;
      std::string fingerprint_error;
      if (!compute_gemma_raw_source_fingerprint(model_dir, &fingerprint, &fingerprint_error)) {
        throw std::runtime_error("cannot fingerprint read-only vision safetensors source: " + fingerprint_error);
      }
      report.raw_source_fingerprint = fingerprint.sha256;
    }

    const fs::path output(output_dir);
    const fs::path package = output / kGemmaVisionConvPackageName;
    const fs::path coreml = package / "Data/com.apple.CoreML";
    std::error_code ec;
    fs::create_directories(output, ec);
    if (ec) throw std::runtime_error("cannot create output directory '" + output_dir + "': " + ec.message());
    fs::remove_all(package, ec);
    fs::create_directories(coreml / "weights", ec);
    if (ec) throw std::runtime_error("cannot create package directory '" + package.string() + "': " + ec.message());
    write_bytes_file((coreml / "model.mlmodel").string(), model_bytes);
    write_bytes_file((coreml / "weights/weight.bin").string(), weight_bytes);
    static const char *kManifest =
        "{\n"
        "    \"fileFormatVersion\": \"1.0.0\",\n"
        "    \"itemInfoEntries\": {\n"
        "        \"22C12B36-3B73-4306-AB4B-92147B640919\": {\n"
        "            \"author\": \"com.apple.CoreML\",\n"
        "            \"description\": \"CoreML Model Weights\",\n"
        "            \"name\": \"weights\",\n"
        "            \"path\": \"com.apple.CoreML/weights\"\n"
        "        },\n"
        "        \"DE532AB6-1D84-4DCA-AE15-36229747E3A4\": {\n"
        "            \"author\": \"com.apple.CoreML\",\n"
        "            \"description\": \"CoreML Model Specification\",\n"
        "            \"name\": \"model.mlmodel\",\n"
        "            \"path\": \"com.apple.CoreML/model.mlmodel\"\n"
        "        }\n"
        "    },\n"
        "    \"rootModelIdentifier\": \"DE532AB6-1D84-4DCA-AE15-36229747E3A4\"\n"
        "}\n";
    write_bytes_file((package / "Manifest.json").string(), kManifest);
    write_bytes_file((output / kGemmaVisionConvPositionName).string(),
                     std::string(reinterpret_cast<const char *>(position_bytes.data()), position_bytes.size()));

    const std::string effective_source_dtype =
        source_dtype_override.empty()
            ? (report.weights.f32_tensors == 0 ? "bf16-safetensors" : "bf16-f32-safetensors")
            : source_dtype_override;
    report.source_mode = source_mode;
    report.source_dtype = effective_source_dtype;
    report.quantized_modules = quantized_modules;
    report.high_precision_modules = high_precision_modules;

    Json doc = Json::object();
    doc.set("format", Json(kGemmaVisionConvReportFormat));
    doc.set("model_name", Json("embeddinggemma-2"));
    doc.set("source_directory_is_read_only", Json(true));
    doc.set("source_mode", Json(source_mode));
    doc.set("source_dtype", Json(effective_source_dtype));
    if (!tower_source_dtype.empty()) {
      Json multitower = Json::object();
      multitower.set("tower", Json("vision"));
      multitower.set("source", Json("same_mlx_model_safetensors"));
      multitower.set("tower_source_dtype", Json(tower_source_dtype));
      multitower.set("quantized_modules", Json(static_cast<long long>(quantized_modules)));
      multitower.set("high_precision_modules", Json(static_cast<long long>(high_precision_modules)));
      doc.set("multitower", std::move(multitower));
    }
    doc.set("raw_source_fingerprint", Json(report.raw_source_fingerprint));
    doc.set("source_safetensors_sha256", Json(report.source_safetensors_sha256));
    doc.set("source_config_sha256", Json(report.source_config_sha256));
    doc.set("profile", Json("fp16"));
    doc.set("target_compute_units", Json("cpuAndNeuralEngine"));
    doc.set("default_function", Json("vision_280"));

    Json arch = Json::object();
    arch.set("layers", Json(static_cast<long long>(report.layers)));
    arch.set("hidden_size", Json(static_cast<long long>(report.hidden_size)));
    arch.set("num_attention_heads", Json(static_cast<long long>(report.heads)));
    arch.set("head_dim", Json(static_cast<long long>(report.head_dim)));
    arch.set("intermediate_size", Json(static_cast<long long>(report.intermediate_size)));
    arch.set("text_hidden_size", Json(static_cast<long long>(report.text_hidden_size)));
    arch.set("patch_size", Json(static_cast<long long>(kPatchSize)));
    arch.set("pooling_kernel_size", Json(static_cast<long long>(kPooling)));
    arch.set("rope_theta", Json(kRopeTheta));
    arch.set("rms_norm_eps", Json(kRmsEps));
    arch.set("standardize", Json(false));
    Json budgets = Json::array();
    for (int b : report.budgets) budgets.push(Json(b));
    arch.set("budgets", std::move(budgets));
    doc.set("architecture", std::move(arch));

    Json functions = Json::array();
    Json ops_by_function = Json::object();
    for (std::size_t i = 0; i < report.function_names.size(); ++i) {
      Json item = Json::object();
      item.set("name", Json(report.function_names[i]));
      item.set("budget_soft_tokens", Json(report.budgets[i]));
      item.set("max_patches", Json(report.budgets[i] * kPooling * kPooling));
      item.set("operations", Json(static_cast<long long>(report.function_operations[i])));
      functions.push(std::move(item));
      ops_by_function.set(report.function_names[i], Json(static_cast<long long>(report.function_operations[i])));
    }
    doc.set("functions", std::move(functions));

    Json weights = Json::object();
    weights.set("tensors", Json(static_cast<long long>(report.weights.weight_tensors)));
    weights.set("elements", Json(static_cast<long long>(report.weights.weight_elements)));
    weights.set("bf16_tensors", Json(static_cast<long long>(report.weights.bf16_tensors)));
    weights.set("f32_tensors", Json(static_cast<long long>(report.weights.f32_tensors)));
    weights.set("overflow_count", Json(static_cast<long long>(report.weights.overflow_count)));
    weights.set("nonfinite_count", Json(static_cast<long long>(report.weights.nonfinite_count)));
    weights.set("max_abs", Json(report.weights.max_abs));
    doc.set("weights", std::move(weights));

    Json position = Json::object();
    position.set("rows_per_axis", Json(static_cast<long long>(kTableRows)));
    position.set("bytes", Json(static_cast<long long>(report.position_table_bytes)));
    position.set("sha256", Json(report.position_table_sha256));
    position.set("source_tensor", Json(kPositionTensor));
    position.set("extraction", Json("first 1024 rows of each axis, BF16/F32 -> FP16 IEEE RNE"));
    doc.set("position_table", std::move(position));

    Json pkg = Json::object();
    pkg.set("name", Json(kGemmaVisionConvPackageName));
    pkg.set("operations", Json(static_cast<long long>(report.operation_count)));
    pkg.set("operations_by_function", std::move(ops_by_function));
    pkg.set("weight_blobs", Json(static_cast<long long>(report.weight_blob_count)));
    pkg.set("model_mlmodel_bytes", Json(static_cast<long long>(report.model_bytes)));
    pkg.set("model_mlmodel_sha256", Json(report.model_sha256));
    pkg.set("weight_bin_bytes", Json(static_cast<long long>(report.weight_bytes)));
    pkg.set("weight_bin_sha256", Json(report.weight_sha256));
    doc.set("package", std::move(pkg));

    Json outputs = Json::array();
    for (const char *relative : {"EmbeddingGemma2Vision.mlpackage/Manifest.json",
                                 "EmbeddingGemma2Vision.mlpackage/Data/com.apple.CoreML/model.mlmodel",
                                 "EmbeddingGemma2Vision.mlpackage/Data/com.apple.CoreML/weights/weight.bin",
                                 "position_embeddings.f16"}) {
      const std::string path = (output / relative).string();
      Json item = Json::object();
      item.set("path", Json(relative));
      item.set("bytes", Json(static_cast<long long>(fs::file_size(path))));
      item.set("sha256", Json(sha256_file(path)));
      outputs.push(std::move(item));
    }
    doc.set("outputs", std::move(outputs));

    report.report_path = (output / "conversion_report.json").string();
    write_bytes_file(report.report_path, doc.dump(2) + "\n");
    if (report_out != nullptr) *report_out = std::move(report);
    if (error != nullptr) error->clear();
    return true;
  } catch (const std::exception &e) {
    if (error != nullptr) *error = std::string("Gemma vision conversion failed: ") + e.what();
    return false;
  }
}

}  // namespace

bool generate_gemma_vision_coreml_package(const std::string &model_dir, const std::string &output_dir,
                                          const std::string &raw_source_fingerprint,
                                          GemmaVisionConversionReport *report_out, std::string *error) {
  try {
    std::string validation_error;
    if (!validate_gemma_vision_safetensors_source(model_dir, &validation_error)) {
      throw std::runtime_error(validation_error);
    }
    const SafetensorsFile file = SafetensorsFile::open_readonly(model_dir + "/model.safetensors");
    const SafetensorsVisionSource source(file);
    return generate_gemma_vision_package_from_source(model_dir, source, output_dir, raw_source_fingerprint,
                                                     "safetensors-directory", "", "", 0, 0, report_out, error);
  } catch (const std::exception &e) {
    if (error != nullptr) *error = std::string("Gemma vision conversion failed: ") + e.what();
    return false;
  }
}

bool generate_gemma_vision_mlx_coreml_package(const std::string &model_dir, const GemmaMlxQuantizationPlan &plan,
                                              const std::string &output_dir,
                                              const std::string &raw_source_fingerprint,
                                              GemmaVisionConversionReport *report_out, std::string *error) {
  try {
    std::string validation_error;
    if (!validate_gemma_vision_mlx_source(model_dir, plan, &validation_error)) {
      throw std::runtime_error(validation_error);
    }
    const SafetensorsFile file = SafetensorsFile::open_readonly(model_dir + "/model.safetensors");
    const MlxVisionTensorSource source(file, plan);
    return generate_gemma_vision_package_from_source(
        model_dir, source, output_dir, raw_source_fingerprint, "mlx-multitower-directory",
        plan.vision_tower.source_dtype, plan.vision_tower.source_dtype, plan.vision_tower.quantized_modules(),
        plan.vision_tower.high_precision_modules(), report_out, error);
  } catch (const std::exception &e) {
    if (error != nullptr) *error = std::string("Gemma vision conversion failed: ") + e.what();
    return false;
  }
}

}  // namespace ghostane
