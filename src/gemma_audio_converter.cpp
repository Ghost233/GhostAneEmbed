#include "gemma_audio_converter.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "json_dom.h"
#include "gemma_mlx_converter.h"
#include "mlprogram_writer.h"
#include "wemm_weights.h"

namespace ghostane {
namespace {

namespace fs = std::filesystem;
namespace mlp = mlprogram;

constexpr int kHidden = 1024;
constexpr int kHeads = 8;
constexpr int kHeadDim = 128;
constexpr int kLayers = 12;
constexpr int kChunk = 12;
constexpr int kContext = 24;
constexpr int kFfn = 4096;
constexpr int kMidi = 1536;
constexpr int kTextHidden = 512;
constexpr int kMelBins = 128;
constexpr double kRmsEps = 1e-6;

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

std::vector<std::uint16_t> floats_to_f16(const std::vector<float> &values, const std::string &name) {
  std::vector<std::uint16_t> bits;
  bits.reserve(values.size());
  for (float v : values) {
    if (!std::isfinite(v)) throw std::runtime_error("non-finite derived tensor '" + name + "'");
    const std::uint16_t b = float32_to_float16_bits(v);
    if ((b & 0x7c00u) == 0x7c00u) throw std::runtime_error("FP16 overflow in derived tensor '" + name + "'");
    bits.push_back(b);
  }
  return bits;
}

class AudioGraph {
 public:
  explicit AudioGraph(const GemmaAudioWeightProvider &weights) : weights_(weights) {}

  mlp::MilProgram program;
  mlp::WeightBlobStore blobs;

  mlp::Value scalar_f16(float value) { return program.const_f16_bits({float32_to_float16_bits(value)}, {}); }
  mlp::Value scalar_i32(std::int32_t value) { return program.const_i32({value}, {}); }
  mlp::Value scalar_bool(bool value) { return program.const_bool(value); }
  mlp::Value string(const std::string &value) { return program.const_string(value); }
  mlp::Value vector_i32(const std::vector<std::int32_t> &values) {
    return program.const_i32(values, {static_cast<std::int64_t>(values.size())});
  }
  mlp::Value vector_bool(const std::vector<bool> &values) {
    return program.const_bools(values);
  }

  mlp::Value blob_f16(const std::vector<std::uint16_t> &bits, const mlp::Shape &shape, const std::string &hint) {
    if (product(shape) != static_cast<std::int64_t>(bits.size())) {
      throw std::runtime_error("FP16 blob shape mismatch for " + hint);
    }
    return program.const_blob(blobs, f16_bytes(bits), shape, hint);
  }

  mlp::Value tensor(const std::string &name, const mlp::Shape &shape, GemmaWeightStats *stats,
                    const std::string &hint) {
    GemmaAudioWeightTensor data;
    std::string error;
    if (!weights_.tensor(name, shape, &data, stats, &error)) throw std::runtime_error(error);
    if (data.placeholder) {
      // Synthetic graph-construction provider: one shape-only op per weight
      // keeps operation_count identical to the real const_blob path without
      // allocating the 293M-element FP16 payload.
      return op("placeholder_weight", {}, mlp::kDataTypeFloat16, shape);
    }
    return blob_f16(data.bits, shape, hint);
  }

  mlp::Value zero_bias(std::int64_t width) {
    std::vector<std::uint8_t> raw(static_cast<std::size_t>(width) * 2, 0);
    return program.const_blob(blobs, raw, {width}, "zero_bias");
  }

  mlp::Value op(const std::string &type, const mlp::MilProgram::Inputs &inputs, int dtype, const mlp::Shape &shape) {
    return program.op(type, inputs, dtype, shape);
  }

  mlp::Value add(mlp::Value x, mlp::Value y) {
    return op("add", {{"x", {x}}, {"y", {y}}}, mlp::kDataTypeFloat16, broadcast_shape(x.shape, y.shape));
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
  mlp::Value unary(const std::string &type, mlp::Value x) { return op(type, {{"x", {x}}}, mlp::kDataTypeFloat16, x.shape); }
  mlp::Value abs(mlp::Value x) { return unary("abs", x); }
  mlp::Value tanh(mlp::Value x) { return unary("tanh", x); }
  mlp::Value silu(mlp::Value x) { return unary("silu", x); }
  mlp::Value sigmoid(mlp::Value x) { return unary("sigmoid", x); }
  mlp::Value relu(mlp::Value x) { return unary("relu", x); }

  mlp::Value clip(mlp::Value x, float lo, float hi) {
    return op("clip", {{"x", {x}}, {"alpha", {scalar_f16(lo)}}, {"beta", {scalar_f16(hi)}}}, mlp::kDataTypeFloat16, x.shape);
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
    mlp::Shape out = values.front().shape;
    const std::int32_t pos = axis < 0 ? static_cast<std::int32_t>(out.size()) + axis : axis;
    if (pos < 0 || pos >= static_cast<std::int32_t>(out.size())) throw std::runtime_error("concat axis out of range");
    out[static_cast<std::size_t>(pos)] = 0;
    for (const auto &v : values) {
      if (v.shape.size() != out.size()) throw std::runtime_error("concat rank mismatch");
      for (std::size_t d = 0; d < out.size(); ++d) {
        if (d != static_cast<std::size_t>(pos) && v.shape[d] != out[d]) throw std::runtime_error("concat shape mismatch");
      }
      out[static_cast<std::size_t>(pos)] += v.shape[static_cast<std::size_t>(pos)];
    }
    return op("concat", {{"values", values}, {"axis", {scalar_i32(axis)}}, {"interleave", {scalar_bool(false)}}},
              mlp::kDataTypeFloat16, out);
  }
  mlp::Value slice_by_size(mlp::Value x, const std::vector<std::int32_t> &begin,
                           const std::vector<std::int32_t> &size) {
    if (begin.size() != x.shape.size() || size.size() != x.shape.size()) throw std::runtime_error("slice rank mismatch");
    mlp::Shape out;
    for (std::size_t d = 0; d < x.shape.size(); ++d) {
      const std::int64_t n = size[d] < 0 ? x.shape[d] - begin[d] : size[d];
      if (begin[d] < 0 || n < 0 || begin[d] + n > x.shape[d]) throw std::runtime_error("slice out of range");
      out.push_back(n);
    }
    return op("slice_by_size", {{"x", {x}}, {"begin", {vector_i32(begin)}}, {"size", {vector_i32(size)}}},
              mlp::kDataTypeFloat16, out);
  }
  mlp::Value pad(mlp::Value x, const std::vector<std::int32_t> &pad) {
    if (pad.size() % 2 != 0 || pad.size() / 2 > x.shape.size()) throw std::runtime_error("invalid pad vector");
    mlp::Shape out = x.shape;
    const std::size_t n = pad.size() / 2;
    for (std::size_t i = 0; i < n; ++i) {
      const std::size_t d = x.shape.size() - n + i;
      out[d] += pad[2 * i] + pad[2 * i + 1];
    }
    return op("pad", {{"x", {x}}, {"pad", {vector_i32(pad)}}, {"mode", {string("constant")}}, {"constant_val", {scalar_f16(0.0f)}}}, mlp::kDataTypeFloat16, out);
  }
  mlp::Value linear(mlp::Value x, mlp::Value weight, mlp::Value bias) {
    if (weight.shape.size() != 2 || x.shape.empty() || x.shape.back() != weight.shape[1]) {
      throw std::runtime_error("linear shape mismatch");
    }
    mlp::Shape out = x.shape;
    out.back() = weight.shape[0];
    return op("linear", {{"x", {x}}, {"weight", {weight}}, {"bias", {bias}}}, mlp::kDataTypeFloat16, out);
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
    if (keep_dims) out.back() = 1; else out.pop_back();
    return op(type, {{"x", {x}}, {"axes", {vector_i32({-1})}}, {"keep_dims", {scalar_bool(keep_dims)}}},
              mlp::kDataTypeFloat16, out);
  }
  mlp::Value conv(mlp::Value x, mlp::Value weight, const std::vector<std::int32_t> &strides,
                  const std::vector<std::int32_t> &pads, std::int32_t groups) {
    if (x.shape.size() != 4 || weight.shape.size() != 4) throw std::runtime_error("conv2d expects rank-4 tensors");
    const std::int64_t kh = weight.shape[2], kw = weight.shape[3];
    mlp::Shape out = {x.shape[0], weight.shape[0],
                      (x.shape[2] + pads[0] + pads[1] - kh) / strides[0] + 1,
                      (x.shape[3] + pads[2] + pads[3] - kw) / strides[1] + 1};
    return op("conv", {{"x", {x}}, {"weight", {weight}}, {"strides", {vector_i32(strides)}},
                       {"pad_type", {string("custom")}}, {"pad", {vector_i32(pads)}},
                       {"dilations", {vector_i32({1, 1})}}, {"groups", {scalar_i32(groups)}}},
              mlp::kDataTypeFloat16, out);
  }
  mlp::Value conv1d_depthwise(mlp::Value x, mlp::Value weight, std::int32_t groups, const std::vector<std::int32_t> &pads) {
    if (x.shape.size() != 3 || weight.shape.size() != 3) throw std::runtime_error("conv1d expects rank-3 tensors");
    const std::int64_t k = weight.shape[2];
    mlp::Shape out = {x.shape[0], weight.shape[0], (x.shape[2] + pads[0] + pads[1] - k) + 1};
    return op("conv", {{"x", {x}}, {"weight", {weight}}, {"strides", {vector_i32({1})}},
                       {"pad_type", {string("custom")}}, {"pad", {vector_i32(pads)}},
                       {"dilations", {vector_i32({1})}}, {"groups", {scalar_i32(groups)}}},
              mlp::kDataTypeFloat16, out);
  }
  mlp::Value layer_norm(mlp::Value x, mlp::Value gamma, float eps) {
    return op("layer_norm", {{"x", {x}}, {"axes", {vector_i32({3})}}, {"gamma", {gamma}},
                             {"epsilon", {scalar_f16(eps)}}}, mlp::kDataTypeFloat16, x.shape);
  }
  mlp::Value inverse(mlp::Value x) {
    return op("inverse", {{"x", {x}}, {"epsilon", {scalar_f16(0.0f)}}}, mlp::kDataTypeFloat16, x.shape);
  }
  mlp::Value rsqrt(mlp::Value x) {
    return op("rsqrt", {{"x", {x}}, {"epsilon", {scalar_f16(0.0f)}}}, mlp::kDataTypeFloat16, x.shape);
  }

  // Scaled RMSNorm matching the FP16-stable pattern used by the text tower.
  mlp::Value rms(mlp::Value x, std::optional<mlp::Value> weight, float eps = static_cast<float>(kRmsEps)) {
    mlp::Value magnitude = reduce_last("reduce_max", abs(x), true);
    mlp::Value scale = maximum(magnitude, scalar_f16(6.1e-5f));
    mlp::Value normalized = real_div(x, scale);
    mlp::Value mean = reduce_last("reduce_mean", mul(normalized, normalized), true);
    mlp::Value inv = inverse(mul(scale, scale));
    mlp::Value added = add(mean, mul(inv, scalar_f16(eps)));
    mlp::Value out = mul(normalized, rsqrt(added));
    if (weight.has_value()) out = mul(out, *weight);
    return out;
  }

  mlp::Value clipped_linear(mlp::Value x, const std::string &prefix, GemmaWeightStats *stats,
                            const std::string &hint, int out_features) {
    const float in_min = scalar_tensor(prefix + ".input_min");
    const float in_max = scalar_tensor(prefix + ".input_max");
    const float out_min = scalar_tensor(prefix + ".output_min");
    const float out_max = scalar_tensor(prefix + ".output_max");
    x = clip(x, in_min, in_max);
    mlp::Value w = tensor(prefix + ".linear.weight", {out_features, x.shape.back()}, stats, hint);
    x = linear(x, w, zero_bias(out_features));
    return clip(x, out_min, out_max);
  }

  float scalar_tensor(const std::string &name) {
    float value = 0.0f;
    std::string error;
    if (!weights_.scalar(name, &value, &error) || !std::isfinite(value)) {
      throw std::runtime_error(error.empty() ? "audio scalar '" + name + "' is missing, non-scalar or non-finite" : error);
    }
    return value;
  }

 private:
  static std::vector<std::int32_t> i32(const mlp::Shape &shape) {
    std::vector<std::int32_t> out;
    out.reserve(shape.size());
    for (std::int64_t d : shape) out.push_back(static_cast<std::int32_t>(d));
    return out;
  }
  const GemmaAudioWeightProvider &weights_;
};

class SafetensorsAudioWeightProvider final : public GemmaAudioWeightProvider {
 public:
  explicit SafetensorsAudioWeightProvider(const SafetensorsFile &file) : file_(file) {}

  bool tensor(const std::string &name, const std::vector<std::int64_t> &shape, GemmaAudioWeightTensor *out,
              GemmaWeightStats *stats, std::string *error) const override {
    if (out == nullptr) return false;
    out->bits.clear();
    out->placeholder = false;
    return convert_safetensors_tensor_to_fp16(file_, name, shape, &out->bits, stats, error);
  }

  bool scalar(const std::string &name, float *out, std::string *error) const override {
    try {
      const std::vector<float> values = file_.to_float32(name);
      if (values.size() != 1) {
        if (error != nullptr) *error = "audio scalar '" + name + "' is not a scalar tensor";
        return false;
      }
      *out = values[0];
      return true;
    } catch (const std::exception &e) {
      if (error != nullptr) *error = "audio scalar '" + name + "': " + e.what();
      return false;
    }
  }

  bool floats(const std::string &name, std::vector<float> *out, std::string *error) const override {
    try {
      *out = file_.to_float32(name);
      return true;
    } catch (const std::exception &e) {
      if (error != nullptr) *error = "audio tensor '" + name + "': " + e.what();
      return false;
    }
  }

 private:
  const SafetensorsFile &file_;
};

// T54c2: MLX multi-tower audio weight provider. Planned quantized linear
// weights are dequantized by the shared MLX decoders; remaining high-precision
// tensors are decoded directly. Relative-key and per-dimension tensors that
// the graph requests as float arrays use the same reader.
class MlxAudioWeightProvider final : public GemmaAudioWeightProvider {
 public:
  MlxAudioWeightProvider(const SafetensorsFile &file, const GemmaMlxQuantizationPlan &plan)
      : file_(file), plan_(plan) {}

  bool tensor(const std::string &name, const std::vector<std::int64_t> &shape, GemmaAudioWeightTensor *out,
              GemmaWeightStats *stats, std::string *error) const override {
    if (out == nullptr) return false;
    out->bits.clear();
    out->placeholder = false;
    return gemma_mlx_read_tensor_fp16(file_, plan_, name, shape, &out->bits, stats, error);
  }

  bool scalar(const std::string &name, float *out, std::string *error) const override {
    try {
      if (!file_.contains(name)) {
        if (error != nullptr) *error = "missing audio scalar tensor '" + name + "'";
        return false;
      }
      const std::vector<std::int64_t> shape = file_.info(name).shape;
      std::vector<float> values;
      if (!gemma_mlx_read_tensor_fp32(file_, plan_, name, shape, &values, error)) return false;
      if (values.size() != 1) {
        if (error != nullptr) *error = "audio scalar '" + name + "' is not a scalar tensor";
        return false;
      }
      *out = values[0];
      return true;
    } catch (const std::exception &e) {
      if (error != nullptr) *error = "audio scalar '" + name + "': " + e.what();
      return false;
    }
  }

  bool floats(const std::string &name, std::vector<float> *out, std::string *error) const override {
    static const std::string kRelativeSuffix = ".self_attn.relative_k_proj.weight";
    static const std::string kPerDimSuffix = ".per_dim_scale";
    static const std::string kWeightSuffix = ".weight";
    try {
      std::vector<std::int64_t> shape;
      if (name.size() > kRelativeSuffix.size() &&
          name.compare(name.size() - kRelativeSuffix.size(), kRelativeSuffix.size(), kRelativeSuffix) == 0) {
        shape = {kHidden, kHidden};
      } else if (name.size() > kPerDimSuffix.size() &&
                 name.compare(name.size() - kPerDimSuffix.size(), kPerDimSuffix.size(), kPerDimSuffix) == 0) {
        shape = {kHeadDim};
      } else if (file_.contains(name) &&
                 (name.size() < kWeightSuffix.size() ||
                  name.compare(name.size() - kWeightSuffix.size(), kWeightSuffix.size(), kWeightSuffix) != 0)) {
        shape = file_.info(name).shape;
      } else {
        if (error != nullptr) *error = "audio float tensor '" + name + "' has an unsupported name or shape";
        return false;
      }
      if (!gemma_mlx_read_tensor_fp32(file_, plan_, name, shape, out, error)) return false;
      return true;
    } catch (const std::exception &e) {
      if (error != nullptr) *error = "audio tensor '" + name + "': " + e.what();
      return false;
    }
  }

 private:
  const SafetensorsFile &file_;
  const GemmaMlxQuantizationPlan &plan_;
};

}  // namespace

std::vector<GemmaAudioTensorSpec> gemma_audio_required_tensor_specs() {
  std::vector<GemmaAudioTensorSpec> specs;
  auto add = [&](std::string name, std::vector<std::int64_t> shape) {
    specs.push_back(GemmaAudioTensorSpec{std::move(name), std::move(shape)});
  };
  const std::vector<std::string> singleton = {"input_max", "input_min", "output_max", "output_min"};
  auto add_clipped = [&](const std::string &prefix, int out_features, int in_features) {
    for (const std::string &scalar : singleton) add(prefix + "." + scalar, {});
    add(prefix + ".linear.weight", {out_features, in_features});
  };
  add("audio_tower.subsample_conv_projection.layer0.conv.weight", {128, 1, 3, 3});
  add("audio_tower.subsample_conv_projection.layer0.norm.weight", {128});
  add("audio_tower.subsample_conv_projection.layer1.conv.weight", {32, 128, 3, 3});
  add("audio_tower.subsample_conv_projection.layer1.norm.weight", {32});
  add("audio_tower.subsample_conv_projection.input_proj_linear.weight", {kHidden, kHidden});
  add("audio_tower.output_proj.weight", {kMidi, kHidden});
  add("audio_tower.output_proj.bias", {kMidi});
  add("embed_audio.embedding_projection.weight", {kTextHidden, kMidi});
  for (int li = 0; li < kLayers; ++li) {
    const std::string p = "audio_tower.layers." + std::to_string(li) + ".";
    for (const char *ff : {"feed_forward1", "feed_forward2"}) {
      const std::string base = p + ff;
      add(base + ".pre_layer_norm.weight", {kHidden});
      add_clipped(base + ".ffw_layer_1", kFfn, kHidden);
      add_clipped(base + ".ffw_layer_2", kHidden, kFfn);
      add(base + ".post_layer_norm.weight", {kHidden});
    }
    add(p + "norm_pre_attn.weight", {kHidden});
    for (const char *proj : {"q_proj", "k_proj", "v_proj", "post"}) {
      add_clipped(p + "self_attn." + proj, kHidden, kHidden);
    }
    add(p + "self_attn.relative_k_proj.weight", {kHidden, kHidden});
    add(p + "self_attn.per_dim_scale", {kHeadDim});
    add(p + "norm_post_attn.weight", {kHidden});
    add(p + "lconv1d.pre_layer_norm.weight", {kHidden});
    add_clipped(p + "lconv1d.linear_start", 2 * kHidden, kHidden);
    add(p + "lconv1d.depthwise_conv1d.weight", {kHidden, 1, 5});
    add(p + "lconv1d.conv_norm.weight", {kHidden});
    add_clipped(p + "lconv1d.linear_end", kHidden, kHidden);
    add(p + "norm_out.weight", {kHidden});
  }
  std::sort(specs.begin(), specs.end(), [](const GemmaAudioTensorSpec &a, const GemmaAudioTensorSpec &b) {
    return a.name < b.name;
  });
  return specs;
}

GemmaAudioWeightInspection inspect_gemma_audio_safetensors_weights(const std::string &model_dir,
                                                                   GemmaAudioWeightReport *report,
                                                                   std::string *error) {
  GemmaAudioWeightReport local;
  GemmaAudioWeightReport &out = report != nullptr ? *report : local;
  out = GemmaAudioWeightReport{};
  const std::vector<GemmaAudioTensorSpec> specs = gemma_audio_required_tensor_specs();
  out.required_tensors = specs.size();
  if (error != nullptr) error->clear();
  try {
    const std::string config_path = model_dir + "/config.json";
    const std::string weights_path = model_dir + "/model.safetensors";
    if (!regular_file(config_path)) {
      if (error != nullptr) *error = "missing '" + config_path + "'";
      return GemmaAudioWeightInspection::kIncomplete;
    }
    const Json config = Json::parse(read_text_file(config_path));
    const std::string &model_type = member_string(config, "model_type", "config");
    if (model_type != "embedding_gemma2") {
      throw std::runtime_error("config.json model_type '" + model_type + "' is not embedding_gemma2");
    }
    const Json *audio = config.find("audio_config");
    if (audio == nullptr || !audio->is_object()) {
      out.first_problem = "config.json declares no audio_config (text-only source)";
      return GemmaAudioWeightInspection::kAbsent;
    }
    const int hidden = member_int(*audio, "hidden_size", "audio_config");
    const int layers = member_int(*audio, "num_hidden_layers", "audio_config");
    if (hidden != kHidden || layers != kLayers) {
      out.first_problem = "audio_config mismatch: hidden_size=" + std::to_string(hidden) +
                          " num_hidden_layers=" + std::to_string(layers) + " (audio_512 requires 1024/12)";
      return GemmaAudioWeightInspection::kIncomplete;
    }
    if (!regular_file(weights_path)) {
      if (error != nullptr) *error = "missing '" + weights_path + "'";
      return GemmaAudioWeightInspection::kIncomplete;
    }
    const SafetensorsFile file = SafetensorsFile::open_readonly(weights_path);
    for (const std::string &name : file.tensor_names()) {
      if (name.rfind("audio_tower.", 0) == 0 || name.rfind("embed_audio.", 0) == 0) ++out.observed_audio_tensors;
    }
    if (out.observed_audio_tensors == 0) {
      out.first_problem = "model.safetensors contains no audio_tower/embed_audio tensors (text-only source)";
      return GemmaAudioWeightInspection::kAbsent;
    }
    auto problem = [&](const std::string &message) {
      if (out.problems.size() < 8) out.problems.push_back(message);
      if (out.first_problem.empty()) out.first_problem = message;
    };
    for (const GemmaAudioTensorSpec &spec : specs) {
      if (!file.contains(spec.name)) {
        problem("missing audio tensor '" + spec.name + "'");
        continue;
      }
      const SafetensorInfo &info = file.info(spec.name);
      if (info.dtype != "BF16" && info.dtype != "F32") {
        problem("audio tensor '" + spec.name + "' has unsupported dtype '" + info.dtype + "' (expected BF16 or F32)");
        continue;
      }
      if (info.shape != spec.shape) {
        std::string found;
        for (const std::int64_t dim : info.shape) found += (found.empty() ? "[" : ",") + std::to_string(dim);
        found += info.shape.empty() ? "[]" : "]";
        problem("audio tensor '" + spec.name + "' has unexpected shape " + found);
      }
    }
    if (!out.problems.empty()) return GemmaAudioWeightInspection::kIncomplete;
    return GemmaAudioWeightInspection::kPresent;
  } catch (const std::exception &e) {
    if (error != nullptr) *error = e.what();
    if (out.first_problem.empty()) out.first_problem = e.what();
    return GemmaAudioWeightInspection::kIncomplete;
  }
}

bool looks_like_gemma_audio_safetensors_directory(const std::string &model_dir) {
  GemmaAudioWeightReport report;
  std::string error;
  return inspect_gemma_audio_safetensors_weights(model_dir, &report, &error) == GemmaAudioWeightInspection::kPresent &&
         error.empty();
}

bool validate_gemma_audio_mlx_source(const std::string &model_dir, const GemmaMlxQuantizationPlan &plan,
                                     std::string *error) {
  try {
    if (!plan.audio_tower.present) {
      throw std::runtime_error("model.safetensors contains no audio_tower/embed_audio tensors");
    }
    const std::string config_path = model_dir + "/config.json";
    const std::string weights_path = model_dir + "/model.safetensors";
    if (!regular_file(config_path)) throw std::runtime_error("missing '" + config_path + "'");
    const Json config = Json::parse(read_text_file(config_path));
    const std::string &model_type = member_string(config, "model_type", "config");
    if (model_type != "embedding_gemma2") {
      throw std::runtime_error("config.json model_type '" + model_type + "' is not embedding_gemma2");
    }
    const Json *audio = config.find("audio_config");
    if (audio == nullptr || !audio->is_object()) {
      throw std::runtime_error("config.json declares no audio_config");
    }
    const int hidden = member_int(*audio, "hidden_size", "audio_config");
    const int layers = member_int(*audio, "num_hidden_layers", "audio_config");
    if (hidden != kHidden || layers != kLayers) {
      throw std::runtime_error("audio_config mismatch: hidden_size=" + std::to_string(hidden) +
                               " num_hidden_layers=" + std::to_string(layers) + " (audio_512 requires 1024/12)");
    }
    if (!regular_file(weights_path)) throw std::runtime_error("missing '" + weights_path + "'");
    const SafetensorsFile file = SafetensorsFile::open_readonly(weights_path);
    for (const GemmaAudioTensorSpec &spec : gemma_audio_required_tensor_specs()) {
      std::string effective_dtype;
      std::string describe_error;
      if (!gemma_mlx_describe_tensor(file, plan, spec.name, spec.shape, &effective_dtype, &describe_error)) {
        throw std::runtime_error(describe_error);
      }
    }
    std::string value_error;
    if (!gemma_mlx_validate_media_quantization_values(file, plan, false, &value_error)) {
      throw std::runtime_error(value_error);
    }
    if (error != nullptr) error->clear();
    return true;
  } catch (const std::exception &e) {
    if (error != nullptr) {
      *error = "invalid EmbeddingGemma 2 MLX audio source: " + std::string(e.what());
    }
    return false;
  }
}

bool build_gemma_audio_mlprogram(const GemmaAudioWeightProvider &weights, int bucket_tokens,
                                 GemmaAudioProgramBuild *out, std::string *error) {
  try {
    if (out == nullptr) throw std::runtime_error("audio program build output is null");
    if (bucket_tokens <= 0 || bucket_tokens % 32 != 0) {
      throw std::runtime_error("audio bucket tokens must be a positive multiple of 32");
    }
    const int T = bucket_tokens;
    const int L = T * 4;
    const int TQ = ((T + kChunk - 1) / kChunk) * kChunk;
    const int blocks = TQ / kChunk;
    GemmaAudioProgramBuild build;
    build.bucket_tokens = T;
    build.bucket_frames = L;
    AudioGraph g(weights);
    auto stats = [&]() { return &build.weights; };

    // Repeated relative-position sinusoid inputs for every layer's relative_k_proj.
    const double inc = std::log(10000.0) / 510.0;
    std::array<double, 512> inv{};
    for (int i = 0; i < 512; ++i) inv[static_cast<std::size_t>(i)] = std::exp(-inc * i);
    std::vector<float> pos_embed(13 * kHidden);
    for (int p = 0; p < 13; ++p) {
      const double position = 12 - p;
      for (int k = 0; k < kHidden; ++k) {
        const double angle = position * inv[static_cast<std::size_t>(k % 512)];
        pos_embed[static_cast<std::size_t>(p) * kHidden + k] =
            static_cast<float>(k < 512 ? std::sin(angle) : std::cos(angle));
      }
    }
    const double q_scale = std::pow(static_cast<double>(kHeadDim), -0.5) / std::log(2.0);
    const double k_scale = std::log(1.0 + std::exp(1.0)) / std::log(2.0);
    std::vector<mlp::Value> relkeys_t;
    std::vector<mlp::Value> q_eff;
    for (int li = 0; li < kLayers; ++li) {
      const std::string pfx = "audio_tower.layers." + std::to_string(li) + ".self_attn.";
      std::vector<float> rw;
      std::string read_error;
      if (!weights.floats(pfx + "relative_k_proj.weight", &rw, &read_error)) {
        throw std::runtime_error(read_error.empty() ? "cannot read relative_k_proj weight" : read_error);
      }
      if (rw.size() != static_cast<std::size_t>(kHidden) * kHidden) {
        throw std::runtime_error("unexpected relative_k_proj weight shape in layer " + std::to_string(li));
      }
      std::vector<float> keys(13 * kHidden);
      for (int p = 0; p < 13; ++p) {
        for (int o = 0; o < kHidden; ++o) {
          double sum = 0.0;
          for (int i = 0; i < kHidden; ++i) {
            sum += static_cast<double>(pos_embed[static_cast<std::size_t>(p) * kHidden + i]) *
                   static_cast<double>(rw[static_cast<std::size_t>(o) * kHidden + i]);
          }
          keys[static_cast<std::size_t>(p) * kHidden + o] = static_cast<float>(sum);
        }
      }
      std::vector<float> transposed(kHeads * kHeadDim * 13);
      for (int h = 0; h < kHeads; ++h) {
        for (int d = 0; d < kHeadDim; ++d) {
          for (int p = 0; p < 13; ++p) {
            transposed[static_cast<std::size_t>((h * kHeadDim + d) * 13 + p)] =
                keys[static_cast<std::size_t>(p) * kHidden + h * kHeadDim + d];
          }
        }
      }
      relkeys_t.push_back(g.blob_f16(floats_to_f16(transposed, "relative_keys"), {kHeads, kHeadDim, 13},
                                     "relative_keys"));
      std::vector<float> pds;
      read_error.clear();
      if (!weights.floats(pfx + "per_dim_scale", &pds, &read_error)) {
        throw std::runtime_error(read_error.empty() ? "cannot read per_dim_scale" : read_error);
      }
      if (pds.size() != kHeadDim) throw std::runtime_error("unexpected per_dim_scale shape");
      std::vector<float> eff(kHeadDim);
      for (int d = 0; d < kHeadDim; ++d) {
        const double v = pds[static_cast<std::size_t>(d)];
        const double softplus = std::log1p(std::exp(v));
        eff[static_cast<std::size_t>(d)] = static_cast<float>(q_scale * softplus);
      }
      q_eff.push_back(g.blob_f16(floats_to_f16(eff, "query_scale"), {1, 1, kHeadDim}, "query_scale"));
    }

    const mlp::Value input_features{"input_features", mlp::kDataTypeFloat16, {1, 1, L, kMelBins}};
    const mlp::Value conv_mask0{"conv_mask0", mlp::kDataTypeFloat16, {1, L / 2, 1, 1}};
    const mlp::Value attention_bias{"attention_bias", mlp::kDataTypeFloat16, {1, 1, blocks, kChunk, kContext}};

    // ---------- convolutional subsampler ----------
    mlp::Value x = g.conv(input_features, g.tensor("audio_tower.subsample_conv_projection.layer0.conv.weight",
                                                   {128, 1, 3, 3}, stats(), "conv0"),
                          {2, 2}, {1, 1, 1, 1}, 1);
    x = g.transpose(x, {0, 2, 3, 1});  // [1, L/2, 64, 128]
    x = g.layer_norm(x, g.tensor("audio_tower.subsample_conv_projection.layer0.norm.weight", {128}, stats(), "ln0"),
                     static_cast<float>(kRmsEps));
    x = g.relu(x);
    x = g.mul(x, conv_mask0);
    x = g.transpose(x, {0, 3, 1, 2});
    x = g.conv(x, g.tensor("audio_tower.subsample_conv_projection.layer1.conv.weight", {32, 128, 3, 3}, stats(), "conv1"),
               {2, 2}, {1, 1, 1, 1}, 1);
    x = g.transpose(x, {0, 2, 3, 1});  // [1, T, 32, 32]
    x = g.layer_norm(x, g.tensor("audio_tower.subsample_conv_projection.layer1.norm.weight", {32}, stats(), "ln1"),
                     static_cast<float>(kRmsEps));
    x = g.relu(x);
    x = g.reshape(x, {1, T, 1024});
    x = g.linear(x, g.tensor("audio_tower.subsample_conv_projection.input_proj_linear.weight", {1024, 1024},
                             stats(), "Winput"), g.zero_bias(1024));

    for (int li = 0; li < kLayers; ++li) {
      const std::string p = "audio_tower.layers." + std::to_string(li) + ".";
      auto feed_forward = [&](mlp::Value h, const std::string &prefix) -> mlp::Value {
        mlp::Value residual = h;
        h = g.rms(h, g.tensor(prefix + ".pre_layer_norm.weight", {kHidden}, stats(), "Wrms"));
        h = g.clipped_linear(h, prefix + ".ffw_layer_1", stats(), "Wff1", kFfn);
        h = g.silu(h);
        h = g.clipped_linear(h, prefix + ".ffw_layer_2", stats(), "Wff2", kHidden);
        h = g.rms(h, g.tensor(prefix + ".post_layer_norm.weight", {kHidden}, stats(), "Wrms"));
        h = g.mul(h, g.scalar_f16(0.5f));
        return g.add(h, residual);
      };
      mlp::Value h = feed_forward(x, p + "feed_forward1");
      mlp::Value residual = h;
      h = g.rms(h, g.tensor(p + "norm_pre_attn.weight", {kHidden}, stats(), "Wrms"));
      mlp::Value q = g.clipped_linear(h, p + "self_attn.q_proj", stats(), "Wq", kHidden);
      mlp::Value k = g.clipped_linear(h, p + "self_attn.k_proj", stats(), "Wk", kHidden);
      mlp::Value v = g.clipped_linear(h, p + "self_attn.v_proj", stats(), "Wv", kHidden);
      q = g.reshape(q, {1, T, kHeads, kHeadDim});
      k = g.reshape(k, {1, T, kHeads, kHeadDim});
      v = g.reshape(v, {1, T, kHeads, kHeadDim});
      q = g.mul(q, q_eff[static_cast<std::size_t>(li)]);
      k = g.mul(k, g.scalar_f16(static_cast<float>(k_scale)));
      if (TQ > T) {
        std::vector<std::uint8_t> zero(static_cast<std::size_t>(TQ - T) * kHeads * kHeadDim);
        mlp::Value z = g.blob_f16(floats_to_f16(std::vector<float>(zero.size(), 0.0f), "zero_rows"),
                                  {1, TQ - T, kHeads, kHeadDim}, "zero_rows");
        q = g.concat({q, z}, 1);
        k = g.concat({k, z}, 1);
        v = g.concat({v, z}, 1);
      }
      mlp::Value qb = g.reshape(q, {1, blocks, kChunk, kHeads, kHeadDim});
      mlp::Value kb = g.reshape(k, {1, blocks, kChunk, kHeads, kHeadDim});
      mlp::Value vb = g.reshape(v, {1, blocks, kChunk, kHeads, kHeadDim});
      const std::vector<std::int32_t> block_pad = {0, 0, 1, 0, 0, 0, 0, 0, 0, 0};
      mlp::Value kctx = g.concat({g.slice_by_size(g.pad(kb, block_pad), {0, 0, 0, 0, 0},
                                                   {1, blocks, kChunk, kHeads, kHeadDim}), kb}, 2);
      mlp::Value vctx = g.concat({g.slice_by_size(g.pad(vb, block_pad), {0, 0, 0, 0, 0},
                                                   {1, blocks, kChunk, kHeads, kHeadDim}), vb}, 2);
      mlp::Value qblocks = g.transpose(qb, {0, 3, 1, 2, 4});
      kctx = g.transpose(kctx, {0, 3, 1, 2, 4});
      vctx = g.transpose(vctx, {0, 3, 1, 2, 4});
      mlp::Value ac = g.matmul(qblocks, kctx, false, true);  // [1,H,B,12,24]
      mlp::Value qflat = g.reshape(qblocks, {1, kHeads, blocks * kChunk, kHeadDim});
      mlp::Value bd = g.matmul(qflat, relkeys_t[static_cast<std::size_t>(li)], false, false);  // [1,H,B*12,13]
      bd = g.reshape(bd, {1, kHeads, blocks, kChunk, 13});
      bd = g.pad(bd, {0, 12});
      bd = g.reshape(bd, {1, kHeads, blocks, kChunk * 25});
      bd = g.slice_by_size(bd, {0, 0, 0, 0}, {1, kHeads, blocks, kChunk * kContext});
      bd = g.reshape(bd, {1, kHeads, blocks, kChunk, kContext});
      mlp::Value att = g.add(ac, bd);
      att = g.real_div(att, g.scalar_f16(50.0f));
      att = g.tanh(att);
      att = g.mul(att, g.scalar_f16(50.0f));
      att = g.add(att, attention_bias);
      att = g.softmax(att);
      mlp::Value ao = g.matmul(att, vctx, false, false);
      ao = g.transpose(ao, {0, 2, 3, 1, 4});
      ao = g.reshape(ao, {1, TQ, kHidden});
      ao = g.slice_by_size(ao, {0, 0, 0}, {1, T, kHidden});
      ao = g.clipped_linear(ao, p + "self_attn.post", stats(), "Wpost", kHidden);
      h = g.rms(ao, g.tensor(p + "norm_post_attn.weight", {kHidden}, stats(), "Wrms"));
      h = g.add(h, residual);

      // Light causal depthwise convolution block.
      mlp::Value conv_residual = h;
      h = g.rms(h, g.tensor(p + "lconv1d.pre_layer_norm.weight", {kHidden}, stats(), "Wrms"));
      h = g.clipped_linear(h, p + "lconv1d.linear_start", stats(), "Wlstart", 2 * kHidden);
      mlp::Value first = g.slice_by_size(h, {0, 0, 0}, {1, T, kHidden});
      mlp::Value second = g.slice_by_size(h, {0, 0, kHidden}, {1, T, kHidden});
      h = g.mul(first, g.sigmoid(second));
      h = g.transpose(h, {0, 2, 1});
      h = g.conv1d_depthwise(h, g.tensor(p + "lconv1d.depthwise_conv1d.weight", {kHidden, 1, 5}, stats(), "Wdw"),
                             kHidden, {4, 0});
      h = g.transpose(h, {0, 2, 1});
      h = g.rms(h, g.tensor(p + "lconv1d.conv_norm.weight", {kHidden}, stats(), "Wrms"));
      h = g.silu(h);
      h = g.clipped_linear(h, p + "lconv1d.linear_end", stats(), "Wlend", kHidden);
      h = g.add(h, conv_residual);
      h = feed_forward(h, p + "feed_forward2");
      h = g.rms(h, g.tensor(p + "norm_out.weight", {kHidden}, stats(), "Wrms"));
      x = h;
    }

    x = g.linear(x, g.tensor("audio_tower.output_proj.weight", {kMidi, kHidden}, stats(), "Wout"),
                 g.tensor("audio_tower.output_proj.bias", {kMidi}, stats(), "bout"));
    x = g.rms(x, std::nullopt);
    x = g.linear(x, g.tensor("embed_audio.embedding_projection.weight", {kTextHidden, kMidi}, stats(), "Wembed"),
                 g.zero_bias(kTextHidden));
    x = g.op("cast", {{"x", {x}}, {"dtype", {g.string("fp32")}}}, mlp::kDataTypeFloat32, {1, T, kTextHidden});
    // Ensure the serialized output uses the final cast value.
    x.name = g.program.op("identity", {{"x", {x}}}, mlp::kDataTypeFloat32, {1, T, kTextHidden}, "audio_tokens").name;

    mlp::ModelSpec spec;
    spec.function_name = kGemmaAudioFunctionName;
    spec.opset = "CoreML8";
    spec.inputs = {{"input_features", 65552, {1, 1, L, kMelBins}},
                   {"conv_mask0", 65552, {1, L / 2, 1, 1}},
                   {"attention_bias", 65552, {1, 1, blocks, kChunk, kContext}}};
    spec.outputs = {{"audio_tokens", 65568, {1, T, kTextHidden}}};
    const std::string model_bytes = g.program.serialize_model(spec);
    const std::string weight_bytes = g.blobs.serialize();

    build.operation_count = g.program.operation_count();
    build.weight_blob_count = g.blobs.count();
    build.model_bytes = model_bytes;
    build.weight_bytes = weight_bytes;
    *out = std::move(build);
    if (error != nullptr) error->clear();
    return true;
  } catch (const std::exception &e) {
    if (error != nullptr) *error = std::string("Gemma audio ML Program build failed: ") + e.what();
    return false;
  }
}

namespace {

bool generate_gemma_audio_package_from_provider(const GemmaAudioWeightProvider &provider,
                                                const std::string &model_dir, const std::string &output_dir,
                                                int bucket_tokens, const std::string &source_mode,
                                                const std::string &source_dtype,
                                                const std::string &tower_source_dtype,
                                                std::size_t quantized_modules,
                                                std::size_t high_precision_modules,
                                                GemmaAudioConversionReport *report_out, std::string *error) {
  try {
    if (bucket_tokens <= 0 || bucket_tokens % 32 != 0) {
      throw std::runtime_error("audio bucket tokens must be a positive multiple of 32");
    }
    const std::string safetensors_path = model_dir + "/model.safetensors";
    GemmaAudioProgramBuild build;
    std::string build_error;
    if (!build_gemma_audio_mlprogram(provider, bucket_tokens, &build, &build_error)) {
      throw std::runtime_error(build_error);
    }
    const int T = build.bucket_tokens;
    const int L = build.bucket_frames;
    GemmaAudioConversionReport report;
    report.bucket_tokens = T;
    report.bucket_frames = L;
    report.layers = kLayers;
    report.weights = build.weights;
    report.operation_count = build.operation_count;
    report.weight_blob_count = build.weight_blob_count;
    report.model_bytes = build.model_bytes.size();
    report.weight_bytes = build.weight_bytes.size();
    report.model_sha256 = sha256_bytes(build.model_bytes);
    report.weight_sha256 = sha256_bytes(build.weight_bytes);
    report.source_safetensors_sha256 = sha256_file(safetensors_path);
    report.source_config_sha256 = sha256_file(model_dir + "/config.json");
    report.source_mode = source_mode;
    report.source_dtype = source_dtype;
    report.quantized_modules = quantized_modules;
    report.high_precision_modules = high_precision_modules;

    const fs::path output(output_dir);
    const fs::path package = output / kGemmaAudioPackageName;
    const fs::path coreml_path = package / "Data/com.apple.CoreML";
    std::error_code ec;
    fs::remove_all(package, ec);
    fs::create_directories(coreml_path / "weights");
    write_bytes_file((coreml_path / "model.mlmodel").string(), build.model_bytes);
    write_bytes_file((coreml_path / "weights/weight.bin").string(), build.weight_bytes);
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

    Json doc = Json::object();
    doc.set("format", Json("ghostane-embed-gemma-audio-conversion-report/1"));
    doc.set("model_name", Json("embeddinggemma-2"));
    doc.set("function_name", Json(kGemmaAudioFunctionName));
    doc.set("bucket_tokens", Json(static_cast<long long>(T)));
    doc.set("bucket_frames", Json(static_cast<long long>(L)));
    doc.set("profile", Json("fp16"));
    doc.set("target_compute_units", Json("cpuAndNeuralEngine"));
    doc.set("converter_version", Json("native-audio-mlprogram-fp16-v1"));
    doc.set("source_directory_is_read_only", Json(true));
    doc.set("source_safetensors_sha256", Json(report.source_safetensors_sha256));
    doc.set("source_config_sha256", Json(report.source_config_sha256));
    if (!tower_source_dtype.empty()) {
      doc.set("source_mode", Json(source_mode));
      doc.set("source_dtype", Json(source_dtype));
      Json multitower = Json::object();
      multitower.set("tower", Json("audio"));
      multitower.set("source", Json("same_mlx_model_safetensors"));
      multitower.set("tower_source_dtype", Json(tower_source_dtype));
      multitower.set("quantized_modules", Json(static_cast<long long>(quantized_modules)));
      multitower.set("high_precision_modules", Json(static_cast<long long>(high_precision_modules)));
      doc.set("multitower", std::move(multitower));
    }
    Json weights = Json::object();
    weights.set("tensors", Json(static_cast<long long>(report.weights.weight_tensors)));
    weights.set("elements", Json(static_cast<long long>(report.weights.weight_elements)));
    weights.set("bf16_tensors", Json(static_cast<long long>(report.weights.bf16_tensors)));
    weights.set("overflow_count", Json(static_cast<long long>(report.weights.overflow_count)));
    weights.set("nonfinite_count", Json(static_cast<long long>(report.weights.nonfinite_count)));
    weights.set("max_abs", Json(report.weights.max_abs));
    doc.set("weights", std::move(weights));
    Json pkg = Json::object();
    pkg.set("operations", Json(static_cast<long long>(report.operation_count)));
    pkg.set("weight_blobs", Json(static_cast<long long>(report.weight_blob_count)));
    pkg.set("model_mlmodel_bytes", Json(static_cast<long long>(report.model_bytes)));
    pkg.set("model_mlmodel_sha256", Json(report.model_sha256));
    pkg.set("weight_bin_bytes", Json(static_cast<long long>(report.weight_bytes)));
    pkg.set("weight_bin_sha256", Json(report.weight_sha256));
    doc.set("package", std::move(pkg));
    report.report_path = (output / "conversion_report.json").string();
    write_bytes_file(report.report_path, doc.dump(2) + "\n");
    if (report_out != nullptr) *report_out = report;
    if (error != nullptr) error->clear();
    return true;
  } catch (const std::exception &e) {
    if (error != nullptr) *error = std::string("Gemma audio conversion failed: ") + e.what();
    return false;
  }
}

}  // namespace

bool generate_gemma_audio_coreml_package(const std::string &model_dir, const std::string &output_dir,
                                         int bucket_tokens, GemmaAudioConversionReport *report_out,
                                         std::string *error) {
  try {
    if (bucket_tokens <= 0 || bucket_tokens % 32 != 0) {
      throw std::runtime_error("audio bucket tokens must be a positive multiple of 32");
    }
    GemmaAudioWeightReport inspection;
    std::string inspection_error;
    const GemmaAudioWeightInspection state =
        inspect_gemma_audio_safetensors_weights(model_dir, &inspection, &inspection_error);
    if (state != GemmaAudioWeightInspection::kPresent) {
      throw std::runtime_error(inspection.first_problem.empty() ?
                                   (inspection_error.empty() ? "source has no convertible audio weights" : inspection_error)
                                   : inspection.first_problem);
    }
    const SafetensorsFile file = SafetensorsFile::open_readonly(model_dir + "/model.safetensors");
    const SafetensorsAudioWeightProvider provider(file);
    return generate_gemma_audio_package_from_provider(provider, model_dir, output_dir, bucket_tokens,
                                                      "safetensors-directory", "", "", 0, 0, report_out, error);
  } catch (const std::exception &e) {
    if (error != nullptr) *error = std::string("Gemma audio conversion failed: ") + e.what();
    return false;
  }
}

bool generate_gemma_audio_mlx_coreml_package(const std::string &model_dir, const GemmaMlxQuantizationPlan &plan,
                                             const std::string &output_dir, int bucket_tokens,
                                             GemmaAudioConversionReport *report_out, std::string *error) {
  try {
    if (bucket_tokens <= 0 || bucket_tokens % 32 != 0) {
      throw std::runtime_error("audio bucket tokens must be a positive multiple of 32");
    }
    std::string validation_error;
    if (!validate_gemma_audio_mlx_source(model_dir, plan, &validation_error)) {
      throw std::runtime_error(validation_error);
    }
    const SafetensorsFile file = SafetensorsFile::open_readonly(model_dir + "/model.safetensors");
    const MlxAudioWeightProvider provider(file, plan);
    return generate_gemma_audio_package_from_provider(
        provider, model_dir, output_dir, bucket_tokens, "mlx-multitower-directory", plan.audio_tower.source_dtype,
        plan.audio_tower.source_dtype, plan.audio_tower.quantized_modules(), plan.audio_tower.high_precision_modules(),
        report_out, error);
  } catch (const std::exception &e) {
    if (error != nullptr) *error = std::string("Gemma audio conversion failed: ") + e.what();
    return false;
  }
}

}  // namespace ghostane
