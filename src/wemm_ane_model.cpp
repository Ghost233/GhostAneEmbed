#include "wemm_ane_model.h"

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ane_private.h"
#include "ane_quant.h"
#include "ane_w8a8.h"
#include "ane_w4a16.h"
#include "ane_w8a16.h"
#include "json_dom.h"
#include "wemm_attention.h"
#include "wemm_ane_cache.h"
#include "wemm_gdn.h"
#include "wemm_gguf_source.h"
#include "wemm_mlx_source.h"
#include "wemm_tensor.h"
#include "wemm_weights.h"
#include "wemm_w8a8_calibration.h"

namespace ghostane {
namespace {


double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

bool stat_regular(const std::string &path, std::uintmax_t *size, long long *mtime_ns) {
  struct stat st {};
  if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
  if (size != nullptr) *size = static_cast<std::uintmax_t>(st.st_size);
  if (mtime_ns != nullptr) {
    *mtime_ns = static_cast<long long>(st.st_mtimespec.tv_sec) * 1000000000LL + st.st_mtimespec.tv_nsec;
  }
  return true;
}

bool read_text_file(const std::string &path, std::string *out) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  out->assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  return true;
}

bool write_bytes_atomic(const std::string &path, const void *data, std::size_t bytes) {
  const std::string temp = path + ".tmp-" + std::to_string(static_cast<long long>(::getpid()));
  FILE *file = std::fopen(temp.c_str(), "wb");
  if (file == nullptr) return false;
  bool ok = bytes == 0 || std::fwrite(data, 1, bytes, file) == bytes;
  if (std::fflush(file) != 0) ok = false;
  if (ok && ::fsync(::fileno(file)) != 0) ok = false;
  if (std::fclose(file) != 0) ok = false;
  if (!ok) {
    std::remove(temp.c_str());
    return false;
  }
  if (std::rename(temp.c_str(), path.c_str()) != 0) {
    std::remove(temp.c_str());
    return false;
  }
  return true;
}

bool read_fp16_file(const std::string &path, std::size_t count, std::vector<std::uint16_t> *out) {
  std::uintmax_t size = 0;
  if (!stat_regular(path, &size, nullptr)) return false;
  if (size != static_cast<std::uintmax_t>(count) * sizeof(std::uint16_t)) return false;
  FILE *file = std::fopen(path.c_str(), "rb");
  if (file == nullptr) return false;
  out->resize(count);
  const std::size_t bytes = count * sizeof(std::uint16_t);
  const bool ok = std::fread(out->data(), 1, bytes, file) == bytes;
  std::fclose(file);
  if (!ok) out->clear();
  return ok;
}

bool read_bytes_file(const std::string &path, std::size_t expected, std::vector<std::uint8_t> *out) {
  std::uintmax_t size = 0;
  if (!stat_regular(path, &size, nullptr) || size != static_cast<std::uintmax_t>(expected)) return false;
  FILE *file = std::fopen(path.c_str(), "rb");
  if (file == nullptr) return false;
  out->resize(expected);
  const bool ok = expected == 0 || std::fread(out->data(), 1, expected, file) == expected;
  std::fclose(file);
  if (!ok) out->clear();
  return ok;
}

std::string canonical_path(const std::string &path) {
  std::error_code ec;
  const std::filesystem::path resolved = std::filesystem::weakly_canonical(path, ec);
  return ec ? path : resolved.string();
}

std::vector<std::int64_t> tensor_shape(const WemmWeightSource &source, const std::string &name) {
  std::vector<std::int64_t> shape;
  std::string error;
  if (!source.describe(name, nullptr, &shape, &error)) throw std::runtime_error(error);
  return shape;
}

std::vector<float> read_fp32(const WemmWeightSource &source, const std::string &name) {
  std::vector<float> values;
  std::string error;
  if (!source.to_float32(name, &values, &error)) throw std::runtime_error(error);
  return values;
}

std::vector<float> read_1d(const WemmWeightSource &source, const std::string &name, std::int64_t cols) {
  const std::vector<std::int64_t> shape = tensor_shape(source, name);
  if (shape.size() != 1 || shape[0] != cols) {
    throw std::runtime_error("tensor '" + name + "' has unexpected shape");
  }
  return read_fp32(source, name);
}

std::vector<float> read_2d(const WemmWeightSource &source, const std::string &name, std::int64_t rows,
                           std::int64_t cols) {
  const std::vector<std::int64_t> shape = tensor_shape(source, name);
  if (shape.size() != 2 || shape[0] != rows || shape[1] != cols) {
    throw std::runtime_error("tensor '" + name + "' has unexpected shape");
  }
  return read_fp32(source, name);
}

void append_matrix(std::vector<float> &fused, const std::vector<float> &matrix) {
  fused.insert(fused.end(), matrix.begin(), matrix.end());
}

std::string kernel_tag(int layer, const char *suffix) {
  char buffer[64];
  std::snprintf(buffer, sizeof(buffer), "layer%02d.%s", layer, suffix);
  return buffer;
}

struct KernelSpec {
  std::string tag;
  int input_features = 0;
  int output_features = 0;
};

// Hardware resident ANE program capacity on M5 Pro / macOS 27.2.1 is 124 live
// _ANEInMemoryModel instances (model #125 fails loadWithQoS with Code=54 even
// after unloadWithQoS while the model object stays alive). Keep at most 116
// resident ANE kernels (8 slots safety margin): 0.9B/3B (96) and W8A8 (99) keep
// 100% of linear/MLP projections on ANE with zero changes. For larger models
// (e.g. 32L 5B/9B = 128), run the tail mlp_down projections (layers 20..31 = 12)
// on CPU Accelerate FP32 directly from the freshly computed FP32 SiLU*up result,
// keeping 116/128 (90.6%) projections resident on private ANE with exact
// ane-fp16+cpu-fp32 precision and zero unload/reload churn.
constexpr std::size_t kMaxResidentAnePrograms = 116;

std::vector<bool> compute_cpu_mlp_down_mask(const WemmConfig &cfg, AneQuantMode quant) {
  std::vector<bool> mask(static_cast<std::size_t>(cfg.num_hidden_layers), false);
  const std::size_t total = static_cast<std::size_t>(cfg.num_hidden_layers) * 4;
  if (quant == AneQuantMode::kW8A8 || total <= kMaxResidentAnePrograms) return mask;
  std::size_t overflow = total - kMaxResidentAnePrograms;
  for (int li = cfg.num_hidden_layers - 1; li >= 0 && overflow > 0; --li) {
    mask[static_cast<std::size_t>(li)] = true;
    --overflow;
  }
  return mask;
}

std::vector<KernelSpec> expected_kernel_specs(const WemmConfig &cfg,
                                              const std::vector<bool> &cpu_mlp_down) {
  const int H = cfg.hidden_size;
  const int I = cfg.intermediate_size;
  const int heads = cfg.linear_num_value_heads;
  const int key_heads = cfg.linear_num_key_heads;
  const int key_dim = key_heads * cfg.linear_key_head_dim;
  const int value_dim = heads * cfg.linear_value_head_dim;
  const int conv_dim = key_dim * 2 + value_dim;
  const int q_out = cfg.num_attention_heads * cfg.head_dim * 2;
  const int kv_out = cfg.num_key_value_heads * cfg.head_dim;
  const int q_stride = cfg.num_attention_heads * cfg.head_dim;
  std::vector<KernelSpec> specs;
  specs.reserve(static_cast<std::size_t>(cfg.num_hidden_layers) * 4);
  for (int li = 0; li < cfg.num_hidden_layers; ++li) {
    if (cfg.layer_types[static_cast<std::size_t>(li)] == "linear_attention") {
      specs.push_back({kernel_tag(li, "gdn_in_proj"), H, conv_dim + value_dim + 2 * heads});
      specs.push_back({kernel_tag(li, "gdn_out_proj"), value_dim, H});
    } else {
      specs.push_back({kernel_tag(li, "attn_qkv_proj"), H, q_out + 2 * kv_out});
      specs.push_back({kernel_tag(li, "attn_o_proj"), q_stride, H});
    }
    specs.push_back({kernel_tag(li, "mlp_gate_up"), H, 2 * I});
    if (!cpu_mlp_down[static_cast<std::size_t>(li)]) {
      specs.push_back({kernel_tag(li, "mlp_down"), I, H});
    }
  }
  return specs;
}

const ane_w8a8::CalibrationEntry *find_w8a8_calibration(const std::string &tag, int input_features,
                                                       int output_features) {
  for (std::size_t i = 0; i < ane_w8a8::kWemmOfficialActivationCalibrationCount; ++i) {
    const ane_w8a8::CalibrationEntry &entry =
        ane_w8a8::kWemmOfficialActivationCalibrationTable[i];
    if (tag == entry.tag && input_features == entry.input_features &&
        output_features == entry.output_features) {
      return &entry;
    }
  }
  return nullptr;
}

bool w8a8_calibration_matches_layout(const std::vector<KernelSpec> &specs, std::string *detail) {
  if (specs.size() != ane_w8a8::kWemmOfficialActivationCalibrationCount) {
    if (detail != nullptr) {
      *detail = "expected " + std::to_string(ane_w8a8::kWemmOfficialActivationCalibrationCount) +
                " calibrated projection kernels but model layout has " + std::to_string(specs.size());
    }
    return false;
  }
  for (std::size_t i = 0; i < specs.size(); ++i) {
    const ane_w8a8::CalibrationEntry &entry =
        ane_w8a8::kWemmOfficialActivationCalibrationTable[i];
    if (specs[i].tag != entry.tag || specs[i].input_features != entry.input_features ||
        specs[i].output_features != entry.output_features) {
      if (detail != nullptr) {
        *detail = "projection " + std::to_string(i) + " '" + specs[i].tag + "' " +
                  std::to_string(specs[i].input_features) + "->" +
                  std::to_string(specs[i].output_features) + " does not match calibration entry '" +
                  entry.tag + "' " + std::to_string(entry.input_features) + "->" +
                  std::to_string(entry.output_features);
      }
      return false;
    }
  }
  return true;
}

std::vector<int> unique_activation_inputs(const std::vector<KernelSpec> &specs) {
  std::set<int> inputs;
  for (const KernelSpec &spec : specs) inputs.insert(spec.input_features);
  return std::vector<int>(inputs.begin(), inputs.end());
}

std::string shared_activation_kernel_tag(int input_features) {
  return "shared_unit_qdq_in" + std::to_string(input_features);
}

std::string hex64_string(std::uint64_t value) {
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "0x%016llx", static_cast<unsigned long long>(value));
  return std::string(buffer);
}

std::size_t total_activation_scale_channels(const std::vector<KernelSpec> &specs) {
  std::size_t total = 0;
  for (const KernelSpec &spec : specs) total += static_cast<std::size_t>(spec.input_features);
  return total;
}

Json w8a8_activation_kernels_json(const std::vector<int> &inputs) {
  Json list = Json::array();
  for (const int input_features : inputs) {
    Json item = Json::object();
    item.set("tag", Json(shared_activation_kernel_tag(input_features)));
    item.set("kind", Json("weightless-unit-scale-int8-quantize-dequantize"));
    item.set("input_features", Json(input_features));
    item.set("output_features", Json(input_features));
    item.set("spatial_length", Json(kWemmShortBucketTokens));
    item.set("scale_fp16_bits", Json(15360));  // fp16 1.0: host pre-scales by 1/act_scale
    item.set("scale_hex", Json("0x3c00"));
    item.set("scale_fp16", Json(1.0));
    item.set("zero_point", Json(0));
    item.set("private_models", Json(1));
    list.push(std::move(item));
  }
  return list;
}

bool manifest_matches(const Json &manifest, const std::string &cache_key, const std::string &config_sha,
                      const std::string &weights_sha, std::uintmax_t weights_bytes,
                      long long weights_mtime_sec, long long weights_mtime_nsec, const std::string &dir,
                      const std::vector<KernelSpec> &specs, const WemmAnECacheSpec &cache_spec,
                      const std::string &source_dtype) {
  if (!manifest.is_object()) return false;
  auto str_is = [&](const char *key, const std::string &expected) {
    const Json *v = manifest.find(key);
    return v != nullptr && v->is_string() && v->as_string() == expected;
  };
  auto int_is = [&](const char *key, long long expected) {
    const Json *v = manifest.find(key);
    return v != nullptr && v->is_number() && static_cast<long long>(v->as_number()) == expected;
  };
  if (!str_is("format_version", cache_spec.format_version) || !str_is("profile", cache_spec.manifest_profile) ||
      !str_is("requested_quant", cache_spec.requested_quant) ||
      !str_is("source_dtype", source_dtype) ||
      !str_is("cache_key", cache_key) || !str_is("config_sha256", config_sha) ||
      !str_is("weights_sha256", weights_sha)) {
    return false;
  }
  if (cache_spec.mode == AneQuantMode::kW8A16 &&
      (!str_is("weight_precision", cache_spec.weight_precision) ||
       !str_is("activation_precision", cache_spec.activation_precision))) {
    return false;
  }
  const long long expected_activation_kernels =
      static_cast<long long>(unique_activation_inputs(specs).size());
  if (cache_spec.mode == AneQuantMode::kW4A16 &&
      (!str_is("weight_precision", cache_spec.weight_precision) ||
       !str_is("activation_precision", cache_spec.activation_precision) ||
       !str_is("weight_quantization", cache_spec.weight_quantization) ||
       !str_is("weight_storage", cache_spec.weight_storage) ||
       !str_is("effective_profile", cache_spec.manifest_profile))) {
    return false;
  }
  if (cache_spec.mode == AneQuantMode::kW8A8 &&
      (!str_is("weight_precision", cache_spec.weight_precision) ||
       !str_is("activation_precision", cache_spec.activation_precision) ||
       !str_is("weight_quantization", cache_spec.weight_quantization) ||
       !str_is("weight_storage", cache_spec.weight_storage) ||
       !str_is("activation_calibration", cache_spec.activation_calibration_id) ||
       !str_is("activation_scale_mode", ane_w8a8::kActivationScaleMode) ||
       !str_is("activation_scale_folding", ane_w8a8::kActivationScaleFolding) ||
       !int_is("activation_scale_channels_total",
               static_cast<long long>(total_activation_scale_channels(specs))) ||
       !int_is("activation_quant_kernel_count", expected_activation_kernels) ||
       !int_is("ane_model_count", static_cast<long long>(specs.size()) + expected_activation_kernels))) {
    return false;
  }
  if (!int_is("bucket_tokens", kWemmShortBucketTokens) || !int_is("weights_bytes", static_cast<long long>(weights_bytes)) ||
      !int_is("weights_mtime_sec", weights_mtime_sec) ||
      !int_is("weights_mtime_nsec", weights_mtime_nsec) ||
      !int_is("kernel_count", static_cast<long long>(specs.size()))) {
    return false;
  }
  const Json *kernels = manifest.find("kernels");
  if (kernels == nullptr || !kernels->is_array() || kernels->as_array().size() != specs.size()) return false;
  for (std::size_t i = 0; i < specs.size(); ++i) {
    const Json &entry = kernels->as_array()[i];
    if (!entry.is_object()) return false;
    const Json *tag = entry.find("tag");
    const Json *in = entry.find("input_features");
    const Json *out = entry.find("output_features");
    const Json *bytes = entry.find("bytes");
    if (tag == nullptr || !tag->is_string() || tag->as_string() != specs[i].tag || in == nullptr ||
        !in->is_number() || in->as_int() != specs[i].input_features || out == nullptr || !out->is_number() ||
        out->as_int() != specs[i].output_features || bytes == nullptr || !bytes->is_number() ||
        static_cast<unsigned long long>(bytes->as_int64()) !=
            static_cast<unsigned long long>(wemm_ane_cached_weight_bytes(
                cache_spec.mode, specs[i].input_features, specs[i].output_features))) {
      return false;
    }
    if (cache_spec.mode == AneQuantMode::kW8A8) {
      const ane_w8a8::CalibrationEntry *calibration =
          find_w8a8_calibration(specs[i].tag, specs[i].input_features, specs[i].output_features);
      const Json *kernel_precision = entry.find("weight_precision");
      const Json *activation_precision = entry.find("activation_precision");
      const Json *activation_scale_count = entry.find("activation_scale_count");
      const Json *activation_scale_hash = entry.find("activation_scale_hash_fnv1a64");
      const Json *activation_kernel = entry.find("activation_kernel");
      if (calibration == nullptr || kernel_precision == nullptr || !kernel_precision->is_string() ||
          kernel_precision->as_string() != cache_spec.weight_precision || activation_precision == nullptr ||
          !activation_precision->is_string() ||
          activation_precision->as_string() != cache_spec.activation_precision ||
          activation_scale_count == nullptr || !activation_scale_count->is_number() ||
          activation_scale_count->as_int() != static_cast<int>(calibration->input_features) ||
          activation_scale_hash == nullptr || !activation_scale_hash->is_string() ||
          activation_scale_hash->as_string() != hex64_string(calibration->scale_hash_fnv1a64) ||
          activation_kernel == nullptr || !activation_kernel->is_string() ||
          activation_kernel->as_string() != shared_activation_kernel_tag(specs[i].input_features)) {
        return false;
      }
    }
    std::uintmax_t blob_size = 0;
    const std::size_t expected_bytes = wemm_ane_cached_weight_bytes(
        cache_spec.mode, specs[i].input_features, specs[i].output_features);
    if (!stat_regular(dir + "/" + specs[i].tag + cache_spec.blob_extension, &blob_size, nullptr) ||
        blob_size != expected_bytes) {
      return false;
    }
  }
  return true;
}

}  // namespace

struct WemmAneModel::Impl {
  struct Layer {
    std::string type;
    std::vector<float> input_layernorm;
    std::vector<float> post_attention_layernorm;
    // linear_attention (GDN) CPU FP32 auxiliary weights
    std::vector<float> conv1d;
    std::vector<float> a_log;
    std::vector<float> dt_bias;
    std::vector<float> gdn_norm;
    // full_attention CPU FP32 auxiliary weights
    std::vector<float> q_norm;
    std::vector<float> k_norm;
    std::vector<float> mlp_down_cpu;  // populated only when offloaded above ANE cap
  };

  WemmConfig config;
  std::string model_dir;
  std::string cache_dir_option;
  std::string cache_root;
  std::string cache_dir_path;
  std::string cache_key;
  std::string cache_status = "disabled";
  std::string requested_quant = "original";
  AneQuantMode quant_mode = AneQuantMode::kOriginal;
  WemmAnECacheSpec cache_spec;
  AneQuantPolicy quant_policy;
  std::string source_dtype;
  std::string model_real;
  std::string config_sha;
  std::string weights_sha;
  std::uintmax_t weights_bytes = 0;
  long long weights_mtime_ns = 0;
  long long weights_mtime_sec() const { return weights_mtime_ns / 1000000000LL; }
  long long weights_mtime_nsec() const { return weights_mtime_ns % 1000000000LL; }
  bool cache_enabled = false;
  bool cache_hit = false;
  double cache_lookup_ms = 0.0;
  double weights_hash_ms = 0.0;
  double cache_read_ms = 0.0;
  double cache_write_ms = 0.0;
  bool identity_prehashed = false;
  std::string prehashed_config_sha;
  std::string prehashed_weights_sha;
  std::vector<std::pair<std::string, std::string>> prehashed_weight_files;
  double prehashed_weights_hash_ms = 0.0;

  SafetensorsLayout weights_layout;
  struct SourceFileStat {
    std::string rel_path;
    std::uintmax_t bytes = 0;
    long long mtime_ns = 0;
    long long mtime_sec() const { return mtime_ns / 1000000000LL; }
    long long mtime_nsec() const { return mtime_ns % 1000000000LL; }
  };
  std::vector<SourceFileStat> source_file_stats;
  std::vector<std::pair<std::string, std::string>> source_weight_files;
  SafetensorsFile weights;
  std::unique_ptr<gguf::MappedModel> gguf_weights;
  std::unique_ptr<WemmWeightSource> source;
  std::string embed_name = "model.language_model.embed_tokens.weight";
  std::vector<Layer> layers;
  std::vector<float> final_norm;
  std::vector<bool> cpu_mlp_down;
  std::vector<std::unique_ptr<ane_private::LinearKernel>> kernels;  // 4 per layer (slot 3 may be null if CPU mlp_down)
  // T30b: one shared weightless unit-scale ANE activation qdq kernel per
  // unique projection input_features (3 for official WeMM-0.9B) so resident
  // ANE programs stay at 96 conv + 3 shared activation = 99 (below the
  // measured ~126 private ANE program capacity).
  std::vector<std::unique_ptr<ane_private::SharedActivationKernel>> shared_activation_kernels;
  WemmPrepareStats prepare;

  int H = 0;
  int I = 0;
  int gdn_heads = 0;
  int key_heads = 0;
  int key_head_dim = 0;
  int value_head_dim = 0;
  int key_dim = 0;
  int value_dim = 0;
  int conv_dim = 0;
  int q_heads = 0;
  int kv_heads = 0;
  int attn_head_dim = 0;
  int q_stride = 0;
  int kv_stride = 0;
  int rotary_dim = 0;
  int max_tokens = 0;
  float rms_eps = 1e-6f;
  float rope_theta = 1e7f;
  int embedding_token_id = -1;
  int output_dimension = 0;
  int vocab_size = 0;

  void configure_dimensions() {
    H = config.hidden_size;
    I = config.intermediate_size;
    gdn_heads = config.linear_num_value_heads;
    key_heads = config.linear_num_key_heads;
    key_head_dim = config.linear_key_head_dim;
    value_head_dim = config.linear_value_head_dim;
    key_dim = key_heads * key_head_dim;
    value_dim = gdn_heads * value_head_dim;
    conv_dim = key_dim * 2 + value_dim;
    q_heads = config.num_attention_heads;
    kv_heads = config.num_key_value_heads;
    attn_head_dim = config.head_dim;
    q_stride = q_heads * attn_head_dim;
    kv_stride = kv_heads * attn_head_dim;
    rotary_dim = config.rotary_dim;
    max_tokens = config.max_tokens;
    rms_eps = config.rms_norm_eps;
    rope_theta = config.rope_theta;
    embedding_token_id = config.embedding_token_id;
    output_dimension = config.output_dimension;
    vocab_size = config.vocab_size;
  }

  void lookup_cache(const std::vector<KernelSpec> &specs) {
    if (cache_dir_option.empty()) {
      cache_status = "disabled";
      return;
    }
    const double lookup_start = now_ms();
    cache_root = wemm_ane_cache_root(cache_dir_option, quant_mode);
    const bool gguf_source = source != nullptr && source->is_gguf();
    const bool sharded = !gguf_source && weights_layout.is_sharded;
    const std::string weights_path = gguf_source ? model_dir : model_dir + "/model.safetensors";
    // A GGUF text pack embeds its config metadata in the single read-only file,
    // so config_sha256 is the same content hash as weights_sha256 for that source.
    config_sha = (identity_prehashed && !prehashed_config_sha.empty())
                     ? prehashed_config_sha
                     : (gguf_source ? sha256_file(weights_path) : sha256_file(model_dir + "/config.json"));
    model_real = canonical_path(model_dir);
    source_file_stats.clear();
    if (sharded) {
      std::vector<std::string> rels;
      rels.push_back(weights_layout.index_file);
      for (const std::string &s : weights_layout.shard_files) rels.push_back(s);
      std::sort(rels.begin(), rels.end());
      rels.erase(std::unique(rels.begin(), rels.end()), rels.end());
      weights_bytes = 0;
      weights_mtime_ns = 0;
      for (const std::string &rel : rels) {
        SourceFileStat st_entry;
        st_entry.rel_path = rel;
        if (!stat_regular(model_dir + "/" + rel, &st_entry.bytes, &st_entry.mtime_ns)) {
          cache_status = "disabled_unreadable_source";
          cache_lookup_ms = now_ms() - lookup_start;
          return;
        }
        weights_bytes += st_entry.bytes;
        if (st_entry.mtime_ns > weights_mtime_ns) weights_mtime_ns = st_entry.mtime_ns;
        source_file_stats.push_back(std::move(st_entry));
      }
    } else if (!stat_regular(weights_path, &weights_bytes, &weights_mtime_ns)) {
      cache_status = "disabled_unreadable_source";
      cache_lookup_ms = now_ms() - lookup_start;
      return;
    }
    auto source_files_match = [&](const Json &obj, bool require_sha,
                                  std::vector<std::pair<std::string, std::string>> *loaded_shas) -> bool {
      if (!sharded) return true;
      const Json *arr = obj.find("source_files");
      if (arr == nullptr || !arr->is_array() || arr->as_array().size() != source_file_stats.size()) {
        return false;
      }
      if (loaded_shas != nullptr) loaded_shas->clear();
      for (std::size_t i = 0; i < source_file_stats.size(); ++i) {
        const Json &item = arr->as_array()[i];
        if (!item.is_object()) return false;
        const Json *f = item.find("file");
        const Json *b = item.find("bytes");
        const Json *ms = item.find("mtime_sec");
        const Json *mn = item.find("mtime_nsec");
        if (f == nullptr || !f->is_string() || f->as_string() != source_file_stats[i].rel_path ||
            b == nullptr || !b->is_number() ||
            static_cast<std::uintmax_t>(b->as_int64()) != source_file_stats[i].bytes ||
            ms == nullptr || !ms->is_number() ||
            static_cast<long long>(ms->as_number()) != source_file_stats[i].mtime_sec() ||
            mn == nullptr || !mn->is_number() ||
            static_cast<long long>(mn->as_number()) != source_file_stats[i].mtime_nsec()) {
          return false;
        }
        if (require_sha) {
          const Json *sh = item.find("sha256");
          if (sh == nullptr || !sh->is_string() || sh->as_string().empty()) return false;
          if (loaded_shas != nullptr) loaded_shas->emplace_back(f->as_string(), sh->as_string());
        }
      }
      return true;
    };
    // Request mode is part of the index file name, cache key and manifest: the
    // original and explicit fp16 entries are independent even when a cache root
    // is shared.
    const std::string index_path = wemm_ane_index_path(cache_dir_option, model_real, quant_mode,
                                                       source_dtype, cache_spec.requested_quant);
    std::string index_text;
    if (read_text_file(index_path, &index_text)) {
      try {
        const Json index = Json::parse(index_text);
        auto str_is = [&](const char *key, const std::string &expected) {
          const Json *v = index.find(key);
          return v != nullptr && v->is_string() && v->as_string() == expected;
        };
        auto int_is = [&](const char *key, long long expected) {
          const Json *v = index.find(key);
          return v != nullptr && v->is_number() && static_cast<long long>(v->as_number()) == expected;
        };
        const Json *sha_field = index.find("weights_sha256");
        const Json *key_field = index.find("cache_key");
        const long long expected_activation_kernels =
            static_cast<long long>(unique_activation_inputs(specs).size());
        const bool w8a8_index_ok =
            cache_spec.mode != AneQuantMode::kW8A8 ||
            (str_is("activation_calibration", cache_spec.activation_calibration_id) &&
             str_is("activation_precision", cache_spec.activation_precision) &&
             str_is("weight_quantization", cache_spec.weight_quantization) &&
             str_is("weight_storage", cache_spec.weight_storage) &&
             str_is("activation_scale_mode", ane_w8a8::kActivationScaleMode) &&
             str_is("activation_scale_folding", ane_w8a8::kActivationScaleFolding) &&
             int_is("activation_scale_channels_total",
                    static_cast<long long>(total_activation_scale_channels(specs))) &&
             int_is("activation_quant_kernel_count", expected_activation_kernels) &&
             int_is("ane_model_count", static_cast<long long>(specs.size()) + expected_activation_kernels));
        if (str_is("format_version", cache_spec.format_version) &&
            str_is("profile", cache_spec.manifest_profile) &&
            str_is("requested_quant", cache_spec.requested_quant) &&
            str_is("source_dtype", source_dtype) &&
            str_is("model_dir", model_real) && str_is("config_sha256", config_sha) &&
            int_is("bucket_tokens", kWemmShortBucketTokens) &&
            int_is("weights_bytes", static_cast<long long>(weights_bytes)) &&
            int_is("weights_mtime_sec", weights_mtime_sec()) &&
            int_is("weights_mtime_nsec", weights_mtime_nsec()) && sha_field != nullptr && sha_field->is_string() &&
            key_field != nullptr && key_field->is_string() && !key_field->as_string().empty() &&
            int_is("kernel_count", static_cast<long long>(specs.size())) && w8a8_index_ok &&
            source_files_match(index, false, nullptr)) {
          const std::string key = key_field->as_string();
          const std::string recorded_sha = sha_field->as_string();
          const std::string dir = cache_root + "/" + key;
          std::string manifest_text;
          if (read_text_file(dir + "/manifest.json", &manifest_text)) {
            const Json manifest = Json::parse(manifest_text);
            std::vector<std::pair<std::string, std::string>> loaded_shas;
            if (manifest_matches(manifest, key, config_sha, recorded_sha, weights_bytes,
                                 weights_mtime_sec(), weights_mtime_nsec(), dir, specs, cache_spec, source_dtype) &&
                source_files_match(manifest, true, &loaded_shas)) {
              cache_key = key;
              weights_sha = recorded_sha;
              source_weight_files = std::move(loaded_shas);
              cache_dir_path = dir;
              cache_hit = true;
              cache_enabled = true;
              cache_status = "hit";
            }
          }
        }
      } catch (const std::exception &) {
        // A malformed index is a cache miss; the prepared artifacts are rebuilt.
      }
    }
    cache_lookup_ms = now_ms() - lookup_start;
    if (cache_hit) return;

    // Cold path: validate/create the cache directory, then hash the full
    // read-only weights source so the cache key pins the exact input version.
    std::error_code ec;
    const std::filesystem::path root_path(cache_root);
    if (!std::filesystem::exists(root_path, ec)) {
      std::filesystem::create_directories(root_path, ec);
    }
    if (ec) {
      cache_enabled = false;
      cache_status = "disabled_unwritable";
      return;
    }
    const double hash_start = now_ms();
    if (identity_prehashed && !prehashed_weights_sha.empty()) {
      weights_sha = prehashed_weights_sha;
      source_weight_files = prehashed_weight_files;
      weights_hash_ms = 0.0;
    } else if (sharded) {
      weights_sha = wemm_safetensors_weights_sha256(model_dir, weights_layout, &source_weight_files);
      weights_hash_ms = now_ms() - hash_start;
    } else {
      weights_sha = sha256_file(weights_path);
      weights_hash_ms = now_ms() - hash_start;
    }
    cache_key = wemm_ane_cache_key(cache_spec, config_sha, weights_sha, kWemmShortBucketTokens, source_dtype);
    cache_dir_path = cache_root + "/" + cache_key;
    std::filesystem::create_directories(cache_dir_path, ec);
    if (ec) {
      cache_enabled = false;
      cache_status = "disabled_unwritable";
      return;
    }
    cache_enabled = true;
    cache_hit = false;
    cache_status = "miss";
  }

  void write_cache_metadata(const std::vector<KernelSpec> &specs) {
    if (!cache_enabled || cache_hit) return;
    Json manifest = Json::object();
    manifest.set("format_version", Json(cache_spec.format_version));
    manifest.set("profile", Json(cache_spec.manifest_profile));
    manifest.set("requested_quant", Json(cache_spec.requested_quant));
    manifest.set("source_dtype", Json(source_dtype.empty() ? kWemmSourceDtype : source_dtype));
    manifest.set("effective_profile", Json(quant_policy.effective_profile));
    manifest.set("weight_conversion", Json(quant_policy.weight_conversion));
    manifest.set("weight_precision", Json(cache_spec.weight_precision));
    manifest.set("activation_precision", Json(cache_spec.activation_precision));
    manifest.set("weight_quantization", Json(cache_spec.weight_quantization));
    manifest.set("weight_storage", Json(cache_spec.weight_storage));
    if (cache_spec.mode == AneQuantMode::kW8A8) {
      const std::vector<int> activation_inputs = unique_activation_inputs(specs);
      manifest.set("weight_quantization", Json(cache_spec.weight_quantization));
      manifest.set("activation_calibration", Json(cache_spec.activation_calibration_id));
      manifest.set("activation_quant_kernel_count", Json(static_cast<long long>(activation_inputs.size())));
      manifest.set("ane_model_count", Json(static_cast<long long>(specs.size() + activation_inputs.size())));
      manifest.set("activation_scale_mode", Json(ane_w8a8::kActivationScaleMode));
      manifest.set("activation_scale_folding", Json(ane_w8a8::kActivationScaleFolding));
      manifest.set("activation_scale_channels_total",
                   Json(static_cast<long long>(total_activation_scale_channels(specs))));
      manifest.set("activation_kernels", w8a8_activation_kernels_json(activation_inputs));
    }
    manifest.set("bucket_tokens", Json(kWemmShortBucketTokens));
    manifest.set("cache_key", Json(cache_key));
    manifest.set("config_sha256", Json(config_sha));
    manifest.set("weights_sha256", Json(weights_sha));
    manifest.set("weights_bytes", Json(static_cast<long long>(weights_bytes)));
    manifest.set("weights_mtime_sec", Json(weights_mtime_sec()));
    manifest.set("weights_mtime_nsec", Json(weights_mtime_nsec()));
    if (!source_file_stats.empty()) {
      Json sf_arr = Json::array();
      for (std::size_t i = 0; i < source_file_stats.size(); ++i) {
        Json item = Json::object();
        item.set("file", Json(source_file_stats[i].rel_path));
        item.set("bytes", Json(static_cast<long long>(source_file_stats[i].bytes)));
        item.set("mtime_sec", Json(source_file_stats[i].mtime_sec()));
        item.set("mtime_nsec", Json(source_file_stats[i].mtime_nsec()));
        if (i < source_weight_files.size() && source_weight_files[i].first == source_file_stats[i].rel_path) {
          item.set("sha256", Json(source_weight_files[i].second));
        }
        sf_arr.push(std::move(item));
      }
      manifest.set("source_files", std::move(sf_arr));
    }
    manifest.set("layers", Json(prepare.layers));
    manifest.set("gdn_layers", Json(prepare.gdn_layers));
    manifest.set("full_attention_layers", Json(prepare.full_attention_layers));
    manifest.set("kernel_count", Json(prepare.kernel_count));
    if (source != nullptr && source->is_mlx_affine() && source->plan() != nullptr) {
      const WemmMlxQuantizationPlan &plan = *source->plan();
      Json quantization = Json::object();
      quantization.set("format", Json(source->uses_nvfp4() ? "mlx-nvfp4"
                                            : (source->uses_mxfp() ? "mlx-mxfp" : "mlx-affine")));
      quantization.set("mode", Json(plan.mode));
      quantization.set("source_dtype", Json(source_dtype));
      quantization.set("default_bits", Json(plan.default_bits));
      quantization.set("default_group_size", Json(plan.default_group_size));
      if (source->uses_nvfp4() || plan.default_global_scale) {
        quantization.set("default_global_scale", Json(plan.default_global_scale));
      }
      quantization.set("quantized_modules", Json(static_cast<long long>(plan.quantized_modules())));
      Json modules = Json::array();
      Json high_precision = Json::array();
      for (const WemmMlxModuleQuantization &entry : plan.modules) {
        if (!entry.quantized) {
          high_precision.push(Json(entry.module));
          continue;
        }
        Json item = Json::object();
        item.set("module", Json(entry.module));
        item.set("mode", Json(entry.mode));
        item.set("bits", Json(entry.bits));
        item.set("group_size", Json(entry.group_size));
        if (entry.mode == "nvfp4") {
          item.set("scale_encoding", Json("e4m3fn"));
          item.set("global_scale", Json(entry.global_scale));
        }
        modules.push(std::move(item));
      }
      quantization.set("modules", std::move(modules));
      quantization.set("high_precision_modules", std::move(high_precision));
      manifest.set("quantization", std::move(quantization));
    }
    if (source != nullptr && source->is_gguf() && gguf_weights != nullptr) {
      manifest.set("source_kind", Json("gguf"));
      manifest.set("gguf_source", wemm_gguf_manifest_details(*gguf_weights));
    }
    Json kernels_json = Json::array();
    for (const KernelSpec &spec : specs) {
      Json entry = Json::object();
      entry.set("tag", Json(spec.tag));
      entry.set("input_features", Json(spec.input_features));
      entry.set("output_features", Json(spec.output_features));
      const std::size_t cached_bytes =
          wemm_ane_cached_weight_bytes(quant_mode, spec.input_features, spec.output_features);
      const std::size_t fp16_bytes = static_cast<std::size_t>(spec.input_features) *
                                     static_cast<std::size_t>(spec.output_features) * sizeof(std::uint16_t);
      entry.set("bytes", Json(static_cast<long long>(cached_bytes)));
      entry.set("cached_weight_bytes", Json(static_cast<long long>(cached_bytes)));
      entry.set("fp16_equivalent_bytes", Json(static_cast<long long>(fp16_bytes)));
      entry.set("weight_precision", Json(cache_spec.weight_precision));
      if (cache_spec.mode == AneQuantMode::kW8A8) {
        const ane_w8a8::CalibrationEntry *calibration =
            find_w8a8_calibration(spec.tag, spec.input_features, spec.output_features);
        if (calibration == nullptr) {
          throw std::runtime_error("W8A8 calibration missing while writing manifest for kernel '" +
                                   spec.tag + "'");
        }
        entry.set("activation_precision", Json(cache_spec.activation_precision));
        entry.set("activation_scale_count", Json(calibration->input_features));
        entry.set("activation_scale_hash_fnv1a64", Json(hex64_string(calibration->scale_hash_fnv1a64)));
        entry.set("activation_zero_point", Json(0));
        entry.set("activation_kernel", Json(shared_activation_kernel_tag(spec.input_features)));
        entry.set("private_models", Json(1));
      }
      kernels_json.push(std::move(entry));
    }
    manifest.set("kernels", std::move(kernels_json));
    manifest.set("cached_weight_bytes", Json(static_cast<long long>(prepare.cached_weight_bytes)));
    manifest.set("fp16_equivalent_weight_bytes", Json(static_cast<long long>(prepare.fp16_equivalent_weight_bytes)));
    manifest.set("weight_blob_reduction_ratio", Json(prepare.weight_blob_reduction_ratio));
    const std::string manifest_text = manifest.dump(2);
    if (!write_bytes_atomic(cache_dir_path + "/manifest.json", manifest_text.data(), manifest_text.size())) {
      cache_enabled = false;
      cache_status = "write_manifest_failed";
      return;
    }
    Json index = Json::object();
    index.set("format_version", Json(cache_spec.format_version));
    index.set("profile", Json(cache_spec.manifest_profile));
    index.set("requested_quant", Json(cache_spec.requested_quant));
    index.set("source_dtype", Json(source_dtype.empty() ? kWemmSourceDtype : source_dtype));
    index.set("weight_precision", Json(cache_spec.weight_precision));
    index.set("activation_precision", Json(cache_spec.activation_precision));
    if (cache_spec.mode == AneQuantMode::kW8A8) {
      const std::vector<int> activation_inputs = unique_activation_inputs(specs);
      index.set("weight_quantization", Json(cache_spec.weight_quantization));
      index.set("weight_storage", Json(cache_spec.weight_storage));
      index.set("activation_calibration", Json(cache_spec.activation_calibration_id));
      index.set("activation_quant_kernel_count", Json(static_cast<long long>(activation_inputs.size())));
      index.set("ane_model_count", Json(static_cast<long long>(specs.size() + activation_inputs.size())));
      index.set("activation_scale_mode", Json(ane_w8a8::kActivationScaleMode));
      index.set("activation_scale_folding", Json(ane_w8a8::kActivationScaleFolding));
      index.set("activation_scale_channels_total",
                Json(static_cast<long long>(total_activation_scale_channels(specs))));
      index.set("activation_kernels", w8a8_activation_kernels_json(activation_inputs));
    }
    index.set("bucket_tokens", Json(kWemmShortBucketTokens));
    index.set("model_dir", Json(model_real));
    index.set("config_sha256", Json(config_sha));
    index.set("weights_sha256", Json(weights_sha));
    index.set("weights_bytes", Json(static_cast<long long>(weights_bytes)));
    index.set("weights_mtime_sec", Json(weights_mtime_sec()));
    index.set("weights_mtime_nsec", Json(weights_mtime_nsec()));
    if (!source_file_stats.empty()) {
      Json sf_arr = Json::array();
      for (const SourceFileStat &st_entry : source_file_stats) {
        Json item = Json::object();
        item.set("file", Json(st_entry.rel_path));
        item.set("bytes", Json(static_cast<long long>(st_entry.bytes)));
        item.set("mtime_sec", Json(st_entry.mtime_sec()));
        item.set("mtime_nsec", Json(st_entry.mtime_nsec()));
        sf_arr.push(std::move(item));
      }
      index.set("source_files", std::move(sf_arr));
    }
    index.set("cache_key", Json(cache_key));
    index.set("kernel_count", Json(prepare.kernel_count));
    if (source != nullptr && source->is_gguf()) index.set("source_kind", Json("gguf"));
    const std::string index_text = index.dump(2);
    const std::string index_path = wemm_ane_index_path(cache_dir_option, model_real, quant_mode,
                                                       source_dtype, cache_spec.requested_quant);
    if (!write_bytes_atomic(index_path, index_text.data(), index_text.size())) {
      cache_enabled = false;
      cache_status = "write_index_failed";
      return;
    }
    cache_status = "miss_prepared";
  }

  void make_rope_tables(int start_position, int length, std::vector<float> &cos_table,
                        std::vector<float> &sin_table) const {
    const int half = rotary_dim / 2;
    std::vector<float> inv_freq(static_cast<std::size_t>(half));
    for (int i = 0; i < half; ++i) {
      const double exponent = static_cast<double>(2 * i) / static_cast<double>(rotary_dim);
      inv_freq[static_cast<std::size_t>(i)] =
          static_cast<float>(1.0 / std::pow(static_cast<double>(rope_theta), exponent));
    }
    cos_table.resize(static_cast<std::size_t>(length) * rotary_dim);
    sin_table.resize(static_cast<std::size_t>(length) * rotary_dim);
    for (int t = 0; t < length; ++t) {
      const int position = start_position + t;
      for (int i = 0; i < half; ++i) {
        const float freq = static_cast<float>(position) * inv_freq[static_cast<std::size_t>(i)];
        const float c = std::cos(freq);
        const float s = std::sin(freq);
        cos_table[static_cast<std::size_t>(t) * rotary_dim + i] = c;
        cos_table[static_cast<std::size_t>(t) * rotary_dim + half + i] = c;
        sin_table[static_cast<std::size_t>(t) * rotary_dim + i] = s;
        sin_table[static_cast<std::size_t>(t) * rotary_dim + half + i] = s;
      }
    }
  }

  void register_kernel(int index, std::unique_ptr<ane_private::LinearKernel> kernel, int input_features,
                       int output_features, const std::string &tag) {
    const ane_private::KernelTimings &timing = kernel->timings();
    WemmKernelStat stat;
    stat.tag = tag;
    stat.input_features = input_features;
    stat.output_features = output_features;
    stat.spatial_length = kWemmShortBucketTokens;
    stat.compile_ms = timing.compile_ms;
    stat.load_ms = timing.load_ms;
    stat.weight_precision = kernel->weight_precision();
    stat.activation_precision = kernel->activation_precision();
    stat.private_models = 1;
    if (quant_mode == AneQuantMode::kW8A8) {
      const ane_w8a8::CalibrationEntry *calibration =
          find_w8a8_calibration(tag, input_features, output_features);
      if (calibration != nullptr) {
        stat.activation_channels = calibration->input_features;
        stat.activation_scale_hash = hex64_string(calibration->scale_hash_fnv1a64);
      }
      stat.activation_kernel = shared_activation_kernel_tag(input_features);
    }
    stat.cached_weight_bytes = kernel->cached_weight_bytes();
    stat.fp16_equivalent_weight_bytes = kernel->fp16_equivalent_weight_bytes();
    prepare.kernels.push_back(stat);
    prepare.ane_compile_ms += timing.compile_ms;
    prepare.ane_load_ms += timing.load_ms;
    kernels[static_cast<std::size_t>(index)] = std::move(kernel);
  }

  ane_private::SharedActivationKernel *ensure_shared_activation_kernel(int input_features) {
    for (auto &existing : shared_activation_kernels) {
      if (existing->input_features() == input_features) return existing.get();
    }
    const std::string kernel_tag = shared_activation_kernel_tag(input_features);
    auto shared = std::make_unique<ane_private::SharedActivationKernel>();
    shared->load(input_features, kWemmShortBucketTokens, kernel_tag);
    WemmKernelStat stat;
    stat.tag = kernel_tag;
    stat.input_features = input_features;
    stat.output_features = input_features;
    stat.spatial_length = kWemmShortBucketTokens;
    stat.compile_ms = shared->timings().compile_ms;
    stat.load_ms = shared->timings().load_ms;
    stat.weight_precision = "none-weightless";
    stat.activation_precision = ane_w8a8::kActivationPrecision;
    stat.private_models = 1;
    prepare.activation_kernels.push_back(stat);
    prepare.activation_quant_kernel_count += 1;
    prepare.ane_compile_ms += shared->timings().compile_ms;
    prepare.ane_load_ms += shared->timings().load_ms;
    ane_private::SharedActivationKernel *result = shared.get();
    shared_activation_kernels.push_back(std::move(shared));
    return result;
  }

  void load_kernel_fp16(int index, std::vector<std::uint16_t> &bits, int input_features,
                        int output_features, const std::string &tag) {
    auto kernel = std::make_unique<ane_private::LinearKernel>();
    kernel->load_fp16(bits, input_features, output_features, kWemmShortBucketTokens, tag);
    register_kernel(index, std::move(kernel), input_features, output_features, tag);
    std::vector<std::uint16_t>().swap(bits);
  }

  void load_kernel_w8a16(int index, const ane_w8a16::QuantizedWeight &weight, int input_features,
                         int output_features, const std::string &tag) {
    auto kernel = std::make_unique<ane_private::LinearKernel>();
    kernel->load_w8a16(weight, kWemmShortBucketTokens, tag);
    register_kernel(index, std::move(kernel), input_features, output_features, tag);
  }

  std::vector<std::uint16_t> w8a8_calibration_scales(const ane_w8a8::CalibrationEntry &entry) const {
    const std::uint16_t *values = ane_w8a8::calibration_scales(entry);
    return std::vector<std::uint16_t>(values, values + entry.input_features);
  }

  void load_kernel_w8a8(int index, const ane_w8a16::QuantizedWeight &effective_weight,
                        const std::vector<std::uint16_t> &activation_scales_fp16,
                        const ane_private::SharedActivationKernel *shared_activation,
                        int input_features, int output_features, const std::string &tag) {
    auto kernel = std::make_unique<ane_private::LinearKernel>();
    kernel->load_w8a8(effective_weight, activation_scales_fp16, shared_activation,
                      kWemmShortBucketTokens, tag);
    register_kernel(index, std::move(kernel), input_features, output_features, tag);
  }

  void load_kernel_w4a16(int index, const ane_w4a16::GroupedWeight &weight, int input_features,
                         int output_features, const std::string &tag) {
    auto kernel = std::make_unique<ane_private::LinearKernel>();
    kernel->load_w4a16(weight, kWemmShortBucketTokens, tag);
    register_kernel(index, std::move(kernel), input_features, output_features, tag);
  }

  // Loads one ANE projection. sources lists the read-only safetensors weight
  // matrices concatenated row-wise into the fused [out_rows, in_cols] weight.
  void load_linear(int index, const std::string &tag, int in_cols, int out_rows,
                   const std::vector<std::pair<std::string, int>> &sources) {
    const std::size_t elements = static_cast<std::size_t>(in_cols) * out_rows;
    const std::string blob_path = cache_dir_path + "/" + tag + cache_spec.blob_extension;
    if (cache_enabled && cache_hit) {
      const double read_start = now_ms();
      if (quant_mode == AneQuantMode::kW8A8) {
        const ane_w8a8::CalibrationEntry *calibration =
            find_w8a8_calibration(tag, in_cols, out_rows);
        if (calibration == nullptr) {
          throw std::runtime_error("W8A8 activation calibration missing for kernel '" + tag + "'");
        }
        const std::vector<std::uint16_t> activation_scales = w8a8_calibration_scales(*calibration);
        std::vector<std::uint8_t> bytes;
        const std::size_t expected = wemm_ane_cached_weight_bytes(quant_mode, in_cols, out_rows);
        if (read_bytes_file(blob_path, expected, &bytes)) {
          ane_w8a16::QuantizedWeight effective_weight;
          std::string decode_error;
          if (ane_w8a8::decode_cache_blob(bytes, activation_scales, &effective_weight, &decode_error) &&
              effective_weight.input_features == in_cols && effective_weight.output_features == out_rows) {
            cache_read_ms += now_ms() - read_start;
            const ane_private::SharedActivationKernel *shared_activation =
                ensure_shared_activation_kernel(in_cols);
            load_kernel_w8a8(index, effective_weight, activation_scales, shared_activation, in_cols,
                             out_rows, tag);
            return;
          }
        }
      } else if (quant_mode == AneQuantMode::kW8A16) {
        std::vector<std::uint8_t> bytes;
        const std::size_t expected = wemm_ane_cached_weight_bytes(quant_mode, in_cols, out_rows);
        if (read_bytes_file(blob_path, expected, &bytes)) {
          ane_w8a16::QuantizedWeight weight;
          std::string decode_error;
          if (ane_w8a16::decode_cache_blob(bytes, &weight, &decode_error) &&
              weight.input_features == in_cols && weight.output_features == out_rows) {
            cache_read_ms += now_ms() - read_start;
            load_kernel_w8a16(index, weight, in_cols, out_rows, tag);
            return;
          }
        }
      } else if (quant_mode == AneQuantMode::kW4A16) {
        std::vector<std::uint8_t> bytes;
        const std::size_t expected = wemm_ane_cached_weight_bytes(quant_mode, in_cols, out_rows);
        if (read_bytes_file(blob_path, expected, &bytes)) {
          ane_w4a16::GroupedWeight weight;
          std::string decode_error;
          if (ane_w4a16::decode_cache_blob(bytes, &weight, &decode_error) &&
              weight.input_features == in_cols && weight.output_features == out_rows &&
              weight.group_size == in_cols) {
            cache_read_ms += now_ms() - read_start;
            load_kernel_w4a16(index, weight, in_cols, out_rows, tag);
            return;
          }
        }
      } else {
        std::vector<std::uint16_t> bits;
        if (read_fp16_file(blob_path, elements, &bits)) {
          cache_read_ms += now_ms() - read_start;
          load_kernel_fp16(index, bits, in_cols, out_rows, tag);
          return;
        }
      }
      // A blob that passed manifest validation failed to read: rebuild this
      // kernel from source and leave the cache invalid for the next launch.
      std::remove((cache_dir_path + "/manifest.json").c_str());
      cache_hit = false;
      cache_enabled = false;
      cache_status = "hit_read_failed_cold_fallback";
    }
    std::vector<float> fused;
    fused.reserve(elements);
    for (const auto &source : sources) {
      std::vector<float> matrix = read_2d(*this->source, source.first, source.second, in_cols);
      if (sources.size() == 1) {
        fused = std::move(matrix);
      } else {
        append_matrix(fused, matrix);
      }
    }
    if (fused.size() != elements) {
      throw std::runtime_error("fused weight '" + tag + "' has unexpected element count");
    }
    if (quant_mode == AneQuantMode::kW4A16) {
      ane_w4a16::GroupedWeight quantized;
      try {
        quantized = ane_w4a16::quantize_group_symmetric(fused, in_cols, out_rows, in_cols);
      } catch (const std::invalid_argument &error) {
        throw std::runtime_error("W4A16 quantization failed for '" + tag + "': " + error.what());
      }
      std::vector<float>().swap(fused);
      const std::vector<std::uint8_t> blob = ane_w4a16::encode_cache_blob(quantized);
      if (cache_enabled) {
        const double write_start = now_ms();
        const bool ok = write_bytes_atomic(blob_path, blob.data(), blob.size());
        cache_write_ms += now_ms() - write_start;
        if (!ok) {
          cache_enabled = false;
          cache_status = "write_failed_disabled";
        }
      }
      load_kernel_w4a16(index, quantized, in_cols, out_rows, tag);
      return;
    }
    if (quant_mode == AneQuantMode::kW8A16) {
      ane_w8a16::QuantizedWeight quantized;
      try {
        quantized = ane_w8a16::quantize_per_output_channel(fused, in_cols, out_rows);
      } catch (const std::invalid_argument &error) {
        throw std::runtime_error("W8A16 quantization failed for '" + tag + "': " + error.what());
      }
      std::vector<float>().swap(fused);
      const std::vector<std::uint8_t> blob = ane_w8a16::encode_cache_blob(quantized);
      if (cache_enabled) {
        const double write_start = now_ms();
        const bool ok = write_bytes_atomic(blob_path, blob.data(), blob.size());
        cache_write_ms += now_ms() - write_start;
        if (!ok) {
          cache_enabled = false;
          cache_status = "write_failed_disabled";
        }
      }
      load_kernel_w8a16(index, quantized, in_cols, out_rows, tag);
      return;
    }
    if (quant_mode == AneQuantMode::kW8A8) {
      const ane_w8a8::CalibrationEntry *calibration =
          find_w8a8_calibration(tag, in_cols, out_rows);
      if (calibration == nullptr) {
        throw std::runtime_error("W8A8 activation calibration missing for kernel '" + tag + "'");
      }
      const std::vector<std::uint16_t> activation_scales = w8a8_calibration_scales(*calibration);
      std::string activation_error;
      if (!ane_w8a8::valid_channel_activation_scales(activation_scales, in_cols, &activation_error)) {
        throw std::runtime_error("W8A8 activation calibration invalid for '" + tag + "': " + activation_error);
      }
      ane_w8a16::QuantizedWeight quantized;
      try {
        // W8A8 keeps the same per-output-channel int8 weight quantization as
        // W8A16. Per-input-channel calibrated activation scales are applied on
        // the host around the shared unit-scale ANE int8 qdq kernel (pre-scale
        // by 1/scale_j, fp16 post-dequant by scale_j before conv), avoiding
        // column-scaled weight quantization error.
        quantized = ane_w8a16::quantize_per_output_channel(fused, in_cols, out_rows);
      } catch (const std::invalid_argument &error) {
        throw std::runtime_error("W8A8 weight preparation failed for '" + tag + "': " + error.what());
      }
      std::vector<float>().swap(fused);
      const std::vector<std::uint8_t> blob = ane_w8a8::encode_cache_blob(quantized, activation_scales);
      if (cache_enabled) {
        const double write_start = now_ms();
        const bool ok = write_bytes_atomic(blob_path, blob.data(), blob.size());
        cache_write_ms += now_ms() - write_start;
        if (!ok) {
          cache_enabled = false;
          cache_status = "write_failed_disabled";
        }
      }
      const ane_private::SharedActivationKernel *shared_activation =
          ensure_shared_activation_kernel(in_cols);
      load_kernel_w8a8(index, quantized, activation_scales, shared_activation, in_cols, out_rows, tag);
      return;
    }
    std::vector<std::uint16_t> bits = ane_private::encode_fp16_weights(fused);
    std::vector<float>().swap(fused);
    if (cache_enabled) {
      const double write_start = now_ms();
      const bool ok = write_bytes_atomic(blob_path, bits.data(), bits.size() * sizeof(std::uint16_t));
      cache_write_ms += now_ms() - write_start;
      if (!ok) {
        cache_enabled = false;
        cache_status = "write_failed_disabled";
      }
    }
    load_kernel_fp16(index, bits, in_cols, out_rows, tag);
  }

  void load_layer_attention(int li, const std::string &prefix) {
    Layer &layer = layers[static_cast<std::size_t>(li)];
    layer.type = config.layer_types[static_cast<std::size_t>(li)];
    layer.input_layernorm = read_1d(*source, prefix + "input_layernorm.weight", H);
    layer.post_attention_layernorm = read_1d(*source, prefix + "post_attention_layernorm.weight", H);
    const std::size_t base = static_cast<std::size_t>(li) * 4;
    const int q_out = q_heads * attn_head_dim * 2;
    const int kv_out = kv_heads * attn_head_dim;
    if (layer.type == "linear_attention") {
      const std::string attn = prefix + "linear_attn.";
      const std::vector<std::int64_t> conv_shape = tensor_shape(*source, attn + "conv1d.weight");
      if (conv_shape.size() != 3 || conv_shape[0] != conv_dim || conv_shape[1] != 1 ||
          conv_shape[2] != config.linear_conv_kernel_dim) {
        throw std::runtime_error("tensor '" + attn + "conv1d.weight' has unexpected shape");
      }
      layer.conv1d = read_fp32(*source, attn + "conv1d.weight");
      layer.a_log = read_1d(*source, attn + "A_log", gdn_heads);
      layer.dt_bias = read_1d(*source, attn + "dt_bias", gdn_heads);
      layer.gdn_norm = read_1d(*source, attn + "norm.weight", value_head_dim);

      // Fuse the four same-input GDN projections into one ANE kernel:
      // [qkv(6144), z(2048), b(16), a(16)] = 1024 -> 8224.
      load_linear(static_cast<int>(base + 0), kernel_tag(li, "gdn_in_proj"), H,
                  conv_dim + value_dim + 2 * gdn_heads,
                  {{attn + "in_proj_qkv.weight", conv_dim},
                   {attn + "in_proj_z.weight", value_dim},
                   {attn + "in_proj_b.weight", gdn_heads},
                   {attn + "in_proj_a.weight", gdn_heads}});
      load_linear(static_cast<int>(base + 1), kernel_tag(li, "gdn_out_proj"), value_dim, H,
                  {{attn + "out_proj.weight", H}});
    } else {
      const std::string attn = prefix + "self_attn.";
      layer.q_norm = read_1d(*source, attn + "q_norm.weight", attn_head_dim);
      layer.k_norm = read_1d(*source, attn + "k_norm.weight", attn_head_dim);

      // Fuse q/k/v projections sharing the same normalized input:
      // [q(4096), k(512), v(512)] = 1024 -> 5120.
      load_linear(static_cast<int>(base + 0), kernel_tag(li, "attn_qkv_proj"), H,
                  q_out + 2 * kv_out,
                  {{attn + "q_proj.weight", q_out},
                   {attn + "k_proj.weight", kv_out},
                   {attn + "v_proj.weight", kv_out}});
      load_linear(static_cast<int>(base + 1), kernel_tag(li, "attn_o_proj"), q_stride, H,
                  {{attn + "o_proj.weight", H}});
    }

    // MLP gate/up share the post_attention_layernorm input; fuse into one kernel.
    load_linear(static_cast<int>(base + 2), kernel_tag(li, "mlp_gate_up"), H, 2 * I,
                {{prefix + "mlp.gate_proj.weight", I}, {prefix + "mlp.up_proj.weight", I}});
    if (cpu_mlp_down[static_cast<std::size_t>(li)]) {
      layer.mlp_down_cpu = read_2d(*source, prefix + "mlp.down_proj.weight", H, I);
    } else {
      load_linear(static_cast<int>(base + 3), kernel_tag(li, "mlp_down"), I, H,
                  {{prefix + "mlp.down_proj.weight", H}});
    }
  }
};

WemmAneModel::WemmAneModel(const std::string &model_dir, const std::string &cache_dir,
                           AneQuantMode quant, const AneQuantPolicy *resolved_policy,
                           const WemmSourceIdentity *source_identity)
    : impl_(std::make_unique<Impl>()) {
  Impl &s = *impl_;
  const double total_start = now_ms();
  s.model_dir = model_dir;
  s.cache_dir_option = cache_dir;
  if (!ane_quant_supported_for_backend(AneQuantBackend::kWemmAnE, quant)) {
    throw std::runtime_error(std::string("option '--ane-quant ") + ane_quant_mode_name(quant) +
                             "' is not supported by the WeMM ANE backend; implemented modes for WeMM are '" +
                             ane_quant_backend_implemented_values(AneQuantBackend::kWemmAnE) +
                             "'");
  }
  s.quant_mode = quant;
  s.quant_policy = resolved_policy != nullptr ? *resolved_policy
                                              : ane_quant_policy(AneQuantBackend::kWemmAnE, quant);
  // T53d: auto executes the resolved actual mode while requested_quant=auto
  // remains part of the cache spec, index filename, manifest and IndexSignature.
  s.cache_spec = wemm_ane_cache_spec(quant, s.quant_policy.requested_quant);
  s.requested_quant = s.quant_policy.requested_quant;
  s.prepare.requested_quant = s.quant_policy.requested_quant;
  s.prepare.effective_profile = s.quant_policy.effective_profile;
  s.prepare.weight_conversion = s.quant_policy.weight_conversion;
  s.prepare.weight_precision = s.quant_policy.weight_precision;
  s.prepare.activation_precision = s.quant_policy.activation_precision;
  s.prepare.weight_quantization = s.quant_policy.weight_quantization;
  s.prepare.weight_storage = s.quant_policy.weight_storage;
  if (quant == AneQuantMode::kW8A8) {
    s.prepare.activation_calibration = ane_w8a8::kWemmCalibrationId;
  }
  if (source_identity != nullptr && source_identity->prehashed) {
    s.identity_prehashed = true;
    s.prehashed_config_sha = source_identity->config_sha256;
    s.prehashed_weights_sha = source_identity->weights_sha256;
    s.prehashed_weight_files = source_identity->weight_files;
    s.prehashed_weights_hash_ms = source_identity->weights_hash_ms;
  }
  // T26: a regular file argument is a self-contained WeMM GGUF text pack
  // (qwen35 language file); directories keep the safetensors/MLX path.
  const bool gguf_source = wemm_gguf_path_is_file(model_dir);
  if (gguf_source) {
    s.gguf_weights = std::make_unique<gguf::MappedModel>();
    std::string gguf_error;
    if (!gguf::read_model(model_dir, s.gguf_weights.get(), &gguf_error)) {
      throw std::runtime_error("WeMM GGUF text pack rejected: " + gguf_error);
    }
    if (!wemm_gguf_parse_config(s.gguf_weights->metadata(), &s.config, &gguf_error)) {
      throw std::runtime_error("WeMM GGUF text pack rejected: " + gguf_error);
    }
  } else {
    s.config = load_wemm_config(model_dir);
  }
  s.configure_dimensions();
  s.prepare.layers = s.config.num_hidden_layers;
  s.prepare.gdn_layers = s.config.linear_layers();
  s.prepare.full_attention_layers = s.config.full_attention_layers();
  s.cpu_mlp_down = compute_cpu_mlp_down_mask(s.config, quant);
  const std::vector<KernelSpec> specs = expected_kernel_specs(s.config, s.cpu_mlp_down);
  if (quant == AneQuantMode::kW8A8) {
    std::string calibration_error;
    if (!w8a8_calibration_matches_layout(specs, &calibration_error)) {
      throw std::runtime_error("explicit --ane-quant w8a8 rejected: embedded activation calibration '" +
                               std::string(ane_w8a8::kWemmCalibrationId) +
                               "' does not match this model's projection layout (" + calibration_error + ")");
    }
  }
  for (const KernelSpec &spec : specs) {
    s.prepare.cached_weight_bytes +=
        wemm_ane_cached_weight_bytes(quant, spec.input_features, spec.output_features);
    s.prepare.fp16_equivalent_weight_bytes +=
        static_cast<std::size_t>(spec.input_features) * static_cast<std::size_t>(spec.output_features) *
        sizeof(std::uint16_t);
  }
  s.prepare.weight_blob_reduction_ratio =
      s.prepare.fp16_equivalent_weight_bytes == 0
          ? 0.0
          : 1.0 - static_cast<double>(s.prepare.cached_weight_bytes) /
                      static_cast<double>(s.prepare.fp16_equivalent_weight_bytes);

  // T27/T26: open the read-only source and resolve its logical weight view before
  // any cache lookup so cache keys can be isolated by the actual source_dtype.
  if (gguf_source) {
    std::string source_error;
    s.source = WemmWeightSource::open_gguf(*s.gguf_weights, &source_error);
    if (!s.source) throw std::runtime_error("WeMM GGUF weight source rejected: " + source_error);
    s.source_dtype = s.source->source_dtype();
    std::string inventory_error;
    if (!s.source->validate_gguf_inventory(s.config, &inventory_error)) {
      throw std::runtime_error("WeMM GGUF text pack rejected: " + inventory_error);
    }
  } else {
    std::string layout_error;
    if (!resolve_safetensors_layout(model_dir, &s.weights_layout, &layout_error)) {
      throw std::runtime_error("WeMM weights layout rejected: " + layout_error);
    }
    s.weights = SafetensorsFile::open_model_dir_readonly(model_dir);
    std::string source_error;
    s.source = WemmWeightSource::open(model_dir, s.weights, &source_error);
    if (!s.source) throw std::runtime_error("WeMM weight source rejected: " + source_error);
    s.source_dtype = s.source->source_dtype();
    if (s.source->is_mlx_affine()) {
      std::string inventory_error;
      if (!s.source->validate_mlx_inventory(s.config, &inventory_error)) {
        throw std::runtime_error("WeMM " + s.source->family_label() + " source rejected: " + inventory_error);
      }
    }
  }
  s.lookup_cache(specs);
  if (s.identity_prehashed) s.weights_hash_ms = s.prehashed_weights_hash_ms;

  const std::vector<std::int64_t> embed_shape = tensor_shape(*s.source, s.embed_name);
  if (embed_shape.size() != 2 || embed_shape[0] != s.vocab_size || embed_shape[1] != s.H) {
    throw std::runtime_error("tensor '" + s.embed_name + "' has unexpected shape");
  }
  s.layers.resize(static_cast<std::size_t>(s.config.num_hidden_layers));
  s.kernels.resize(static_cast<std::size_t>(s.config.num_hidden_layers) * 4);
  const std::string layer_prefix = "model.language_model.layers.";
  for (int li = 0; li < s.config.num_hidden_layers; ++li) {
    const double layer_read_start = now_ms();
    s.load_layer_attention(li, layer_prefix + std::to_string(li) + ".");
    s.prepare.weight_prepare_ms += now_ms() - layer_read_start;
  }
  const double final_read_start = now_ms();
  s.final_norm = read_1d(*s.source, "model.language_model.norm.weight", s.H);
  s.prepare.weight_prepare_ms += now_ms() - final_read_start;
  // Keep timed buckets disjoint: layer wall time includes cache I/O and the
  // ANE compile/load calls made by each projection loader.
  s.prepare.weight_prepare_ms -= s.prepare.ane_compile_ms + s.prepare.ane_load_ms + s.cache_read_ms + s.cache_write_ms;
  if (s.prepare.weight_prepare_ms < 0.0) s.prepare.weight_prepare_ms = 0.0;
  s.prepare.kernel_count = static_cast<int>(s.prepare.kernels.size());
  s.prepare.ane_model_count = s.prepare.kernel_count + s.prepare.activation_quant_kernel_count;
  if (s.cache_enabled && !s.cache_hit) s.write_cache_metadata(specs);
  s.prepare.cache_enabled = s.cache_enabled;
  s.prepare.cache_hit = s.cache_hit;
  s.prepare.cache_status = s.cache_status;
  s.prepare.cache_key = s.cache_key;
  s.prepare.cache_dir = s.cache_dir_path;
  s.prepare.source_weights_sha256 = s.weights_sha;
  s.prepare.source_weight_files = s.source_weight_files;
  s.prepare.requested_quant = s.requested_quant;
  s.prepare.source_dtype = s.source_dtype;
  s.prepare.effective_profile = s.quant_policy.effective_profile;
  s.prepare.weight_conversion = s.source->is_gguf()
                                    ? (quant == AneQuantMode::kW4A16
                                           ? "gguf-per-tensor-source-dequant-to-cpu-fp32-then-ane-w4a16"
                                           : (quant == AneQuantMode::kW8A8
                                                  ? "gguf-per-tensor-source-dequant-to-cpu-fp32-then-ane-w8a8"
                                                  : (quant == AneQuantMode::kW8A16
                                                         ? "gguf-per-tensor-source-dequant-to-cpu-fp32-then-ane-w8a16"
                                                         : "gguf-per-tensor-source-dequant-to-cpu-fp32-then-ane-fp16")))
                                    : (s.source->is_mlx_affine()
                                           ? (quant == AneQuantMode::kW8A8
                                                  ? std::string(kWemmW8A8MlxWeightConversion)
                                                  : (quant == AneQuantMode::kW4A16
                                                         ? ((s.source->uses_mxfp() || s.source->uses_nvfp4()
                                                                ? s.source->source_dtype()
                                                                : std::string("mlx-affine")) +
                                                            "-dequant-to-cpu-fp32-then-ane-w4a16")
                                                         : s.source->weight_conversion(quant == AneQuantMode::kW8A16)))
                                           : s.quant_policy.weight_conversion);
  s.prepare.weight_precision = s.quant_policy.weight_precision;
  s.prepare.activation_precision = s.quant_policy.activation_precision;
  s.prepare.weight_quantization = s.quant_policy.weight_quantization;
  s.prepare.weight_storage = s.quant_policy.weight_storage;
  s.prepare.cache_lookup_ms = s.cache_lookup_ms;
  s.prepare.weights_hash_ms = s.weights_hash_ms;
  s.prepare.cache_read_ms = s.cache_read_ms;
  s.prepare.cache_write_ms = s.cache_write_ms;
  s.prepare.total_prepare_ms = now_ms() - total_start;
  if (s.identity_prehashed) s.prepare.total_prepare_ms += s.prehashed_weights_hash_ms;
}

WemmAneModel::~WemmAneModel() = default;

const WemmConfig &WemmAneModel::config() const { return impl_->config; }
const WemmPrepareStats &WemmAneModel::prepare_stats() const { return impl_->prepare; }

void WemmAneModel::forward_short(const std::vector<int> &input_ids, std::vector<float> *native_embedding,
                                 WemmRequestStats *stats, int dimension) const {
  Impl &s = *impl_;
  const int L = static_cast<int>(input_ids.size());
  if (L <= 0 || L > kWemmShortBucketTokens) {
    throw std::runtime_error("WeMM short-text forward requires 1.." +
                             std::to_string(kWemmShortBucketTokens) + " tokens");
  }
  if (L > s.max_tokens) throw std::runtime_error("input exceeds model max_tokens");
  const int requested_dimension = dimension > 0 ? dimension : s.output_dimension;
  if (requested_dimension < 1 || requested_dimension > s.output_dimension) {
    throw std::runtime_error("WeMM MRL dimension " + std::to_string(dimension) +
                             " is outside 1.." + std::to_string(s.output_dimension));
  }
  for (const int id : input_ids) {
    if (id < 0 || id >= s.vocab_size) throw std::runtime_error("token id out of vocabulary range");
  }
  if (input_ids.back() != s.embedding_token_id) {
    throw std::runtime_error("final valid token must be <embedding> (id " +
                             std::to_string(s.embedding_token_id) + ")");
  }
  if (stats != nullptr) *stats = WemmRequestStats{};
  const double request_start = now_ms();
  const int H = s.H;
  const int I = s.I;
  // T25c isolation: this short-text call owns every hidden/query/gate/MLP
  // buffer locally and starts the 18 GDN causal-conv/recurrence states and 6
  // gated full-attention layers from fresh zero state. No per-layer state is
  // stored on WemmAneModel, so batched items sharing the persistent kernels
  // cannot contaminate one another or later requests.

  double eval_before = 0.0, pack_before = 0.0, unpack_before = 0.0;
  for (const auto &kernel : s.kernels) {
    if (kernel == nullptr) continue;
    const ane_private::KernelTimings &t = kernel->timings();
    eval_before += t.eval_total_ms;
    pack_before += t.pack_total_ms;
    unpack_before += t.unpack_total_ms;
  }
  double compute_ms = 0.0;

  // Token embedding: read-only mmap row lookup on CPU, BF16 -> FP32 widening.
  const double lookup_start = now_ms();
  std::vector<float> hidden(static_cast<std::size_t>(L) * H);
  for (int t = 0; t < L; ++t) {
    std::vector<float> row;
    std::string row_error;
    if (!s.source->row_to_float32(s.embed_name, input_ids[t], &row, &row_error)) {
      throw std::runtime_error(row_error);
    }
    std::copy(row.begin(), row.end(), hidden.begin() + static_cast<std::size_t>(t) * H);
  }
  const double lookup_ms = now_ms() - lookup_start;

  std::vector<float> cos_table, sin_table;
  s.make_rope_tables(0, L, cos_table, sin_table);

  std::vector<float> normed, mixer, post_mix, post_normed, mlp_out;
  for (int li = 0; li < s.config.num_hidden_layers; ++li) {
    const Impl::Layer &layer = s.layers[static_cast<std::size_t>(li)];
    const std::size_t base = static_cast<std::size_t>(li) * 4;

    double t0 = now_ms();
    rmsnorm_rows(hidden.data(), layer.input_layernorm.data(), L, H, s.rms_eps, true, normed);
    compute_ms += now_ms() - t0;

    if (layer.type == "linear_attention") {
      std::vector<float> in_out;
      s.kernels[base + 0]->evaluate(normed.data(), L, in_out);
      t0 = now_ms();
      const int in_out_dim = s.conv_dim + s.value_dim + 2 * s.gdn_heads;
      std::vector<float> qkv(static_cast<std::size_t>(L) * s.conv_dim);
      std::vector<float> z(static_cast<std::size_t>(L) * s.value_dim);
      std::vector<float> b(static_cast<std::size_t>(L) * s.gdn_heads);
      std::vector<float> a(static_cast<std::size_t>(L) * s.gdn_heads);
      for (int t = 0; t < L; ++t) {
        const float *row = in_out.data() + static_cast<std::size_t>(t) * in_out_dim;
        std::copy(row, row + s.conv_dim, qkv.begin() + static_cast<std::size_t>(t) * s.conv_dim);
        row += s.conv_dim;
        std::copy(row, row + s.value_dim, z.begin() + static_cast<std::size_t>(t) * s.value_dim);
        row += s.value_dim;
        std::copy(row, row + s.gdn_heads, b.begin() + static_cast<std::size_t>(t) * s.gdn_heads);
        row += s.gdn_heads;
        std::copy(row, row + s.gdn_heads, a.begin() + static_cast<std::size_t>(t) * s.gdn_heads);
      }
      compute_ms += now_ms() - t0;
      t0 = now_ms();
      std::vector<float> mixed;
      causal_conv1d_silu(qkv.data(), layer.conv1d.data(), L, s.conv_dim,
                         s.config.linear_conv_kernel_dim, mixed);
      const int heads = s.gdn_heads;
      const int key_head_dim = s.key_head_dim;
      const int value_head_dim = s.value_head_dim;
      std::vector<float> q(static_cast<std::size_t>(L) * heads * key_head_dim);
      std::vector<float> k(static_cast<std::size_t>(L) * heads * key_head_dim);
      std::vector<float> v(static_cast<std::size_t>(L) * heads * value_head_dim);
      for (int t = 0; t < L; ++t) {
        const float *row = mixed.data() + static_cast<std::size_t>(t) * s.conv_dim;
        for (int h = 0; h < heads; ++h) {
          const int kh = h * s.key_heads / heads;
          std::copy(row + static_cast<std::size_t>(kh) * key_head_dim,
                    row + static_cast<std::size_t>(kh + 1) * key_head_dim,
                    q.begin() + (static_cast<std::size_t>(t) * heads + h) * key_head_dim);
          std::copy(row + s.key_dim + static_cast<std::size_t>(kh) * key_head_dim,
                    row + s.key_dim + static_cast<std::size_t>(kh + 1) * key_head_dim,
                    k.begin() + (static_cast<std::size_t>(t) * heads + h) * key_head_dim);
          std::copy(row + 2 * s.key_dim + static_cast<std::size_t>(h) * value_head_dim,
                    row + 2 * s.key_dim + static_cast<std::size_t>(h + 1) * value_head_dim,
                    v.begin() + (static_cast<std::size_t>(t) * heads + h) * value_head_dim);
        }
      }
      std::vector<float> beta(static_cast<std::size_t>(L) * heads);
      std::vector<float> g(static_cast<std::size_t>(L) * heads);
      for (int t = 0; t < L; ++t) {
        for (int h = 0; h < heads; ++h) {
          const std::size_t idx = static_cast<std::size_t>(t) * heads + h;
          beta[idx] = sigmoid(b[idx]);
          const float log_decay =
              -std::exp(layer.a_log[static_cast<std::size_t>(h)]) *
              softplus(a[idx] + layer.dt_bias[static_cast<std::size_t>(h)]);
          g[idx] = log_decay;
        }
      }
      std::vector<float> core;
      gated_delta_recurrence(q.data(), k.data(), v.data(), g.data(), beta.data(), L, heads,
                             key_head_dim, value_head_dim, core);
      const int rows = L * heads;
      std::vector<float> gated_norm;
      rmsnorm_rows(core.data(), layer.gdn_norm.data(), rows, value_head_dim, s.rms_eps, false,
                   gated_norm);
      std::vector<float> gated(gated_norm.size());
      for (std::size_t i = 0; i < gated.size(); ++i) gated[i] = gated_norm[i] * silu(z[i]);
      compute_ms += now_ms() - t0;
      s.kernels[base + 1]->evaluate(gated.data(), L, mixer);
    } else {
      std::vector<float> qkv_out;
      s.kernels[base + 0]->evaluate(normed.data(), L, qkv_out);
      t0 = now_ms();
      const int q_out = s.q_heads * s.attn_head_dim * 2;
      const int kv_out = s.kv_heads * s.attn_head_dim;
      const int qkv_out_dim = q_out + 2 * kv_out;
      std::vector<float> qg(static_cast<std::size_t>(L) * q_out);
      std::vector<float> key_raw(static_cast<std::size_t>(L) * kv_out);
      std::vector<float> value_raw(static_cast<std::size_t>(L) * kv_out);
      for (int t = 0; t < L; ++t) {
        const float *row = qkv_out.data() + static_cast<std::size_t>(t) * qkv_out_dim;
        std::copy(row, row + q_out, qg.begin() + static_cast<std::size_t>(t) * q_out);
        row += q_out;
        std::copy(row, row + kv_out, key_raw.begin() + static_cast<std::size_t>(t) * kv_out);
        row += kv_out;
        std::copy(row, row + kv_out, value_raw.begin() + static_cast<std::size_t>(t) * kv_out);
      }
      std::vector<float> query(static_cast<std::size_t>(L) * s.q_stride);
      std::vector<float> gate(static_cast<std::size_t>(L) * s.q_stride, 0.0f);
      for (int t = 0; t < L; ++t) {
        const float *row = qg.data() + static_cast<std::size_t>(t) * s.q_stride * 2;
        for (int h = 0; h < s.q_heads; ++h) {
          std::copy(row + h * s.attn_head_dim * 2,
                    row + h * s.attn_head_dim * 2 + s.attn_head_dim,
                    query.begin() + static_cast<std::size_t>(t) * s.q_stride + h * s.attn_head_dim);
          std::copy(row + h * s.attn_head_dim * 2 + s.attn_head_dim,
                    row + h * s.attn_head_dim * 2 + s.attn_head_dim * 2,
                    gate.begin() + static_cast<std::size_t>(t) * s.q_stride + h * s.attn_head_dim);
        }
      }
      std::vector<float> query_normed, key_normed;
      rmsnorm_rows(query.data(), layer.q_norm.data(), L * s.q_heads, s.attn_head_dim, s.rms_eps, true,
                   query_normed);
      rmsnorm_rows(key_raw.data(), layer.k_norm.data(), L * s.kv_heads, s.attn_head_dim, s.rms_eps,
                   true, key_normed);
      apply_partial_rope(query_normed.data(), cos_table.data(), sin_table.data(), L, s.q_heads,
                         s.attn_head_dim, s.rotary_dim);
      apply_partial_rope(key_normed.data(), cos_table.data(), sin_table.data(), L, s.kv_heads,
                         s.attn_head_dim, s.rotary_dim);
      std::vector<float> attn_out;
      const float scale = 1.0f / std::sqrt(static_cast<float>(s.attn_head_dim));
      full_attention_gated(query_normed.data(), key_normed.data(), value_raw.data(), gate.data(), L,
                           s.q_heads, s.kv_heads, s.attn_head_dim, scale, attn_out);
      compute_ms += now_ms() - t0;
      s.kernels[base + 1]->evaluate(attn_out.data(), L, mixer);
    }

    t0 = now_ms();
    post_mix.resize(hidden.size());
    for (std::size_t i = 0; i < hidden.size(); ++i) post_mix[i] = hidden[i] + mixer[i];
    rmsnorm_rows(post_mix.data(), layer.post_attention_layernorm.data(), L, H, s.rms_eps, true,
                 post_normed);
    compute_ms += now_ms() - t0;

    std::vector<float> mlp_in;
    s.kernels[base + 2]->evaluate(post_normed.data(), L, mlp_in);
    t0 = now_ms();
    std::vector<float> act(static_cast<std::size_t>(L) * I);
    for (int t = 0; t < L; ++t) {
      const float *row = mlp_in.data() + static_cast<std::size_t>(t) * 2 * I;
      float *dst = act.data() + static_cast<std::size_t>(t) * I;
      for (int j = 0; j < I; ++j) dst[j] = silu(row[j]) * row[I + j];
    }
    if (!layer.mlp_down_cpu.empty()) {
      linear_forward(act.data(), layer.mlp_down_cpu.data(), nullptr, L, I, H, mlp_out);
      compute_ms += now_ms() - t0;
    } else {
      compute_ms += now_ms() - t0;
      s.kernels[base + 3]->evaluate(act.data(), L, mlp_out);
    }
    t0 = now_ms();
    hidden = post_mix;
    for (std::size_t i = 0; i < hidden.size(); ++i) hidden[i] += mlp_out[i];
    compute_ms += now_ms() - t0;
  }

  const double final_start = now_ms();
  std::vector<float> final_normed;
  rmsnorm_rows(hidden.data(), s.final_norm.data(), L, H, s.rms_eps, true, final_normed);
  const std::vector<float> result =
      mrl_prefix_pool(final_normed.data() + static_cast<std::size_t>(L - 1) * H, H,
                      s.output_dimension, requested_dimension);
  if (static_cast<int>(result.size()) != requested_dimension || !all_finite(result)) {
    throw std::runtime_error("WeMM bf16_prefix MRL pooling returned a non-finite or wrong-sized embedding");
  }
  const double final_ms = now_ms() - final_start;
  if (native_embedding != nullptr) *native_embedding = result;

  if (stats != nullptr) {
    double eval_after = 0.0, pack_after = 0.0, unpack_after = 0.0;
    for (const auto &kernel : s.kernels) {
      if (kernel == nullptr) continue;
      const ane_private::KernelTimings &t = kernel->timings();
      eval_after += t.eval_total_ms;
      pack_after += t.pack_total_ms;
      unpack_after += t.unpack_total_ms;
    }
    stats->token_count = L;
    stats->sequence_chunks = 1;
    stats->ane_layers = s.config.num_hidden_layers;
    const int activation_evaluations =
        s.quant_mode == AneQuantMode::kW8A8 ? s.prepare.kernel_count : 0;
    stats->ane_activation_kernel_evaluations = activation_evaluations;
    stats->ane_kernel_evaluations = s.prepare.kernel_count + activation_evaluations;
    stats->embedding_lookup_ms = lookup_ms;
    stats->cpu_aux_ms = compute_ms;
    stats->ane_eval_ms = eval_after - eval_before;
    stats->ane_pack_ms = pack_after - pack_before;
    stats->ane_unpack_ms = unpack_after - unpack_before;
    stats->final_norm_pool_ms = final_ms;
    stats->forward_ms = now_ms() - request_start;
  }
}


void WemmAneModel::forward_sequence(const WemmSequenceInput &input,
                                    std::vector<float> *native_embedding,
                                    WemmRequestStats *stats, int dimension) const {
  Impl &s = *impl_;
  const int L = static_cast<int>(input.input_ids.size());
  if (L <= 0) throw std::runtime_error("WeMM sequence forward requires at least one token");
  if (L > s.max_tokens) throw std::runtime_error("input exceeds model max_tokens");
  const int requested_dimension = dimension > 0 ? dimension : s.output_dimension;
  if (requested_dimension < 1 || requested_dimension > s.output_dimension) {
    throw std::runtime_error("WeMM MRL dimension " + std::to_string(dimension) +
                             " is outside 1.." + std::to_string(s.output_dimension));
  }
  for (const int id : input.input_ids) {
    if (id < 0 || id >= s.vocab_size) throw std::runtime_error("token id out of vocabulary range");
  }
  if (input.input_ids.back() != s.embedding_token_id) {
    throw std::runtime_error("final valid token must be <embedding> (id " +
                             std::to_string(s.embedding_token_id) + ")");
  }
  const bool has_positions = !input.position_t.empty() || !input.position_h.empty() ||
                             !input.position_w.empty();
  if (has_positions && (static_cast<int>(input.position_t.size()) != L ||
                        static_cast<int>(input.position_h.size()) != L ||
                        static_cast<int>(input.position_w.size()) != L)) {
    throw std::runtime_error("3-D MRoPE position arrays must all have length L");
  }
  int image_occurrences = 0;
  if (input.image_token_id >= 0) {
    for (const int id : input.input_ids) {
      if (id == input.image_token_id) ++image_occurrences;
    }
  }
  if (image_occurrences > 0) {
    if (input.image_embeddings.size() != static_cast<std::size_t>(image_occurrences) * s.H) {
      throw std::runtime_error("image embeddings count does not match image placeholder tokens");
    }
  } else if (!input.image_embeddings.empty()) {
    throw std::runtime_error("image embeddings supplied without matching placeholder tokens");
  }
  int audio_occurrences = 0;
  if (input.audio_token_id >= 0) {
    for (const int id : input.input_ids) {
      if (id == input.audio_token_id) ++audio_occurrences;
    }
  }
  if (audio_occurrences > 0) {
    if (input.audio_embeddings.size() != static_cast<std::size_t>(audio_occurrences) * s.H) {
      throw std::runtime_error("audio embeddings count does not match audio placeholder tokens");
    }
  } else if (!input.audio_embeddings.empty()) {
    throw std::runtime_error("audio embeddings supplied without matching placeholder tokens");
  }
  int video_occurrences = 0;
  if (input.video_token_id >= 0) {
    for (const int id : input.input_ids) {
      if (id == input.video_token_id) ++video_occurrences;
    }
  }
  if (video_occurrences > 0) {
    if (input.video_embeddings.size() != static_cast<std::size_t>(video_occurrences) * s.H) {
      throw std::runtime_error("video embeddings count does not match video placeholder tokens");
    }
  } else if (!input.video_embeddings.empty()) {
    throw std::runtime_error("video embeddings supplied without matching placeholder tokens");
  }

  if (stats != nullptr) *stats = WemmRequestStats{};
  const double request_start = now_ms();
  const int H = s.H;
  const int I = s.I;

  double eval_before = 0.0, pack_before = 0.0, unpack_before = 0.0;
  for (const auto &kernel : s.kernels) {
    if (kernel == nullptr) continue;
    const ane_private::KernelTimings &t = kernel->timings();
    eval_before += t.eval_total_ms;
    pack_before += t.pack_total_ms;
    unpack_before += t.unpack_total_ms;
  }
  double compute_ms = 0.0;
  double lookup_ms = 0.0;
  int injected_images = 0;
  int injected_audio = 0;
  int injected_video = 0;

  // MRoPE inverse frequencies for the partial rotary dim (64 = head_dim*0.25).
  const int half = s.rotary_dim / 2;
  std::vector<float> inv_freq(static_cast<std::size_t>(half));
  for (int i = 0; i < half; ++i) {
    const double exponent = static_cast<double>(2 * i) / static_cast<double>(s.rotary_dim);
    inv_freq[static_cast<std::size_t>(i)] =
        static_cast<float>(1.0 / std::pow(static_cast<double>(s.rope_theta), exponent));
  }
  // Checkpoint text_config.rope_parameters.mrope_section = [11, 11, 10],
  // interleaved: T owns the remaining indices; H overwrites idx 1,4,...,31;
  // W overwrites idx 2,5,...,29.
  auto make_chunk_rope = [&](int start, int C, std::vector<float> &cos_table,
                             std::vector<float> &sin_table) {
    cos_table.assign(static_cast<std::size_t>(C) * s.rotary_dim, 0.0f);
    sin_table.assign(static_cast<std::size_t>(C) * s.rotary_dim, 0.0f);
    for (int t = 0; t < C; ++t) {
      const int g = start + t;
      for (int i = 0; i < half; ++i) {
        int position = g;
        if (has_positions) {
          if ((i % 3) == 1 && i < 33) position = input.position_h[static_cast<std::size_t>(g)];
          else if ((i % 3) == 2 && i < 30) position = input.position_w[static_cast<std::size_t>(g)];
          else position = input.position_t[static_cast<std::size_t>(g)];
        }
        const float freq = static_cast<float>(position) * inv_freq[static_cast<std::size_t>(i)];
        const float c = std::cos(freq);
        const float sn = std::sin(freq);
        cos_table[static_cast<std::size_t>(t) * s.rotary_dim + i] = c;
        cos_table[static_cast<std::size_t>(t) * s.rotary_dim + half + i] = c;
        sin_table[static_cast<std::size_t>(t) * s.rotary_dim + i] = sn;
        sin_table[static_cast<std::size_t>(t) * s.rotary_dim + half + i] = sn;
      }
    }
  };

  struct GdnState {
    std::vector<float> conv_state;
    std::vector<float> recurrent_state;
  };
  struct AttnState {
    std::vector<float> key_cache;
    std::vector<float> value_cache;
  };
  const std::size_t layer_count = static_cast<std::size_t>(s.config.num_hidden_layers);
  std::vector<GdnState> gdn_states(layer_count);
  std::vector<AttnState> attn_states(layer_count);
  for (std::size_t li = 0; li < layer_count; ++li) {
    if (s.config.layer_types[li] == "linear_attention") {
      gdn_states[li].conv_state.assign(static_cast<std::size_t>(s.conv_dim) *
                                           (s.config.linear_conv_kernel_dim - 1), 0.0f);
      gdn_states[li].recurrent_state.assign(static_cast<std::size_t>(s.gdn_heads) * s.key_head_dim *
                                                s.value_head_dim, 0.0f);
    } else {
      attn_states[li].key_cache.assign(static_cast<std::size_t>(s.kv_heads) * s.attn_head_dim * L, 0.0f);
      attn_states[li].value_cache.assign(static_cast<std::size_t>(s.kv_heads) * L * s.attn_head_dim, 0.0f);
    }
  }

  int chunks = 0;
  int last_chunk = 0;
  std::vector<float> hidden;
  for (int start = 0; start < L; start += kWemmShortBucketTokens) {
    const int C = std::min(kWemmShortBucketTokens, L - start);
    last_chunk = C;
    ++chunks;
    const double lookup_start = now_ms();
    hidden.assign(static_cast<std::size_t>(C) * H, 0.0f);
    for (int t = 0; t < C; ++t) {
      const int g = start + t;
      const int id = input.input_ids[static_cast<std::size_t>(g)];
      float *dst = hidden.data() + static_cast<std::size_t>(t) * H;
      if (input.image_token_id >= 0 && id == input.image_token_id) {
        const float *src = input.image_embeddings.data() + static_cast<std::size_t>(injected_images) * H;
        std::copy(src, src + H, dst);
        ++injected_images;
      } else if (input.audio_token_id >= 0 && id == input.audio_token_id) {
        const float *src = input.audio_embeddings.data() + static_cast<std::size_t>(injected_audio) * H;
        std::copy(src, src + H, dst);
        ++injected_audio;
      } else if (input.video_token_id >= 0 && id == input.video_token_id) {
        const float *src = input.video_embeddings.data() + static_cast<std::size_t>(injected_video) * H;
        std::copy(src, src + H, dst);
        ++injected_video;
      } else {
        std::vector<float> row;
        std::string row_error;
        if (!s.source->row_to_float32(s.embed_name, id, &row, &row_error)) {
          throw std::runtime_error(row_error);
        }
        std::copy(row.begin(), row.end(), dst);
      }
    }
    lookup_ms += now_ms() - lookup_start;

    std::vector<float> cos_table, sin_table;
    make_chunk_rope(start, C, cos_table, sin_table);

    std::vector<float> normed, mixer, post_mix, post_normed, mlp_out;
    for (int li = 0; li < s.config.num_hidden_layers; ++li) {
      const Impl::Layer &layer = s.layers[static_cast<std::size_t>(li)];
      const std::size_t base = static_cast<std::size_t>(li) * 4;

      double t0 = now_ms();
      rmsnorm_rows(hidden.data(), layer.input_layernorm.data(), C, H, s.rms_eps, true, normed);
      compute_ms += now_ms() - t0;

      if (layer.type == "linear_attention") {
        std::vector<float> in_out;
        s.kernels[base + 0]->evaluate(normed.data(), C, in_out);
        t0 = now_ms();
        const int in_out_dim = s.conv_dim + s.value_dim + 2 * s.gdn_heads;
        std::vector<float> qkv(static_cast<std::size_t>(C) * s.conv_dim);
        std::vector<float> z(static_cast<std::size_t>(C) * s.value_dim);
        std::vector<float> b(static_cast<std::size_t>(C) * s.gdn_heads);
        std::vector<float> a(static_cast<std::size_t>(C) * s.gdn_heads);
        for (int t = 0; t < C; ++t) {
          const float *row = in_out.data() + static_cast<std::size_t>(t) * in_out_dim;
          std::copy(row, row + s.conv_dim, qkv.begin() + static_cast<std::size_t>(t) * s.conv_dim);
          row += s.conv_dim;
          std::copy(row, row + s.value_dim, z.begin() + static_cast<std::size_t>(t) * s.value_dim);
          row += s.value_dim;
          std::copy(row, row + s.gdn_heads, b.begin() + static_cast<std::size_t>(t) * s.gdn_heads);
          row += s.gdn_heads;
          std::copy(row, row + s.gdn_heads, a.begin() + static_cast<std::size_t>(t) * s.gdn_heads);
        }
        compute_ms += now_ms() - t0;
        t0 = now_ms();
        GdnState &state = gdn_states[static_cast<std::size_t>(li)];
        std::vector<float> mixed;
        causal_conv1d_silu_stateful(qkv.data(), layer.conv1d.data(), C, s.conv_dim,
                                    s.config.linear_conv_kernel_dim, state.conv_state.data(), mixed);
        const int heads = s.gdn_heads;
        const int key_head_dim = s.key_head_dim;
        const int value_head_dim = s.value_head_dim;
        std::vector<float> q(static_cast<std::size_t>(C) * heads * key_head_dim);
        std::vector<float> k(static_cast<std::size_t>(C) * heads * key_head_dim);
        std::vector<float> v(static_cast<std::size_t>(C) * heads * value_head_dim);
        for (int t = 0; t < C; ++t) {
          const float *row = mixed.data() + static_cast<std::size_t>(t) * s.conv_dim;
          for (int h = 0; h < heads; ++h) {
            const int kh = h * s.key_heads / heads;
            std::copy(row + static_cast<std::size_t>(kh) * key_head_dim,
                      row + static_cast<std::size_t>(kh + 1) * key_head_dim,
                      q.begin() + (static_cast<std::size_t>(t) * heads + h) * key_head_dim);
            std::copy(row + s.key_dim + static_cast<std::size_t>(kh) * key_head_dim,
                      row + s.key_dim + static_cast<std::size_t>(kh + 1) * key_head_dim,
                      k.begin() + (static_cast<std::size_t>(t) * heads + h) * key_head_dim);
            std::copy(row + 2 * s.key_dim + static_cast<std::size_t>(h) * value_head_dim,
                      row + 2 * s.key_dim + static_cast<std::size_t>(h + 1) * value_head_dim,
                      v.begin() + (static_cast<std::size_t>(t) * heads + h) * value_head_dim);
          }
        }
        std::vector<float> beta(static_cast<std::size_t>(C) * heads);
        std::vector<float> g(static_cast<std::size_t>(C) * heads);
        for (int t = 0; t < C; ++t) {
          for (int h = 0; h < heads; ++h) {
            const std::size_t idx = static_cast<std::size_t>(t) * heads + h;
            beta[idx] = sigmoid(b[idx]);
            const float log_decay = -std::exp(layer.a_log[static_cast<std::size_t>(h)]) *
                                    softplus(a[idx] + layer.dt_bias[static_cast<std::size_t>(h)]);
            g[idx] = log_decay;
          }
        }
        std::vector<float> core;
        gated_delta_recurrence_stateful(q.data(), k.data(), v.data(), g.data(), beta.data(), C,
                                        heads, key_head_dim, value_head_dim,
                                        state.recurrent_state.data(), core);
        const int rows = C * heads;
        std::vector<float> gated_norm;
        rmsnorm_rows(core.data(), layer.gdn_norm.data(), rows, value_head_dim, s.rms_eps, false,
                     gated_norm);
        std::vector<float> gated(gated_norm.size());
        for (std::size_t i = 0; i < gated.size(); ++i) gated[i] = gated_norm[i] * silu(z[i]);
        compute_ms += now_ms() - t0;
        s.kernels[base + 1]->evaluate(gated.data(), C, mixer);
      } else {
        std::vector<float> qkv_out;
        s.kernels[base + 0]->evaluate(normed.data(), C, qkv_out);
        t0 = now_ms();
        const int q_out = s.q_heads * s.attn_head_dim * 2;
        const int kv_out = s.kv_heads * s.attn_head_dim;
        const int qkv_out_dim = q_out + 2 * kv_out;
        std::vector<float> qg(static_cast<std::size_t>(C) * q_out);
        std::vector<float> key_raw(static_cast<std::size_t>(C) * kv_out);
        std::vector<float> value_raw(static_cast<std::size_t>(C) * kv_out);
        for (int t = 0; t < C; ++t) {
          const float *row = qkv_out.data() + static_cast<std::size_t>(t) * qkv_out_dim;
          std::copy(row, row + q_out, qg.begin() + static_cast<std::size_t>(t) * q_out);
          row += q_out;
          std::copy(row, row + kv_out, key_raw.begin() + static_cast<std::size_t>(t) * kv_out);
          row += kv_out;
          std::copy(row, row + kv_out, value_raw.begin() + static_cast<std::size_t>(t) * kv_out);
        }
        std::vector<float> query(static_cast<std::size_t>(C) * s.q_stride);
        std::vector<float> gate(static_cast<std::size_t>(C) * s.q_stride, 0.0f);
        for (int t = 0; t < C; ++t) {
          const float *row = qg.data() + static_cast<std::size_t>(t) * s.q_stride * 2;
          for (int h = 0; h < s.q_heads; ++h) {
            std::copy(row + h * s.attn_head_dim * 2,
                      row + h * s.attn_head_dim * 2 + s.attn_head_dim,
                      query.begin() + static_cast<std::size_t>(t) * s.q_stride + h * s.attn_head_dim);
            std::copy(row + h * s.attn_head_dim * 2 + s.attn_head_dim,
                      row + h * s.attn_head_dim * 2 + s.attn_head_dim * 2,
                      gate.begin() + static_cast<std::size_t>(t) * s.q_stride + h * s.attn_head_dim);
          }
        }
        std::vector<float> query_normed, key_normed;
        rmsnorm_rows(query.data(), layer.q_norm.data(), C * s.q_heads, s.attn_head_dim, s.rms_eps,
                     true, query_normed);
        rmsnorm_rows(key_raw.data(), layer.k_norm.data(), C * s.kv_heads, s.attn_head_dim, s.rms_eps,
                     true, key_normed);
        apply_partial_rope(query_normed.data(), cos_table.data(), sin_table.data(), C, s.q_heads,
                           s.attn_head_dim, s.rotary_dim);
        apply_partial_rope(key_normed.data(), cos_table.data(), sin_table.data(), C, s.kv_heads,
                           s.attn_head_dim, s.rotary_dim);
        AttnState &state = attn_states[static_cast<std::size_t>(li)];
        std::vector<float> attn_out;
        const float scale = 1.0f / std::sqrt(static_cast<float>(s.attn_head_dim));
        full_attention_gated_cache(query_normed.data(), key_normed.data(), value_raw.data(),
                                   gate.data(), C, s.q_heads, s.kv_heads, s.attn_head_dim, scale,
                                   start, L, state.key_cache.data(), state.value_cache.data(),
                                   attn_out);
        compute_ms += now_ms() - t0;
        s.kernels[base + 1]->evaluate(attn_out.data(), C, mixer);
      }

      double t1 = now_ms();
      post_mix.resize(hidden.size());
      for (std::size_t i = 0; i < hidden.size(); ++i) post_mix[i] = hidden[i] + mixer[i];
      rmsnorm_rows(post_mix.data(), layer.post_attention_layernorm.data(), C, H, s.rms_eps, true,
                   post_normed);
      compute_ms += now_ms() - t1;

      std::vector<float> mlp_in;
      s.kernels[base + 2]->evaluate(post_normed.data(), C, mlp_in);
      t1 = now_ms();
      std::vector<float> act(static_cast<std::size_t>(C) * I);
      for (int t = 0; t < C; ++t) {
        const float *row = mlp_in.data() + static_cast<std::size_t>(t) * 2 * I;
        float *dst = act.data() + static_cast<std::size_t>(t) * I;
        for (int j = 0; j < I; ++j) dst[j] = silu(row[j]) * row[I + j];
      }
      if (!layer.mlp_down_cpu.empty()) {
        linear_forward(act.data(), layer.mlp_down_cpu.data(), nullptr, C, I, H, mlp_out);
        compute_ms += now_ms() - t1;
      } else {
        compute_ms += now_ms() - t1;
        s.kernels[base + 3]->evaluate(act.data(), C, mlp_out);
      }
      t1 = now_ms();
      hidden = post_mix;
      for (std::size_t i = 0; i < hidden.size(); ++i) hidden[i] += mlp_out[i];
      compute_ms += now_ms() - t1;
    }
  }
  if (injected_images != image_occurrences) {
    throw std::runtime_error("image placeholder token count changed during chunked forward");
  }
  if (injected_audio != audio_occurrences) {
    throw std::runtime_error("audio placeholder token count changed during chunked forward");
  }

  const double final_start = now_ms();
  std::vector<float> final_normed;
  rmsnorm_rows(hidden.data(), s.final_norm.data(), last_chunk, H, s.rms_eps, true, final_normed);
  const std::vector<float> result =
      mrl_prefix_pool(final_normed.data() + static_cast<std::size_t>(last_chunk - 1) * H, H,
                      s.output_dimension, requested_dimension);
  if (static_cast<int>(result.size()) != requested_dimension || !all_finite(result)) {
    throw std::runtime_error("WeMM bf16_prefix MRL pooling returned a non-finite or wrong-sized embedding");
  }
  const double final_ms = now_ms() - final_start;
  if (native_embedding != nullptr) *native_embedding = result;

  if (stats != nullptr) {
    double eval_after = 0.0, pack_after = 0.0, unpack_after = 0.0;
    for (const auto &kernel : s.kernels) {
      if (kernel == nullptr) continue;
      const ane_private::KernelTimings &t = kernel->timings();
      eval_after += t.eval_total_ms;
      pack_after += t.pack_total_ms;
      unpack_after += t.unpack_total_ms;
    }
    stats->token_count = L;
    stats->sequence_chunks = chunks;
    stats->image_tokens = injected_images;
    stats->audio_tokens = injected_audio;
    stats->video_tokens = injected_video;
    stats->ane_layers = s.config.num_hidden_layers;
    const int activation_evaluations =
        s.quant_mode == AneQuantMode::kW8A8 ? s.prepare.kernel_count * chunks : 0;
    stats->ane_activation_kernel_evaluations = activation_evaluations;
    stats->ane_kernel_evaluations = s.prepare.kernel_count * chunks + activation_evaluations;
    stats->embedding_lookup_ms = lookup_ms;
    stats->cpu_aux_ms = compute_ms;
    stats->ane_eval_ms = eval_after - eval_before;
    stats->ane_pack_ms = pack_after - pack_before;
    stats->ane_unpack_ms = unpack_after - unpack_before;
    stats->final_norm_pool_ms = final_ms;
    stats->forward_ms = now_ms() - request_start;
  }
}

}  // namespace ghostane
