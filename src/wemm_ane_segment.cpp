#include "wemm_ane_segment.h"

#include <mach-o/dyld.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ane_private.h"
#include "json_dom.h"
#include "wemm_gdn.h"
#include "wemm_model.h"
#include "wemm_npz.h"
#include "wemm_tensor.h"
#include "wemm_tokenizer.h"
#include "wemm_weights.h"

namespace ghostane {
namespace {

constexpr double kAneCosineMin = 0.999;
constexpr double kMixerL2RelativeTol = 0.01;
constexpr int kAneEvalRepeats = 201;
constexpr int kSegmentLayer = 0;
constexpr const char *kProfile = "wemm-ane-fp16-segment-l0-gdn";
constexpr const char *kWeMMReferenceDirName = "WeMM-Embedding-Omni-0.9B";
constexpr const char *kWeMMTextModelName = "tencent/WeMM-Embedding-Omni-0.9B";

struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

std::string read_text_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw Error("cannot open '" + path + "'");
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

bool file_exists(const std::string &path) {
  struct stat st {};
  return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

bool dir_exists(const std::string &path) {
  struct stat st {};
  return ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

std::uintmax_t file_size_bytes(const std::string &path) {
  struct stat st {};
  if (::stat(path.c_str(), &st) != 0) return 0;
  return static_cast<std::uintmax_t>(st.st_size);
}

std::string executable_path() {
  uint32_t size = 4096;
  std::vector<char> buffer(size);
  if (_NSGetExecutablePath(buffer.data(), &size) != 0) {
    buffer.resize(size);
    if (_NSGetExecutablePath(buffer.data(), &size) != 0) return {};
  }
  char resolved[4096];
  if (::realpath(buffer.data(), resolved) == nullptr) return buffer.data();
  return resolved;
}

std::string parent_dir(const std::string &path) {
  const std::filesystem::path p(path);
  return p.parent_path().string();
}

std::string resolve_reference_dir(const std::string &explicit_dir) {
  auto valid = [](const std::string &dir) {
    return dir_exists(dir) && file_exists(dir + "/manifest.json");
  };
  if (!explicit_dir.empty()) {
    if (valid(explicit_dir)) return explicit_dir;
    const std::string nested = explicit_dir + "/" + kWeMMReferenceDirName;
    if (valid(nested)) return nested;
    throw Error("reference directory '" + explicit_dir +
                "' does not contain manifest.json (golden reference artifacts missing)");
  }
  std::string exe_dir = parent_dir(executable_path());
  std::vector<std::string> roots;
  roots.push_back(std::filesystem::current_path().string());
  std::string cursor = exe_dir;
  for (int i = 0; i < 5 && !cursor.empty(); ++i) {
    roots.push_back(cursor);
    const std::string next = parent_dir(cursor);
    if (next == cursor) break;
    cursor = next;
  }
  std::vector<std::string> tried;
  for (const std::string &root : roots) {
    const std::string candidate =
        root + "/tools/wemm_reference/references/" + kWeMMReferenceDirName;
    if (std::find(tried.begin(), tried.end(), candidate) == tried.end()) {
      tried.push_back(candidate);
      if (valid(candidate)) return candidate;
    }
  }
  std::string message = "reference directory not found; pass --reference-dir <dir>. Tried:";
  for (const std::string &path : tried) message += "\n  " + path;
  throw Error(message);
}

double cosine_similarity(const std::vector<float> &a, const std::vector<float> &b) {
  if (a.size() != b.size() || a.empty()) return std::numeric_limits<double>::quiet_NaN();
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * b[i];
    na += static_cast<double>(a[i]) * a[i];
    nb += static_cast<double>(b[i]) * b[i];
  }
  if (!(na > 0.0) || !(nb > 0.0)) return std::numeric_limits<double>::quiet_NaN();
  return dot / (std::sqrt(na) * std::sqrt(nb));
}

double l2_norm(const std::vector<float> &v) {
  double sum = 0.0;
  for (const float x : v) sum += static_cast<double>(x) * x;
  return std::sqrt(sum);
}

double max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
  if (a.size() != b.size()) return std::numeric_limits<double>::quiet_NaN();
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    if (!(d <= worst)) worst = d;  // NaN propagates naturally.
  }
  return worst;
}

Json number_or_null(double value) {
  if (!std::isfinite(value)) return Json();
  return Json(value);
}

double ms_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
      .count();
}

std::string format_number(double value) {
  if (!std::isfinite(value)) return "nan";
  char buffer[64];
  std::snprintf(buffer, sizeof(buffer), "%.9g", value);
  return buffer;
}

std::string sysctl_string(const char *name) {
  char buffer[256];
  std::size_t size = sizeof(buffer);
  if (::sysctlbyname(name, buffer, &size, nullptr, 0) != 0) return {};
  if (size > 0 && buffer[size - 1] == '\0') --size;
  return std::string(buffer, size);
}

Json array_of_strings(const std::vector<std::string> &values) {
  Json arr = Json::array();
  for (const std::string &value : values) arr.push(Json(value));
  return arr;
}

Json array_of_ints(const std::vector<int> &values) {
  Json arr = Json::array();
  for (const int value : values) arr.push(Json(value));
  return arr;
}

struct CheckContext {
  std::string model_id;
  std::vector<Json> checks;
  bool all_passed = true;

  Json &begin(const std::string &case_id, const std::string &bucket, const std::string &kind) {
    Json entry = Json::object();
    entry.set("model", Json(model_id));
    entry.set("case", Json(case_id));
    entry.set("bucket", Json(bucket));
    entry.set("profile", Json(kProfile));
    entry.set("kind", Json(kind));
    checks.push_back(std::move(entry));
    return checks.back();
  }

  bool finish(Json &entry, bool passed) {
    entry.set("passed", Json(passed));
    if (!passed) all_passed = false;
    return passed;
  }

  // Finite value + size + cosine check against an external CPU FP32 or golden reference.
  bool numeric(const std::string &case_id, const std::string &bucket, const std::string &kind,
               const std::vector<float> *reference, const std::vector<float> &candidate,
               double threshold) {
    Json &entry = begin(case_id, bucket, kind);
    entry.set("expected", Json("finite, cosine >= " + format_number(threshold)));
    const bool candidate_finite = all_finite(candidate);
    bool reference_finite = false;
    bool size_ok = false;
    double cosine = std::numeric_limits<double>::quiet_NaN();
    double max_abs = std::numeric_limits<double>::quiet_NaN();
    std::size_t ref_count = 0;
    if (reference != nullptr) {
      ref_count = reference->size();
      reference_finite = all_finite(*reference);
      size_ok = ref_count == candidate.size();
      if (size_ok) {
        cosine = cosine_similarity(candidate, *reference);
        max_abs = max_abs_diff(candidate, *reference);
      }
    }
    const bool passed = reference != nullptr && size_ok && candidate_finite && reference_finite &&
                        std::isfinite(cosine) && cosine >= threshold;
    entry.set("actual", number_or_null(cosine));
    entry.set("finite", Json(candidate_finite));
    entry.set("reference_finite", Json(reference_finite));
    entry.set("size_match", Json(size_ok));
    entry.set("reference_elements", Json(static_cast<long long>(ref_count)));
    entry.set("candidate_elements", Json(static_cast<long long>(candidate.size())));
    entry.set("threshold", Json(threshold));
    Json deviation = Json::object();
    deviation.set("cosine_gap",
                  number_or_null(std::isfinite(cosine) ? 1.0 - cosine
                                                       : std::numeric_limits<double>::quiet_NaN()));
    deviation.set("max_abs_diff", number_or_null(max_abs));
    if (reference == nullptr) {
      deviation.set("reason", Json("missing reference"));
    } else if (!size_ok) {
      deviation.set("reason", Json("shape/element count mismatch"));
    } else if (!candidate_finite) {
      deviation.set("reason", Json("candidate contains non-finite values"));
    } else if (!reference_finite) {
      deviation.set("reason", Json("reference contains non-finite values"));
    }
    entry.set("deviation", std::move(deviation));
    finish(entry, passed);
    return passed;
  }

  // L2 norm consistency (finite values and relative norm drift vs reference).
  bool norm(const std::string &case_id, const std::string &bucket,
            const std::vector<float> &candidate, const std::vector<float> &reference) {
    Json &entry = begin(case_id, bucket, "vector_norm");
    const bool candidate_finite = all_finite(candidate);
    const bool reference_finite = all_finite(reference);
    const bool size_ok = candidate.size() == reference.size() && !candidate.empty();
    const double candidate_norm = candidate_finite ? l2_norm(candidate)
                                                   : std::numeric_limits<double>::quiet_NaN();
    const double reference_norm = reference_finite ? l2_norm(reference)
                                                   : std::numeric_limits<double>::quiet_NaN();
    const double relative_error =
        size_ok && std::isfinite(candidate_norm) && std::isfinite(reference_norm) &&
                reference_norm > 0.0
            ? std::fabs(candidate_norm - reference_norm) / reference_norm
            : std::numeric_limits<double>::quiet_NaN();
    const bool passed = candidate_finite && reference_finite && size_ok &&
                        std::isfinite(relative_error) && relative_error <= kMixerL2RelativeTol;
    entry.set("expected",
              Json("finite, L2 norm relative error <= " + format_number(kMixerL2RelativeTol)));
    entry.set("actual", number_or_null(relative_error));
    entry.set("finite", Json(candidate_finite));
    entry.set("reference_finite", Json(reference_finite));
    entry.set("size_match", Json(size_ok));
    entry.set("candidate_l2_norm", number_or_null(candidate_norm));
    entry.set("reference_l2_norm", number_or_null(reference_norm));
    entry.set("threshold", Json(kMixerL2RelativeTol));
    Json deviation = Json::object();
    deviation.set("l2_norm_relative_error", number_or_null(relative_error));
    if (!candidate_finite) deviation.set("reason", Json("candidate contains non-finite values"));
    else if (!reference_finite) deviation.set("reason", Json("reference contains non-finite values"));
    else if (!size_ok) deviation.set("reason", Json("shape/element count mismatch"));
    entry.set("deviation", std::move(deviation));
    finish(entry, passed);
    return passed;
  }
};

std::vector<float> read_2d_tensor(const SafetensorsFile &weights, const std::string &name,
                                  std::int64_t rows, std::int64_t cols) {
  const SafetensorInfo &info = weights.info(name);
  if (info.shape.size() != 2 || info.shape[0] != rows || info.shape[1] != cols) {
    throw Error("tensor '" + name + "' has unexpected shape for layer 0 segment");
  }
  return weights.to_float32(name);
}

std::vector<float> read_1d_tensor(const SafetensorsFile &weights, const std::string &name,
                                  std::int64_t cols) {
  const SafetensorInfo &info = weights.info(name);
  if (info.shape.size() != 1 || info.shape[0] != cols) {
    throw Error("tensor '" + name + "' has unexpected shape for layer 0 segment");
  }
  return weights.to_float32(name);
}

std::vector<float> run_gdn_cpu_fp32_tail(
    const std::vector<float> &qkv, const std::vector<float> &z, const std::vector<float> &b,
    const std::vector<float> &a, const std::vector<float> &conv1d_weight,
    const std::vector<float> &a_log, const std::vector<float> &dt_bias,
    const std::vector<float> &gdn_norm, int seq_len, const WemmConfig &cfg) {
  const int heads = cfg.linear_num_value_heads;
  const int key_heads = cfg.linear_num_key_heads;
  const int key_head_dim = cfg.linear_key_head_dim;
  const int value_head_dim = cfg.linear_value_head_dim;
  const int key_dim = key_heads * key_head_dim;
  const int value_dim = heads * value_head_dim;
  const int conv_dim = key_dim * 2 + value_dim;

  // T20 CPU FP32 implementation: causal conv1d + SiLU, GDN recurrence, RMSNormGated,
  // SiLU(z) gating. No mathematical shortcuts and no ANE calls in this helper.
  std::vector<float> mixed;
  causal_conv1d_silu(qkv.data(), conv1d_weight.data(), seq_len, conv_dim,
                     cfg.linear_conv_kernel_dim, mixed);

  std::vector<float> q(static_cast<std::size_t>(seq_len) * heads * key_head_dim);
  std::vector<float> k(static_cast<std::size_t>(seq_len) * heads * key_head_dim);
  std::vector<float> v(static_cast<std::size_t>(seq_len) * heads * value_head_dim);
  for (int t = 0; t < seq_len; ++t) {
    const float *row = mixed.data() + static_cast<std::size_t>(t) * conv_dim;
    for (int h = 0; h < heads; ++h) {
      const int kh = h * key_heads / heads;
      std::copy(row + static_cast<std::size_t>(kh) * key_head_dim,
                row + static_cast<std::size_t>(kh + 1) * key_head_dim,
                q.begin() + (static_cast<std::size_t>(t) * heads + h) * key_head_dim);
      std::copy(row + key_dim + static_cast<std::size_t>(kh) * key_head_dim,
                row + key_dim + static_cast<std::size_t>(kh + 1) * key_head_dim,
                k.begin() + (static_cast<std::size_t>(t) * heads + h) * key_head_dim);
      std::copy(row + 2 * key_dim + static_cast<std::size_t>(h) * value_head_dim,
                row + 2 * key_dim + static_cast<std::size_t>(h + 1) * value_head_dim,
                v.begin() + (static_cast<std::size_t>(t) * heads + h) * value_head_dim);
    }
  }
  std::vector<float> beta(static_cast<std::size_t>(seq_len) * heads);
  std::vector<float> g(static_cast<std::size_t>(seq_len) * heads);
  for (int t = 0; t < seq_len; ++t) {
    for (int h = 0; h < heads; ++h) {
      const std::size_t idx = static_cast<std::size_t>(t) * heads + h;
      beta[idx] = sigmoid(b[idx]);
      const float log_decay = -std::exp(a_log[static_cast<std::size_t>(h)]) *
                              softplus(a[idx] + dt_bias[static_cast<std::size_t>(h)]);
      g[idx] = log_decay;
    }
  }
  std::vector<float> core;
  gated_delta_recurrence(q.data(), k.data(), v.data(), g.data(), beta.data(), seq_len, heads,
                         key_head_dim, value_head_dim, core);

  // Qwen3_5RMSNormGated over each head's value_head_dim: plain weight, then SiLU(z).
  const int rows = seq_len * heads;
  std::vector<float> gated_norm;
  rmsnorm_rows(core.data(), gdn_norm.data(), rows, value_head_dim, cfg.rms_norm_eps, false,
               gated_norm);
  std::vector<float> gated(gated_norm.size());
  for (std::size_t i = 0; i < gated.size(); ++i) gated[i] = gated_norm[i] * silu(z[i]);
  return gated;
}

Json kernel_json(const std::string &name, const ane_private::LinearProjectionResult &result) {
  Json kernel = Json::object();
  kernel.set("name", Json(name));
  kernel.set("backend", Json("ane-private-mil-conv1x1"));
  kernel.set("profile", Json(result.profile));
  kernel.set("compute_dtype", Json("fp16"));
  kernel.set("io_dtype", Json("fp32"));
  kernel.set("weight_blob_dtype", Json("fp16"));
  kernel.set("mil_program_sha256", Json(result.mil_program_sha256));
  kernel.set("input_features", Json(result.timings.input_features));
  kernel.set("output_features", Json(result.timings.output_features));
  kernel.set("sequence_length", Json(result.timings.sequence_length));
  kernel.set("padded_spatial", Json(result.timings.padded_spatial));
  kernel.set("eval_samples", Json(result.timings.eval_samples));
  kernel.set("compile_ms", Json(result.timings.compile_ms));
  kernel.set("load_ms", Json(result.timings.load_ms));
  kernel.set("first_eval_ms", Json(result.timings.first_eval_ms));
  kernel.set("eval_min_ms", Json(result.timings.eval_min_ms));
  kernel.set("eval_median_ms", Json(result.timings.eval_median_ms));
  kernel.set("eval_p95_ms", Json(result.timings.eval_p95_ms));
  kernel.set("eval_mean_ms", Json(result.timings.eval_mean_ms));
  kernel.set("eval_max_ms", Json(result.timings.eval_max_ms));
  kernel.set("eval_total_ms", Json(result.timings.eval_total_ms));
  return kernel;
}

Json runtime_probe_json(const ane_private::RuntimeProbe &probe) {
  Json obj = Json::object();
  obj.set("available", Json(probe.available));
  obj.set("library_path", Json(probe.library_path));
  obj.set("library_load_mode", Json("dlopen(RTLD_NOW|RTLD_LOCAL)"));
  obj.set("resolved_classes", array_of_strings(probe.resolved_classes));
  obj.set("shared_connection", Json(probe.shared_connection));
  obj.set("client_class", Json("_ANEClient"));
  Json device = Json::object();
  device.set("queried", Json(probe.device.queried));
  device.set("has_ane", Json(probe.device.has_ane));
  device.set("num_anes", Json(static_cast<long long>(probe.device.num_anes)));
  device.set("num_ane_cores", Json(static_cast<long long>(probe.device.num_ane_cores)));
  device.set("architecture_type", Json(probe.device.architecture_type));
  device.set("product_name", Json(probe.device.product_name));
  if (!probe.device.error.empty()) device.set("error", Json(probe.device.error));
  obj.set("device_info", std::move(device));
  obj.set("external_hardware_trace_hint",
          Json("tools/ane_trace/ane_trace --interval 20 --output <trace.json> -- <self-check command>"));
  return obj;
}

int run_impl(const SelfCheckOptions &options) {
  const auto process_start = std::chrono::steady_clock::now();
  if (options.model_dir.empty()) throw Error("--self-check requires -m/--model <model-dir>");
  if (!dir_exists(options.model_dir)) {
    throw Error("model directory does not exist: '" + options.model_dir + "'");
  }
  for (const char *name : {"config.json", "tokenizer.json", "model.safetensors"}) {
    const std::string path = options.model_dir + "/" + name;
    if (!file_exists(path)) {
      throw Error("model directory '" + options.model_dir + "' is missing required file '" + name + "'");
    }
  }
  const WemmConfig cfg = load_wemm_config(options.model_dir);
  if (cfg.layer_types.empty() || cfg.layer_types[static_cast<std::size_t>(kSegmentLayer)] !=
                                     "linear_attention") {
    throw Error("layer 0 of this checkpoint is not linear_attention; unsupported ANE segment layout");
  }
  const std::string reference_dir = resolve_reference_dir(options.reference_dir);
  const std::string manifest_text = read_text_file(reference_dir + "/manifest.json");
  Json manifest;
  try {
    manifest = Json::parse(manifest_text);
  } catch (const std::exception &error) {
    throw Error("invalid reference manifest: " + std::string(error.what()));
  }
  if (!manifest.contains("model") || !manifest.contains("profile") || !manifest.contains("cases")) {
    throw Error("reference manifest is missing model/profile/cases");
  }
  const Json &manifest_model = manifest.at("model");
  const std::string model_id = manifest_model.contains("id")
                                   ? manifest_model.at("id").as_string()
                                   : std::string(kWeMMTextModelName);
  const std::string model_revision =
      manifest_model.contains("revision") ? manifest_model.at("revision").as_string() : std::string();
  if (model_id != kWeMMTextModelName) {
    throw Error("reference directory belongs to model '" + model_id + "', expected '" +
                kWeMMTextModelName + "'");
  }
  const Json &ref_profile = manifest.at("profile");
  const std::vector<int> ref_mrl_dims = ref_profile.at("mrl_dimensions").as_int_vector();
  std::vector<std::string> ref_layer_types;
  for (const Json &item : ref_profile.at("layer_types").as_array()) {
    ref_layer_types.push_back(item.as_string());
  }
  auto mismatch = [](const std::string &field, const std::string &expected,
                     const std::string &actual) {
    return "model/reference profile mismatch for " + field + ": model config has [" + actual +
           "], reference expects [" + expected + "]";
  };
  if (ref_profile.at("hidden_size").as_int() != cfg.hidden_size) {
    throw Error(mismatch("hidden_size", std::to_string(ref_profile.at("hidden_size").as_int()),
                         std::to_string(cfg.hidden_size)));
  }
  if (ref_profile.at("output_dimension").as_int() != cfg.output_dimension) {
    throw Error(mismatch("output_dimension",
                         std::to_string(ref_profile.at("output_dimension").as_int()),
                         std::to_string(cfg.output_dimension)));
  }
  if (ref_profile.at("embedding_token_id").as_int() != cfg.embedding_token_id) {
    throw Error(mismatch("embedding_token_id",
                         std::to_string(ref_profile.at("embedding_token_id").as_int()),
                         std::to_string(cfg.embedding_token_id)));
  }
  if (ref_profile.at("pooling_normalization").as_string() != cfg.pooling_normalization) {
    throw Error(mismatch("pooling_normalization",
                         ref_profile.at("pooling_normalization").as_string(),
                         cfg.pooling_normalization));
  }
  if (ref_profile.at("num_layers").as_int() != cfg.num_hidden_layers) {
    throw Error(mismatch("num_layers", std::to_string(ref_profile.at("num_layers").as_int()),
                         std::to_string(cfg.num_hidden_layers)));
  }
  if (ref_layer_types != cfg.layer_types) throw Error(mismatch("layer_types", "manifest", "config"));
  std::vector<int> sorted_mrl = ref_mrl_dims;
  std::sort(sorted_mrl.begin(), sorted_mrl.end());
  sorted_mrl.erase(std::unique(sorted_mrl.begin(), sorted_mrl.end()), sorted_mrl.end());
  std::vector<int> model_mrl = cfg.mrl_dimensions;
  std::sort(model_mrl.begin(), model_mrl.end());
  model_mrl.erase(std::unique(model_mrl.begin(), model_mrl.end()), model_mrl.end());
  if (sorted_mrl != model_mrl) {
    throw Error(mismatch("mrl_dimensions", "manifest mrl_dimensions", "config matryoshka_dimensions"));
  }

  // Probe the private backend before hashing/loading 1.9 GB weights so an
  // unavailable interface produces a fast, exact stage diagnostic.
  const ane_private::RuntimeProbe ane_probe = ane_private::probe_runtime();
  if (!ane_probe.available) {
    throw ane_private::AneBackendError(ane_probe.stage, ane_probe.detail);
  }

  CheckContext checks;
  checks.model_id = model_id;

  // Input-version / read-only source verification (same discipline as T20).
  Json model_files = Json::object();
  double hash_ms = 0.0;
  const bool has_hash_info = manifest_model.contains("files") && manifest_model.at("files").is_object();
  if (has_hash_info) {
    const auto hash_start = std::chrono::steady_clock::now();
    for (const auto &entry : manifest_model.at("files").as_object()) {
      const std::string file_path = options.model_dir + "/" + entry.first;
      if (!file_exists(file_path)) continue;
      const std::string digest = sha256_file(file_path);
      const std::uintmax_t bytes = file_size_bytes(file_path);
      Json record = Json::object();
      record.set("sha256", Json(digest));
      record.set("bytes", Json(static_cast<long long>(bytes)));
      model_files.set(entry.first, std::move(record));
      const std::string expected_sha = entry.second.at("sha256").as_string();
      const long long expected_bytes = entry.second.at("bytes").as_int64();
      Json &check = checks.begin("", "source/" + entry.first, "source_sha256");
      check.set("expected", Json(expected_sha + " (" + std::to_string(expected_bytes) + " bytes)"));
      check.set("actual", Json(digest + " (" + std::to_string(bytes) + " bytes)"));
      const bool ok = digest == expected_sha && static_cast<long long>(bytes) == expected_bytes;
      Json deviation = Json::object();
      deviation.set("sha256_mismatch", Json(!(digest == expected_sha)));
      deviation.set("bytes_mismatch", Json(static_cast<long long>(bytes) != expected_bytes));
      check.set("deviation", std::move(deviation));
      checks.finish(check, ok);
    }
    hash_ms = ms_since(hash_start);
  }
  for (const char *name : {"config.json", "tokenizer.json", "model.safetensors"}) {
    if (!model_files.contains(name)) {
      const std::string file_path = options.model_dir + "/" + name;
      Json record = Json::object();
      record.set("sha256", Json(sha256_file(file_path)));
      record.set("bytes", Json(static_cast<long long>(file_size_bytes(file_path))));
      model_files.set(name, std::move(record));
    }
  }

  const auto tokenizer_start = std::chrono::steady_clock::now();
  WemmTokenizer tokenizer;
  try {
    tokenizer = WemmTokenizer::load(options.model_dir + "/tokenizer.json");
  } catch (const std::exception &error) {
    throw Error("failed to load tokenizer.json: " + std::string(error.what()));
  }
  const double tokenizer_load_ms = ms_since(tokenizer_start);

  const auto model_start = std::chrono::steady_clock::now();
  std::unique_ptr<WemmModel> model;
  try {
    model = std::make_unique<WemmModel>(options.model_dir);
  } catch (const std::exception &error) {
    throw Error("failed to load model: " + std::string(error.what()));
  }
  const double model_load_ms = ms_since(model_start);

  // Read-only layer-0 GDN weights (BF16 safetensors widened to FP32 by T20).
  const SafetensorsFile &weights = model->weights();
  const int H = cfg.hidden_size;
  const int heads = cfg.linear_num_value_heads;
  const int key_heads = cfg.linear_num_key_heads;
  const int key_head_dim = cfg.linear_key_head_dim;
  const int value_head_dim = cfg.linear_value_head_dim;
  const int key_dim = key_heads * key_head_dim;
  const int value_dim = heads * value_head_dim;
  const int conv_dim = key_dim * 2 + value_dim;
  const std::string prefix = "model.language_model.layers.0.";
  const std::string attn_prefix = prefix + "linear_attn.";
  std::vector<float> input_layernorm_weight =
      read_1d_tensor(weights, prefix + "input_layernorm.weight", H);
  std::vector<float> in_proj_qkv_weight =
      read_2d_tensor(weights, attn_prefix + "in_proj_qkv.weight", conv_dim, H);
  std::vector<float> in_proj_z_weight =
      read_2d_tensor(weights, attn_prefix + "in_proj_z.weight", value_dim, H);
  std::vector<float> in_proj_b_weight =
      read_2d_tensor(weights, attn_prefix + "in_proj_b.weight", heads, H);
  std::vector<float> in_proj_a_weight =
      read_2d_tensor(weights, attn_prefix + "in_proj_a.weight", heads, H);
  const SafetensorInfo &conv_info = weights.info(attn_prefix + "conv1d.weight");
  if (conv_info.shape.size() != 3 || conv_info.shape[0] != conv_dim || conv_info.shape[1] != 1 ||
      conv_info.shape[2] != cfg.linear_conv_kernel_dim) {
    throw Error("tensor '" + attn_prefix + "conv1d.weight' has unexpected shape for layer 0 segment");
  }
  std::vector<float> conv1d_weight = weights.to_float32(attn_prefix + "conv1d.weight");
  std::vector<float> a_log = read_1d_tensor(weights, attn_prefix + "A_log", heads);
  std::vector<float> dt_bias = read_1d_tensor(weights, attn_prefix + "dt_bias", heads);
  std::vector<float> gdn_norm = read_1d_tensor(weights, attn_prefix + "norm.weight", value_head_dim);
  std::vector<float> out_proj_weight =
      read_2d_tensor(weights, attn_prefix + "out_proj.weight", H, value_dim);

  Json cases_json = Json::array();
  Json results_json = Json::array();
  Json failures_json = Json::array();
  int cases_total = 0;
  int cases_passed = 0;
  double ane_compile_ms = 0.0;
  double ane_load_ms = 0.0;
  double ane_first_eval_ms = 0.0;
  double ane_evaluate_ms = 0.0;
  int ane_eval_samples = 0;
  double forward_total_ms = 0.0;
  Json timings = Json::object();
  timings.set("source_hash_ms", Json(hash_ms));
  timings.set("tokenizer_load_ms", Json(tokenizer_load_ms));
  timings.set("model_load_ms", Json(model_load_ms));
  const Json &manifest_cases = manifest.at("cases");

  for (const Json &case_desc : manifest_cases.as_array()) {
    if (!case_desc.is_object() || !case_desc.contains("id") || !case_desc.contains("text")) {
      throw Error("reference manifest case entry is malformed");
    }
    const std::string case_id = case_desc.at("id").as_string();
    const std::string text = case_desc.at("text").as_string();
    ++cases_total;
    if (case_desc.contains("sha256") && case_desc.at("sha256").is_string()) {
      if (sha256_bytes(text) != case_desc.at("sha256").as_string()) {
        throw Error("reference manifest case '" + case_id + "' text sha256 mismatch (manifest corrupt)");
      }
    }
    const std::string case_npz_path = reference_dir + "/" + case_id + ".npz";
    if (!file_exists(case_npz_path)) {
      throw Error("reference checkpoint file is missing: '" + case_npz_path + "'");
    }
    std::map<std::string, NpyArray> reference;
    try {
      reference = read_npz(case_npz_path);
    } catch (const std::exception &error) {
      throw Error("failed to read reference checkpoints '" + case_npz_path + "': " +
                  std::string(error.what()));
    }
    const auto official_mixer_it = reference.find("recurrence/layer_00.mixer");
    if (official_mixer_it == reference.end()) {
      throw Error("reference checkpoint '" + case_npz_path +
                  "' is missing recurrence/layer_00.mixer");
    }

    const auto tokenize_start = std::chrono::steady_clock::now();
    std::vector<int> token_ids;
    std::string tokenize_error;
    if (!tokenizer.encode_prompt(text, &token_ids, &tokenize_error)) {
      throw Error("tokenization failed for case '" + case_id + "': " + tokenize_error);
    }
    const double tokenize_ms = ms_since(tokenize_start);
    const int L = static_cast<int>(token_ids.size());
    if (L <= 0 || static_cast<std::size_t>(L) > static_cast<std::size_t>(cfg.max_tokens) ||
        L > 32768) {
      throw Error("case '" + case_id + "' token count " + std::to_string(L) +
                  " is outside supported range");
    }
    if (token_ids.back() != cfg.embedding_token_id) {
      throw Error("case '" + case_id + "' does not end with <embedding> token");
    }

    // T20 full CPU FP32 forward establishes the real layer-0 input and mixer reference.
    const auto forward_start = std::chrono::steady_clock::now();
    WemmForwardTrace trace;
    try {
      model->forward(token_ids, trace);
    } catch (const std::exception &error) {
      throw Error("forward pass failed for case '" + case_id + "': " + std::string(error.what()));
    }
    const double forward_ms = ms_since(forward_start);
    forward_total_ms += forward_ms;
    if (trace.layers.size() <= static_cast<std::size_t>(kSegmentLayer)) {
      throw Error("CPU forward trace is missing layer 0");
    }
    const WemmLayerTrace &cpu_layer = trace.layers[static_cast<std::size_t>(kSegmentLayer)];
    const std::vector<float> &cpu_mixer_reference = cpu_layer.mixer;

    // Layer-0 input RMSNorm (Qwen3_5RMSNorm: (1 + weight), matching T20).
    std::vector<float> normed;
    rmsnorm_rows(cpu_layer.input.data(), input_layernorm_weight.data(), L, H, cfg.rms_norm_eps,
                 true, normed);

    // CPU FP32 reference projections and small z/b/a projections.
    std::vector<float> qkv_cpu;
    linear_forward(normed.data(), in_proj_qkv_weight.data(), nullptr, L, H, conv_dim, qkv_cpu);
    std::vector<float> z, b, a;
    linear_forward(normed.data(), in_proj_z_weight.data(), nullptr, L, H, value_dim, z);
    linear_forward(normed.data(), in_proj_b_weight.data(), nullptr, L, H, heads, b);
    linear_forward(normed.data(), in_proj_a_weight.data(), nullptr, L, H, heads, a);
    std::vector<float> gated_cpu =
        run_gdn_cpu_fp32_tail(qkv_cpu, z, b, a, conv1d_weight, a_log, dt_bias, gdn_norm, L, cfg);

    Json case_kernels = Json::array();
    const auto ane_qkv = ane_private::run_linear_projection_ane(
        in_proj_qkv_weight, normed, L, H, conv_dim, kAneEvalRepeats);
    ane_compile_ms += ane_qkv.timings.compile_ms;
    ane_load_ms += ane_qkv.timings.load_ms;
    ane_first_eval_ms += ane_qkv.timings.first_eval_ms;
    ane_evaluate_ms += ane_qkv.timings.eval_total_ms;
    ane_eval_samples += ane_qkv.timings.eval_samples;
    case_kernels.push(kernel_json("in_proj_qkv", ane_qkv));

    // Reuse T20 CPU FP32 GDN recurrence on the ANE qkv projection output.
    std::vector<float> gated_ane =
        run_gdn_cpu_fp32_tail(ane_qkv.output, z, b, a, conv1d_weight, a_log, dt_bias, gdn_norm, L, cfg);

    // Output projection on ANE; CPU reference with the same gated input isolates
    // the output-projection kernel error from recurrence sensitivity.
    std::vector<float> out_proj_cpu_given_gated;
    linear_forward(gated_ane.data(), out_proj_weight.data(), nullptr, L, value_dim, H,
                   out_proj_cpu_given_gated);
    const auto ane_out_proj = ane_private::run_linear_projection_ane(
        out_proj_weight, gated_ane, L, value_dim, H, kAneEvalRepeats);
    ane_compile_ms += ane_out_proj.timings.compile_ms;
    ane_load_ms += ane_out_proj.timings.load_ms;
    ane_first_eval_ms += ane_out_proj.timings.first_eval_ms;
    ane_evaluate_ms += ane_out_proj.timings.eval_total_ms;
    ane_eval_samples += ane_out_proj.timings.eval_samples;
    case_kernels.push(kernel_json("out_proj", ane_out_proj));

    const std::vector<float> &mixer_ane = ane_out_proj.output;
    const std::size_t case_check_start = checks.checks.size();
    checks.numeric(case_id, "ane/in_proj_qkv_vs_cpu_fp32", "projection", &qkv_cpu, ane_qkv.output,
                   kAneCosineMin);
    checks.numeric(case_id, "recurrence/gated_input_vs_cpu_fp32", "recurrence", &gated_cpu,
                   gated_ane, kAneCosineMin);
    checks.numeric(case_id, "ane/out_proj_vs_cpu_fp32", "projection", &out_proj_cpu_given_gated,
                   mixer_ane, kAneCosineMin);
    checks.numeric(case_id, "segment/mixer_vs_cpu_fp32", "segment", &cpu_mixer_reference,
                   mixer_ane, kAneCosineMin);
    checks.numeric(case_id, "segment/mixer_vs_official", "segment",
                   &official_mixer_it->second.values, mixer_ane, kAneCosineMin);
    checks.norm(case_id, "segment/mixer_l2_norm", mixer_ane,
                official_mixer_it->second.values);

    double min_segment_cosine = 1.0;
    for (std::size_t i = case_check_start; i < checks.checks.size(); ++i) {
      const Json &entry = checks.checks[i];
      const std::string bucket = entry.at("bucket").as_string();
      if (bucket.find("segment/mixer_vs_") == 0) {
        const Json *actual = entry.find("actual");
        if (actual != nullptr && actual->is_number()) {
          min_segment_cosine = std::min(min_segment_cosine, actual->as_number());
        }
      }
    }
    bool case_passed = true;
    for (std::size_t i = case_check_start; i < checks.checks.size(); ++i) {
      const Json *passed = checks.checks[i].find("passed");
      if (passed == nullptr || !passed->is_bool() || !passed->as_bool()) case_passed = false;
    }
    if (case_passed) ++cases_passed;

    Json case_json = Json::object();
    case_json.set("case", Json(case_id));
    case_json.set("text", Json(text));
    case_json.set("token_count", Json(L));
    case_json.set("final_token_id", Json(token_ids.back()));
    case_json.set("segment_layer", Json(kSegmentLayer));
    case_json.set("segment_layer_type", Json("linear_attention"));
    case_json.set("passed", Json(case_passed));
    case_json.set("min_segment_cosine", number_or_null(min_segment_cosine));
    case_json.set("kernels", std::move(case_kernels));
    cases_json.push(std::move(case_json));

    Json result = Json::object();
    result.set("case", Json(case_id));
    result.set("layer", Json("recurrence/layer_00.mixer"));
    Json shape = Json::array();
    shape.push(Json(L));
    shape.push(Json(H));
    result.set("shape", std::move(shape));
    Json values = Json::array();
    for (const float value : mixer_ane) values.push(number_or_null(value));
    result.set("values", std::move(values));
    results_json.push(std::move(result));

    timings.set("tokenize_" + case_id + "_ms", Json(tokenize_ms));
    timings.set("forward_" + case_id + "_ms", Json(forward_ms));
  }
  if (cases_total == 0) throw Error("reference manifest contains no cases");

  timings.set("ane_compile_ms", Json(ane_compile_ms));
  timings.set("ane_load_ms", Json(ane_load_ms));
  timings.set("ane_first_eval_ms", Json(ane_first_eval_ms));
  timings.set("ane_evaluate_ms", Json(ane_evaluate_ms));
  timings.set("ane_eval_samples", Json(ane_eval_samples));
  timings.set("forward_total_ms", Json(forward_total_ms));
  timings.set("total_ms", Json(ms_since(process_start)));

  for (const Json &check : checks.checks) {
    const Json *passed = check.find("passed");
    if (passed != nullptr && passed->is_bool() && !passed->as_bool()) failures_json.push(check);
  }
  const int checks_total = static_cast<int>(checks.checks.size());
  const int checks_failed = static_cast<int>(failures_json.as_array().size());
  const int checks_passed = checks_total - checks_failed;
  const bool all_passed = checks.all_passed && cases_passed == cases_total;

  Json report = Json::object();
  Json tool = Json::object();
  tool.set("name", Json("ghost-ane-embed"));
#ifdef GHOSTANE_VERSION
  tool.set("version", Json(GHOSTANE_VERSION));
#else
  tool.set("version", Json("0.0.0"));
#endif
  report.set("tool", std::move(tool));
  report.set("mode", Json("ane-segment-self-check"));
  report.set("status", Json(all_passed ? "passed" : "failed"));
  report.set("device", Json("ane+cpu"));
  report.set("profile", Json(kProfile));
  report.set("ane_used", Json(true));
  report.set("formal_ane_success", Json(false));
  report.set("reference_only", Json(false));
  report.set("offline_self_check", Json(true));
  report.set("scope_note",
            Json("T22 offline single-layer ANE compute-segment self-check: layer 0 GDN input "
                 "projection and output projection run on the private AppleNeuralEngine backend, "
                 "the FP32 GDN recurrence is reused from T20 on CPU. Passing validates this "
                 "segment only and does not establish formal full-model service or formal ANE "
                 "acceleration."));

  Json host = Json::object();
  host.set("chip", Json(sysctl_string("machdep.cpu.brand_string")));
  host.set("model", Json(sysctl_string("hw.model")));
  host.set("os_version", Json(sysctl_string("kern.osproductversion")));
  host.set("os_build", Json(sysctl_string("kern.osversion")));
  report.set("host", std::move(host));

  Json model_json = Json::object();
  model_json.set("id", Json(model_id));
  model_json.set("revision", Json(model_revision));
  model_json.set("directory", Json(options.model_dir));
  model_json.set("architectures", Json(cfg.architectures));
  model_json.set("weight_source", Json("safetensors"));
  model_json.set("source_dtype", Json("bfloat16"));
  model_json.set("compute_dtype", Json("float32"));
  model_json.set("ane_profile", Json("fp16"));
  model_json.set("source_read_only", Json(true));
  model_json.set("python_required", Json(false));
  model_json.set("files", std::move(model_files));
  Json config_json = Json::object();
  config_json.set("hidden_size", Json(H));
  config_json.set("num_hidden_layers", Json(cfg.num_hidden_layers));
  config_json.set("layer_types", array_of_strings(cfg.layer_types));
  config_json.set("linear_attention_layers", Json(cfg.linear_layers()));
  config_json.set("full_attention_layers", Json(cfg.full_attention_layers()));
  config_json.set("num_attention_heads", Json(cfg.num_attention_heads));
  config_json.set("num_key_value_heads", Json(cfg.num_key_value_heads));
  config_json.set("head_dim", Json(cfg.head_dim));
  config_json.set("linear_num_key_heads", Json(key_heads));
  config_json.set("linear_num_value_heads", Json(heads));
  config_json.set("linear_key_head_dim", Json(key_head_dim));
  config_json.set("linear_value_head_dim", Json(value_head_dim));
  config_json.set("linear_conv_kernel_dim", Json(cfg.linear_conv_kernel_dim));
  config_json.set("intermediate_size", Json(cfg.intermediate_size));
  config_json.set("rms_norm_eps", Json(static_cast<double>(cfg.rms_norm_eps)));
  config_json.set("rope_theta", Json(static_cast<double>(cfg.rope_theta)));
  config_json.set("rotary_dim", Json(cfg.rotary_dim));
  config_json.set("embedding_token_id", Json(cfg.embedding_token_id));
  config_json.set("output_dimension", Json(cfg.output_dimension));
  config_json.set("mrl_dimensions", array_of_ints(sorted_mrl));
  config_json.set("pooling_normalization", Json(cfg.pooling_normalization));
  config_json.set("max_tokens", Json(cfg.max_tokens));
  config_json.set("segment_layer", Json(kSegmentLayer));
  config_json.set("segment_layer_type", Json("linear_attention"));
  config_json.set("segment_geometry",
                  Json("in_proj_qkv " + std::to_string(H) + "->" + std::to_string(conv_dim) +
                       "; GDN " + std::to_string(key_heads) + " key / " + std::to_string(heads) +
                       " value heads x (" + std::to_string(key_head_dim) + " key, " +
                       std::to_string(value_head_dim) + " value), conv kernel " +
                       std::to_string(cfg.linear_conv_kernel_dim) + "; out_proj " +
                       std::to_string(value_dim) + "->" + std::to_string(H)));
  model_json.set("config", std::move(config_json));
  report.set("model", std::move(model_json));

  Json reference_json = Json::object();
  reference_json.set("directory", Json(reference_dir));
  reference_json.set("manifest_sha256", Json(sha256_bytes(manifest_text)));
  reference_json.set("model_id", Json(model_id));
  reference_json.set("model_revision", Json(model_revision));
  if (manifest.contains("runtime") && manifest.at("runtime").is_object()) {
    reference_json.set("reference_runtime", manifest.at("runtime"));
  }
  if (manifest.contains("requested") && manifest.at("requested").is_object()) {
    reference_json.set("reference_requested", manifest.at("requested"));
  }
  Json ref_profile_json = Json::object();
  ref_profile_json.set("output_dimension", Json(cfg.output_dimension));
  ref_profile_json.set("hidden_size", Json(H));
  ref_profile_json.set("num_layers", Json(cfg.num_hidden_layers));
  ref_profile_json.set("embedding_token_id", Json(cfg.embedding_token_id));
  ref_profile_json.set("pooling_normalization", Json(cfg.pooling_normalization));
  ref_profile_json.set("mrl_dimensions", array_of_ints(sorted_mrl));
  reference_json.set("profile", std::move(ref_profile_json));
  report.set("reference", std::move(reference_json));

  report.set("ane_backend", runtime_probe_json(ane_probe));

  Json execution = Json::object();
  execution.set("backend", Json("ane-private-cpu-fp32-segment"));
  execution.set("device", Json("ane+cpu"));
  execution.set("linear_projection", Json("ANE FP16 MIL conv1x1 (IOSurface FP32 I/O): layer0.in_proj_qkv"));
  execution.set("gdn_recurrence",
                Json("CPU FP32: T20 gated_delta_recurrence + causal_conv1d_silu + RMSNormGated + SiLU gate"));
  execution.set("output_projection", Json("ANE FP16 MIL conv1x1 (IOSurface FP32 I/O): layer0.out_proj"));
  execution.set("cpu_auxiliary_projections", Json("in_proj_z, in_proj_b, in_proj_a on CPU FP32"));
  execution.set("reused_t20", [&] {
    Json arr = Json::array();
    for (const char *name : {"wemm_tensor.linear_forward", "wemm_tensor.rmsnorm_rows",
                             "wemm_tensor.sigmoid", "wemm_tensor.softplus", "wemm_tensor.silu",
                             "wemm_gdn.causal_conv1d_silu", "wemm_gdn.gated_delta_recurrence"}) {
      arr.push(Json(name));
    }
    return arr;
  }());
  execution.set("gdn_state_dtype", Json("fp32"));
  execution.set("ane_layers", Json(1));
  execution.set("ane_kernels", Json(2));
  execution.set("segment_layer", Json(kSegmentLayer));
  execution.set("segment_layer_type", Json("linear_attention"));
  execution.set("segment_scope", Json("layer_0_mixer"));
  execution.set("cpu_fallback", Json(false));
  execution.set("full_model_ane", Json(false));
  execution.set("formal_ane_success", Json(false));
  report.set("execution", std::move(execution));

  Json thresholds = Json::object();
  thresholds.set("cosine_min", Json(kAneCosineMin));
  thresholds.set("mixer_l2_norm_relative_tol", Json(kMixerL2RelativeTol));
  thresholds.set("profile", Json("fp16"));
  thresholds.set("fp16_reference", Json("CPU FP32 T20 trace and official PyTorch T19 checkpoint"));
  report.set("thresholds", std::move(thresholds));

  report.set("timings_ms", std::move(timings));
  report.set("cases", std::move(cases_json));
  report.set("checks", [&] {
    Json arr = Json::array();
    for (Json &check : checks.checks) arr.push(std::move(check));
    return arr;
  }());
  report.set("failures", std::move(failures_json));
  report.set("results", std::move(results_json));
  Json summary = Json::object();
  summary.set("cases_total", Json(cases_total));
  summary.set("cases_passed", Json(cases_passed));
  summary.set("checks_total", Json(checks_total));
  summary.set("checks_passed", Json(checks_passed));
  summary.set("checks_failed", Json(checks_failed));
  summary.set("all_passed", Json(all_passed));
  report.set("summary", std::move(summary));

  const std::string report_text = report.dump(2);
  auto safe_number = [](const Json *value) -> double {
    if (value == nullptr || !value->is_number()) return std::numeric_limits<double>::quiet_NaN();
    return value->as_number();
  };
  auto safe_text = [&](const Json &object, const char *key) -> std::string {
    return format_number(safe_number(object.find(key)));
  };
  std::ostringstream summary_text;
  summary_text << "ghost-ane-embed ANE segment self-check: " << wemm_model_name(cfg)
               << " layer 0 GDN\n";
  summary_text << "model: " << model_id << " @ " << model_revision << "\n";
  summary_text << "source: " << options.model_dir << " (read-only)\n";
  summary_text << "device: ane+cpu   profile: " << kProfile
               << "   ane_used: true   formal_ane_success: false\n";
  summary_text << "scope: offline T22 single-layer ANE compute segment only; passing does not "
                  "establish formal full-model service or acceleration.\n";
  for (const Json &case_json : report.at("cases").as_array()) {
    const std::string cid = case_json.at("case").as_string();
    summary_text << "case " << cid << ": tokens=" << case_json.at("token_count").as_int() << " "
                 << (case_json.at("passed").as_bool() ? "PASS" : "FAIL")
                 << " (min segment cosine=" << safe_text(case_json, "min_segment_cosine") << ")\n";
    for (const Json &kernel : case_json.at("kernels").as_array()) {
      summary_text << "  kernel " << kernel.at("name").as_string() << ": "
                   << kernel.at("input_features").as_int() << "->"
                   << kernel.at("output_features").as_int() << " L="
                   << kernel.at("sequence_length").as_int() << " pad="
                   << kernel.at("padded_spatial").as_int() << " compile="
                   << safe_text(kernel, "compile_ms") << "ms load=" << safe_text(kernel, "load_ms")
                   << "ms eval_median=" << safe_text(kernel, "eval_median_ms") << "ms\n";
    }
  }
  if (!report.at("failures").as_array().empty()) {
    for (const Json &failure : report.at("failures").as_array()) {
      std::ostringstream line;
      line << "FAIL model=" << failure.at("model").as_string()
           << " case=" << failure.at("case").as_string()
           << " bucket=" << failure.at("bucket").as_string()
           << " profile=" << failure.at("profile").as_string();
      const Json *dev = failure.find("deviation");
      if (dev != nullptr && dev->is_object()) {
        if (const Json *cos = dev->find("cosine_gap"); cos != nullptr && cos->is_number()) {
          line << " cosine_gap=" << format_number(cos->as_number());
        }
        if (const Json *mad = dev->find("max_abs_diff"); mad != nullptr && mad->is_number()) {
          line << " max_abs_diff=" << format_number(mad->as_number());
        }
        if (const Json *reason = dev->find("reason"); reason != nullptr && reason->is_string()) {
          line << " reason=\"" << reason->as_string() << "\"";
        }
      }
      summary_text << line.str() << "\n";
    }
  }
  summary_text << "self-check " << (all_passed ? "PASSED" : "FAILED") << ": " << checks_passed
               << "/" << checks_total << " checks passed, " << checks_failed
               << " failed across " << cases_passed << "/" << cases_total
               << " cases (offline ANE segment only; formal_ane_success=false)\n";

  if (!options.output_path.empty()) {
    std::ofstream out(options.output_path, std::ios::binary | std::ios::trunc);
    if (!out) throw Error("cannot open --self-check-output path '" + options.output_path + "' for writing");
    out.write(report_text.data(), static_cast<std::streamsize>(report_text.size()));
    if (!out) throw Error("failed writing self-check report to '" + options.output_path + "'");
    std::fputs(summary_text.str().c_str(), stdout);
    std::fprintf(stderr, "self-check report written to %s\n", options.output_path.c_str());
  } else {
    std::fwrite(report_text.data(), 1, report_text.size(), stdout);
    std::fputs(summary_text.str().c_str(), stderr);
  }
  return all_passed ? 0 : 1;
}

}  // namespace

int run_wemm_ane_segment_self_check(const SelfCheckOptions &options) {
  return run_impl(options);
}

}  // namespace ghostane
