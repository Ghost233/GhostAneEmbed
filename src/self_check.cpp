#include "self_check.h"

#include <mach-o/dyld.h>
#include <sys/stat.h>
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
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "json_dom.h"
#include "wemm_model.h"
#include "wemm_ane_segment.h"
#include "wemm_npz.h"
#include "wemm_tensor.h"
#include "wemm_tokenizer.h"
#include "wemm_weights.h"

namespace ghostane {
namespace {

constexpr double kFp32CosineMin = 0.9999;
constexpr double kNormAtolBf16Prefix = 0.005;
constexpr const char *kProfile = "cpu-fp32-reference";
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

// Resolves the reference directory for --self-check.
std::string resolve_reference_dir(const std::string &explicit_dir) {
  auto valid = [](const std::string &dir) { return dir_exists(dir) && file_exists(dir + "/manifest.json"); };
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
    const std::string candidate = root + "/tools/wemm_reference/references/" + kWeMMReferenceDirName;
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
    if (!(d <= worst)) worst = d;  // NaN propagates naturally into worst
  }
  return worst;
}

Json number_or_null(double value) {
  if (!std::isfinite(value)) return Json();
  return Json(value);
}

double ms_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

int approx_int(const std::string &text) {
  try {
    std::size_t used = 0;
    const int value = std::stoi(text, &used);
    if (used == text.size()) return value;
  } catch (...) {
  }
  return -1;
}

std::string format_number(double value) {
  if (!std::isfinite(value)) return "nan";
  char buffer[64];
  std::snprintf(buffer, sizeof(buffer), "%.9g", value);
  return buffer;
}

struct CheckContext {
  std::string model_id;
  std::vector<Json> checks;
  bool all_passed = true;

  Json &begin(const std::string &case_id, const std::string &bucket, const std::string &kind) {
    Json entry = Json::object();
    entry.set("model", Json(model_id));
    entry.set("case", Json(case_id));
    entry.set("bucket", Json(std::string(bucket)));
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

  // Adds a numeric array comparison check (finite values + cosine >= threshold).
  bool numeric(const std::string &case_id, const std::string &bucket, const std::string &kind,
               const NpyArray *reference, const std::vector<float> &candidate, double threshold) {
    Json &entry = begin(case_id, bucket, kind);
    entry.set("expected", Json("finite, cosine >= " + format_number(threshold)));
    const bool candidate_finite = all_finite(candidate);
    bool reference_finite = false;
    bool size_ok = false;
    double cosine = std::numeric_limits<double>::quiet_NaN();
    double max_abs = std::numeric_limits<double>::quiet_NaN();
    std::size_t ref_count = 0;
    if (reference != nullptr) {
      ref_count = reference->values.size();
      reference_finite = all_finite(reference->values);
      size_ok = ref_count == candidate.size();
      if (size_ok) {
        cosine = cosine_similarity(candidate, reference->values);
        max_abs = max_abs_diff(candidate, reference->values);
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
    deviation.set("cosine_gap", number_or_null(std::isfinite(cosine) ? 1.0 - cosine : std::numeric_limits<double>::quiet_NaN()));
    deviation.set("max_abs_diff", number_or_null(max_abs));
    if (reference == nullptr) {
      deviation.set("reason", Json("missing reference checkpoint"));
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
};

struct CaseVectorSummary {
  int dimension = 0;
  double cosine = std::numeric_limits<double>::quiet_NaN();
  double max_abs_diff = std::numeric_limits<double>::quiet_NaN();
  double l2_norm = std::numeric_limits<double>::quiet_NaN();
  double norm_abs_error = std::numeric_limits<double>::quiet_NaN();
  bool finite = false;
  bool norm_ok = false;
  bool cosine_ok = false;
  bool passed = false;
};

Json make_case_vector_json(const CaseVectorSummary &v) {
  Json entry = Json::object();
  char bucket[64];
  std::snprintf(bucket, sizeof(bucket), "mrl/%03d", v.dimension);
  entry.set("bucket", Json(std::string(bucket)));
  entry.set("dimension", Json(v.dimension));
  entry.set("cosine", number_or_null(v.cosine));
  entry.set("threshold", Json(kFp32CosineMin));
  entry.set("max_abs_diff", number_or_null(v.max_abs_diff));
  entry.set("l2_norm", number_or_null(v.l2_norm));
  entry.set("l2_norm_abs_error", number_or_null(v.norm_abs_error));
  entry.set("norm_tolerance", Json(kNormAtolBf16Prefix));
  entry.set("finite", Json(v.finite));
  entry.set("norm_ok", Json(v.norm_ok));
  entry.set("passed", Json(v.passed));
  return entry;
}

int run_impl(const SelfCheckOptions &options) {
  if (options.ane_segment) return run_wemm_ane_segment_self_check(options);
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
  // Validates the WeMM-Embedding-Omni-0.9B text-tower architecture; rejects others.
  const WemmConfig cfg = load_wemm_config(options.model_dir);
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
  const std::string model_id = manifest_model.contains("id") ? manifest_model.at("id").as_string() : std::string(kWeMMTextModelName);
  const std::string model_revision = manifest_model.contains("revision") ? manifest_model.at("revision").as_string() : std::string();
  if (model_id != kWeMMTextModelName) {
    throw Error("reference directory belongs to model '" + model_id + "', expected '" + kWeMMTextModelName + "'");
  }
  const Json &ref_profile = manifest.at("profile");
  const std::vector<int> ref_mrl_dims = ref_profile.at("mrl_dimensions").as_int_vector();
  std::vector<std::string> ref_layer_types;
  for (const Json &item : ref_profile.at("layer_types").as_array()) ref_layer_types.push_back(item.as_string());
  auto mismatch = [](const std::string &field, const std::string &expected, const std::string &actual) {
    return "model/reference profile mismatch for " + field + ": model config has [" + actual + "], reference expects [" + expected + "]";
  };
  if (ref_profile.at("hidden_size").as_int() != cfg.hidden_size) {
    throw Error(mismatch("hidden_size", std::to_string(ref_profile.at("hidden_size").as_int()), std::to_string(cfg.hidden_size)));
  }
  if (ref_profile.at("output_dimension").as_int() != cfg.output_dimension) {
    throw Error(mismatch("output_dimension", std::to_string(ref_profile.at("output_dimension").as_int()), std::to_string(cfg.output_dimension)));
  }
  if (ref_profile.at("embedding_token_id").as_int() != cfg.embedding_token_id) {
    throw Error(mismatch("embedding_token_id", std::to_string(ref_profile.at("embedding_token_id").as_int()), std::to_string(cfg.embedding_token_id)));
  }
  if (ref_profile.at("pooling_normalization").as_string() != cfg.pooling_normalization) {
    throw Error(mismatch("pooling_normalization", ref_profile.at("pooling_normalization").as_string(), cfg.pooling_normalization));
  }
  if (ref_profile.at("num_layers").as_int() != cfg.num_hidden_layers) {
    throw Error(mismatch("num_layers", std::to_string(ref_profile.at("num_layers").as_int()), std::to_string(cfg.num_hidden_layers)));
  }
  if (ref_layer_types != cfg.layer_types) {
    throw Error(mismatch("layer_types", "manifest layer_types", "config layer_types"));
  }
  std::vector<int> sorted_mrl = ref_mrl_dims;
  std::sort(sorted_mrl.begin(), sorted_mrl.end());
  sorted_mrl.erase(std::unique(sorted_mrl.begin(), sorted_mrl.end()), sorted_mrl.end());
  std::vector<int> model_mrl = cfg.mrl_dimensions;
  std::sort(model_mrl.begin(), model_mrl.end());
  model_mrl.erase(std::unique(model_mrl.begin(), model_mrl.end()), model_mrl.end());
  if (sorted_mrl != model_mrl) {
    throw Error(mismatch("mrl_dimensions", "manifest mrl_dimensions", "config matryoshka_dimensions"));
  }

  CheckContext checks;
  checks.model_id = model_id;

  // --- Input-version / read-only source verification -----------------------
  Json model_files = Json::object();
  double hash_ms = 0.0;
  const bool has_hash_info = manifest_model.contains("files") && manifest_model.at("files").is_object();
  if (has_hash_info) {
    const auto hash_start = std::chrono::steady_clock::now();
    for (const auto &entry : manifest_model.at("files").as_object()) {
      const std::string file_path = options.model_dir + "/" + entry.first;
      if (!file_exists(file_path)) continue;  // e.g. python remote code not needed by native engine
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

  // --- Load native tokenizer and model -------------------------------------
  const auto load_start = std::chrono::steady_clock::now();
  WemmTokenizer tokenizer;
  try {
    tokenizer = WemmTokenizer::load(options.model_dir + "/tokenizer.json");
  } catch (const std::exception &error) {
    throw Error("failed to load tokenizer.json: " + std::string(error.what()));
  }
  const double tokenizer_load_ms = ms_since(load_start);

  const auto model_start = std::chrono::steady_clock::now();
  std::unique_ptr<WemmModel> model;
  try {
    model = std::make_unique<WemmModel>(options.model_dir);
  } catch (const std::exception &error) {
    throw Error("failed to load model: " + std::string(error.what()));
  }
  const double model_load_ms = ms_since(model_start);

  // --- Load golden reference vectors ---------------------------------------
  std::map<std::string, std::map<int, std::string>> vector_index;
  std::map<std::string, NpyArray> vectors;
  try {
    const Json index_json = Json::parse(read_text_file(reference_dir + "/vectors.json"));
    for (const auto &case_entry : index_json.as_object()) {
      for (const auto &dim_entry : case_entry.second.as_object()) {
        const int dim = approx_int(dim_entry.first);
        if (dim < 0) throw Error("invalid dimension key in vectors.json: " + dim_entry.first);
        vector_index[case_entry.first][dim] = dim_entry.second.as_string();
      }
    }
    vectors = read_npz(reference_dir + "/vectors.npz");
  } catch (const Error &) {
    throw;
  } catch (const std::exception &error) {
    throw Error("failed to load reference vectors: " + std::string(error.what()));
  }
  for (const auto &case_entry : vector_index) {
    for (const auto &dim_entry : case_entry.second) {
      if (vectors.find(dim_entry.second) == vectors.end()) {
        throw Error("vectors.npz is missing key '" + dim_entry.second + "' listed by vectors.json");
      }
    }
  }

  // --- Run every golden case ------------------------------------------------
  Json cases_json = Json::array();
  Json results_json = Json::array();
  Json failures_json = Json::array();
  Json timings = Json::object();
  timings.set("source_hash_ms", Json(hash_ms));
  timings.set("tokenizer_load_ms", Json(tokenizer_load_ms));
  timings.set("model_load_ms", Json(model_load_ms));
  int cases_total = 0;
  int cases_passed = 0;

  const Json &manifest_cases = manifest.at("cases");
  for (const Json &case_desc : manifest_cases.as_array()) {
    if (!case_desc.is_object() || !case_desc.contains("id") || !case_desc.contains("text")) {
      throw Error("reference manifest case entry is malformed");
    }
    const std::string case_id = case_desc.at("id").as_string();
    const std::string text = case_desc.at("text").as_string();
    ++cases_total;
    if (case_desc.contains("sha256") && case_desc.at("sha256").is_string()) {
      const std::string expected = case_desc.at("sha256").as_string();
      const std::string actual = sha256_bytes(text);
      if (expected != actual) {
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
      throw Error("failed to read reference checkpoints '" + case_npz_path + "': " + std::string(error.what()));
    }
    auto find_ref = [&](const std::string &name) -> const NpyArray * {
      const auto it = reference.find(name);
      return it == reference.end() ? nullptr : &it->second;
    };
    const std::size_t case_check_start = checks.checks.size();

    // Native tokenization via the public WeMM tokenizer implementation.
    const auto tokenize_start = std::chrono::steady_clock::now();
    std::vector<int> token_ids;
    std::string tokenize_error;
    if (!tokenizer.encode_prompt(text, &token_ids, &tokenize_error)) {
      throw Error("tokenization failed for case '" + case_id + "': " + tokenize_error);
    }
    const double tokenize_ms = ms_since(tokenize_start);
    const int L = static_cast<int>(token_ids.size());
    if (L <= 0 || static_cast<std::size_t>(L) > static_cast<std::size_t>(cfg.max_tokens) || L > 32768) {
      throw Error("case '" + case_id + "' token count " + std::to_string(L) + " is outside supported range");
    }

    // Tokenization checkpoints: exact input_ids / attention_mask / position_ids / final token.
    {
      Json &entry = checks.begin(case_id, "tokenization/input_ids", "tokenization");
      const NpyArray *ref = find_ref("tokenization/input_ids");
      bool ok = false;
      std::string detail;
      std::vector<int> ref_ids;
      if (ref != nullptr) {
        for (const float value : ref->values) ref_ids.push_back(static_cast<int>(std::lround(value)));
        ok = ref_ids == token_ids;
        if (ok) {
          detail = "exact";
        } else {
          detail = "reference " + std::to_string(ref_ids.size()) + " tokens, candidate " + std::to_string(token_ids.size()) + " tokens";
          for (std::size_t i = 0; i < std::min(ref_ids.size(), token_ids.size()); ++i) {
            if (ref_ids[i] != token_ids[i]) {
              detail += "; first difference at index " + std::to_string(i) + ": reference " + std::to_string(ref_ids[i]) + ", candidate " + std::to_string(token_ids[i]);
              break;
            }
          }
        }
      } else {
        detail = "missing reference tokenization/input_ids";
      }
      entry.set("expected", Json("token ids match official processor exactly"));
      entry.set("actual", Json(detail));
      entry.set("reference_token_ids", [&] {
        Json arr = Json::array();
        for (const int id : ref_ids) arr.push(Json(id));
        return arr;
      }());
      entry.set("candidate_token_ids", [&] {
        Json arr = Json::array();
        for (const int id : token_ids) arr.push(Json(id));
        return arr;
      }());
      entry.set("deviation", Json::object());
      checks.finish(entry, ok);
    }
    {
      Json &entry = checks.begin(case_id, "tokenization/attention_mask", "tokenization");
      const NpyArray *ref = find_ref("tokenization/attention_mask");
      bool ok = ref != nullptr && ref->values.size() == static_cast<std::size_t>(L);
      if (ok) {
        for (const float v : ref->values) {
          if (v != 1.0f) ok = false;
        }
      }
      entry.set("expected", Json("all-ones mask of length " + std::to_string(L)));
      entry.set("actual", Json(ok ? "matched" : "mask differs"));
      entry.set("deviation", Json::object());
      checks.finish(entry, ok);
    }
    {
      Json &entry = checks.begin(case_id, "tokenization/position_ids", "tokenization");
      const NpyArray *ref = find_ref("tokenization/position_ids");
      bool ok = ref != nullptr && ref->values.size() == static_cast<std::size_t>(3) * L;
      if (ok) {
        for (int row = 0; row < 3 && ok; ++row) {
          for (int i = 0; i < L; ++i) {
            if (ref->values[static_cast<std::size_t>(row) * L + i] != static_cast<float>(i)) ok = false;
          }
        }
      }
      entry.set("expected", Json("3 x [0..L-1] replicated position ids per mrope section"));
      entry.set("actual", Json(ok ? "matched" : "position ids differ"));
      entry.set("deviation", Json::object());
      checks.finish(entry, ok);
    }
    {
      Json &entry = checks.begin(case_id, "tokenization/final_token", "final_token");
      const NpyArray *ref = find_ref("tokenization/input_ids");
      const bool candidate_ok = !token_ids.empty() && token_ids.back() == cfg.embedding_token_id;
      const bool ref_ok = ref != nullptr && !ref->values.empty() &&
                          static_cast<int>(std::lround(ref->values.back())) == cfg.embedding_token_id;
      entry.set("expected", Json(std::to_string(cfg.embedding_token_id) + " (<embedding>, final valid token)"));
      entry.set("actual", Json(token_ids.empty() ? std::string("empty") : std::to_string(token_ids.back())));
      entry.set("reference_final_token", Json(ref_ok ? cfg.embedding_token_id : -1));
      entry.set("deviation", Json::object());
      checks.finish(entry, candidate_ok && ref_ok);
    }

    // Forward through the native CPU FP32 reference implementation.
    const auto forward_start = std::chrono::steady_clock::now();
    WemmForwardTrace trace;
    try {
      if (options.chunk_size > 0) {
        model->forward_chunked(token_ids, options.chunk_size, trace);
      } else {
        model->forward(token_ids, trace);
      }
    } catch (const std::exception &error) {
      throw Error("forward pass failed for case '" + case_id + "': " + std::string(error.what()));
    }
    const double forward_ms = ms_since(forward_start);

    // Layered reference checkpoints.
    checks.numeric(case_id, "embedding/token_embeddings", "layer", find_ref("embedding/token_embeddings"),
                   trace.token_embeddings, kFp32CosineMin);
    Json layers_json = Json::array();
    double min_layer_cosine = 1.0;
    bool layers_all_passed = true;
    for (int li = 0; li < cfg.num_hidden_layers; ++li) {
      const WemmLayerTrace &lt = trace.layers[static_cast<std::size_t>(li)];
      char prefix[64];
      std::snprintf(prefix, sizeof(prefix), "recurrence/layer_%02d", li);
      auto field_check = [&](const std::string &suffix, const std::vector<float> &cand) {
        const std::string bucket = std::string(prefix) + "." + suffix;
        const NpyArray *ref = find_ref(bucket);
        const bool ok = checks.numeric(case_id, bucket, "layer", ref, cand, kFp32CosineMin);
        if (!ok) layers_all_passed = false;
        Json field = Json::object();
        Json *last = &checks.checks.back();
        const Json *cosine = last->find("actual");
        if (cosine != nullptr && cosine->is_number()) min_layer_cosine = std::min(min_layer_cosine, cosine->as_number());
        field.set("cosine", cosine != nullptr ? *cosine : Json());
        const Json *dev = last->find("deviation");
        if (dev != nullptr && dev->find("max_abs_diff") != nullptr) field.set("max_abs_diff", dev->find("max_abs_diff")->is_number() ? *dev->find("max_abs_diff") : Json());
        field.set("passed", Json(ok));
        return field;
      };
      Json layer = Json::object();
      layer.set("layer", Json(li));
      layer.set("type", Json(lt.type));
      layer.set("input", field_check("input", lt.input));
      layer.set("mixer", field_check("mixer", lt.mixer));
      layer.set("output", field_check("output", lt.output));
      layers_json.push(std::move(layer));
    }
    checks.numeric(case_id, "recurrence/final_norm", "layer", find_ref("recurrence/final_norm"), trace.final_norm, kFp32CosineMin);
    checks.numeric(case_id, "pooling/last_token_hidden", "layer", find_ref("pooling/last_token_hidden"),
                   trace.last_token_hidden, kFp32CosineMin);

    // MRL / native vectors, finite + L2 normalization + per-bucket cosine vs official reference.
    Json vectors_json = Json::array();
    double min_vector_cosine = 1.0;
    const auto index_it = vector_index.find(case_id);
    if (index_it == vector_index.end()) {
      throw Error("vectors.json has no entry for case '" + case_id + "'");
    }
    for (const auto &dim_entry : index_it->second) {
      const int dim = dim_entry.first;
      const std::string &key = dim_entry.second;
      const auto official_it = vectors.find(key);
      if (official_it == vectors.end()) throw Error("vectors.npz missing key '" + key + "'");
      const NpyArray &official = official_it->second;
      std::vector<float> candidate;
      for (const auto &pooled : trace.pooled) {
        if (pooled.first == dim) candidate = pooled.second;
      }
      CaseVectorSummary summary;
      summary.dimension = dim;
      summary.finite = !candidate.empty() && all_finite(candidate);
      const bool candidate_shape_ok = candidate.size() == static_cast<std::size_t>(dim);
      if (candidate_shape_ok) {
        summary.l2_norm = l2_norm(candidate);
        summary.norm_abs_error = std::fabs(summary.l2_norm - 1.0);
        summary.norm_ok = std::isfinite(summary.l2_norm) && summary.norm_abs_error <= kNormAtolBf16Prefix;
        summary.cosine = cosine_similarity(candidate, official.values);
        summary.max_abs_diff = max_abs_diff(candidate, official.values);
      }
      char bucket[64];
      std::snprintf(bucket, sizeof(bucket), "mrl/%03d", dim);
      {
        Json &entry = checks.begin(case_id, std::string(bucket) + "/finite_unit_norm", "vector_norm");
        char expected[160];
        std::snprintf(expected, sizeof(expected), "finite, dimension %d, |v|=1 +/- %.3f", dim, kNormAtolBf16Prefix);
        entry.set("expected", Json(std::string(expected)));
        entry.set("actual", number_or_null(summary.l2_norm));
        entry.set("finite", Json(summary.finite));
        entry.set("size_match", Json(candidate_shape_ok));
        entry.set("l2_norm", number_or_null(summary.l2_norm));
        entry.set("norm_abs_error", number_or_null(summary.norm_abs_error));
        entry.set("threshold", Json(kNormAtolBf16Prefix));
        Json deviation = Json::object();
        deviation.set("norm_abs_error", number_or_null(summary.norm_abs_error));
        if (!summary.finite) deviation.set("reason", Json("candidate contains non-finite values"));
        entry.set("deviation", std::move(deviation));
        checks.finish(entry, summary.finite && summary.norm_ok && candidate_shape_ok);
      }
      summary.cosine_ok = checks.numeric(case_id, std::string(bucket) + "/cosine_vs_official", "vector_cosine",
                                         &official, candidate, kFp32CosineMin);
      char pool_bucket[64];
      std::snprintf(pool_bucket, sizeof(pool_bucket), "pooling/mrl_%03d", dim);
      checks.numeric(case_id, pool_bucket, "layer", find_ref(pool_bucket), candidate, kFp32CosineMin);
      summary.passed = summary.finite && summary.norm_ok && summary.cosine_ok;
      if (std::isfinite(summary.cosine)) min_vector_cosine = std::min(min_vector_cosine, summary.cosine);
      vectors_json.push(make_case_vector_json(summary));

      Json result = Json::object();
      result.set("case", Json(case_id));
      result.set("dimension", Json(dim));
      Json embedding = Json::array();
      for (const float value : candidate) embedding.push(number_or_null(value));
      result.set("embedding", std::move(embedding));
      results_json.push(std::move(result));
    }
    if (const NpyArray *native_ref = find_ref("final/embedding_" + std::to_string(cfg.output_dimension))) {
      checks.numeric(case_id, "final/embedding_" + std::to_string(cfg.output_dimension), "layer", native_ref,
                     trace.native_embedding, kFp32CosineMin);
    } else {
      Json &entry = checks.begin(case_id, "final/embedding_" + std::to_string(cfg.output_dimension), "layer");
      entry.set("expected", Json("reference native embedding checkpoint present"));
      entry.set("actual", Json("missing"));
      entry.set("deviation", Json::object());
      checks.finish(entry, false);
    }
    {
      const bool ok = trace.native_embedding.size() == static_cast<std::size_t>(cfg.output_dimension);
      Json &entry = checks.begin(case_id, "native/dimension", "native_dimension");
      entry.set("expected", Json(cfg.output_dimension));
      entry.set("actual", Json(static_cast<long long>(trace.native_embedding.size())));
      entry.set("deviation", Json::object());
      checks.finish(entry, ok);
    }
    {
      const auto official_it = vectors.find(case_id + "__" + std::to_string(cfg.output_dimension));
      if (official_it != vectors.end()) {
        checks.numeric(case_id, "native/cosine_vs_official", "vector_cosine", &official_it->second,
                       trace.native_embedding, kFp32CosineMin);
      } else {
        checks.numeric(case_id, "native/cosine_vs_official", "vector_cosine", nullptr,
                       trace.native_embedding, kFp32CosineMin);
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
    Json token_ids_json = Json::array();
    for (const int id : token_ids) token_ids_json.push(Json(id));
    case_json.set("token_ids", std::move(token_ids_json));
    case_json.set("final_token_id", Json(token_ids.back()));
    if (options.chunk_size > 0) {
      const int chunk_count = (L + options.chunk_size - 1) / options.chunk_size;
      case_json.set("chunk_size", Json(options.chunk_size));
      case_json.set("chunk_count", Json(chunk_count));
      Json boundaries = Json::array();
      for (int end = options.chunk_size; end < L; end += options.chunk_size) boundaries.push(Json(end));
      boundaries.push(Json(L));
      case_json.set("chunk_boundaries", std::move(boundaries));
    }
    case_json.set("passed", Json(case_passed));
    case_json.set("min_layer_cosine", number_or_null(min_layer_cosine));
    case_json.set("min_vector_cosine", number_or_null(min_vector_cosine));
    case_json.set("layers", std::move(layers_json));
    case_json.set("vectors", std::move(vectors_json));
    cases_json.push(std::move(case_json));

    timings.set("tokenize_" + case_id + "_ms", Json(tokenize_ms));
    timings.set("forward_" + case_id + "_ms", Json(forward_ms));
  }
  if (cases_total == 0) throw Error("reference manifest contains no cases");
  timings.set("total_ms", Json(ms_since(process_start)));

  // --- Assemble report ------------------------------------------------------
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
  report.set("mode", Json("self-check"));
  report.set("status", Json(all_passed ? "passed" : "failed"));
  report.set("device", Json("cpu"));
  report.set("profile", Json(kProfile));
  report.set("ane_used", Json(false));
  report.set("formal_ane_success", Json(false));
  report.set("reference_only", Json(true));
  report.set("scope_note", Json("CPU FP32 reference path only: passing this self-check validates the CPU reference implementation against the official PyTorch vectors and is NOT a formal ANE acceleration result."));

  Json model_json = Json::object();
  model_json.set("id", Json(model_id));
  model_json.set("revision", Json(model_revision));
  model_json.set("directory", Json(options.model_dir));
  model_json.set("architectures", Json(cfg.architectures));
  model_json.set("weight_source", Json("safetensors"));
  model_json.set("source_dtype", Json("bfloat16"));
  model_json.set("compute_dtype", Json("float32"));
  model_json.set("source_read_only", Json(true));
  model_json.set("python_required", Json(false));
  model_json.set("files", std::move(model_files));
  Json config_json = Json::object();
  config_json.set("hidden_size", Json(cfg.hidden_size));
  config_json.set("num_hidden_layers", Json(cfg.num_hidden_layers));
  config_json.set("layer_types", [&] {
    Json arr = Json::array();
    for (const std::string &t : cfg.layer_types) arr.push(Json(t));
    return arr;
  }());
  config_json.set("linear_attention_layers", Json(cfg.linear_layers()));
  config_json.set("full_attention_layers", Json(cfg.full_attention_layers()));
  config_json.set("num_attention_heads", Json(cfg.num_attention_heads));
  config_json.set("num_key_value_heads", Json(cfg.num_key_value_heads));
  config_json.set("head_dim", Json(cfg.head_dim));
  config_json.set("linear_num_key_heads", Json(cfg.linear_num_key_heads));
  config_json.set("linear_num_value_heads", Json(cfg.linear_num_value_heads));
  config_json.set("linear_key_head_dim", Json(cfg.linear_key_head_dim));
  config_json.set("linear_value_head_dim", Json(cfg.linear_value_head_dim));
  config_json.set("linear_conv_kernel_dim", Json(cfg.linear_conv_kernel_dim));
  config_json.set("intermediate_size", Json(cfg.intermediate_size));
  config_json.set("rms_norm_eps", Json(static_cast<double>(cfg.rms_norm_eps)));
  config_json.set("rope_theta", Json(static_cast<double>(cfg.rope_theta)));
  config_json.set("rotary_dim", Json(cfg.rotary_dim));
  config_json.set("embedding_token_id", Json(cfg.embedding_token_id));
  config_json.set("output_dimension", Json(cfg.output_dimension));
  config_json.set("mrl_dimensions", [&] {
    Json arr = Json::array();
    for (const int d : sorted_mrl) arr.push(Json(d));
    return arr;
  }());
  config_json.set("pooling_normalization", Json(cfg.pooling_normalization));
  config_json.set("max_tokens", Json(cfg.max_tokens));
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
  ref_profile_json.set("hidden_size", Json(cfg.hidden_size));
  ref_profile_json.set("num_layers", Json(cfg.num_hidden_layers));
  ref_profile_json.set("embedding_token_id", Json(cfg.embedding_token_id));
  ref_profile_json.set("pooling_normalization", Json(cfg.pooling_normalization));
  ref_profile_json.set("mrl_dimensions", [&] {
    Json arr = Json::array();
    for (const int d : sorted_mrl) arr.push(Json(d));
    return arr;
  }());
  reference_json.set("profile", std::move(ref_profile_json));
  report.set("reference", std::move(reference_json));

  Json execution = Json::object();
  execution.set("backend", Json("cpu-reference"));
  execution.set("device", Json("cpu"));
  execution.set("linear_projection", Json("cpu-fp32-accelerate-sgemm"));
  execution.set("gdn_recurrence", Json("cpu-fp32-recurrent-state"));
  execution.set("gdn_state_dtype", Json("fp32"));
  execution.set("full_attention", Json(options.chunk_size > 0 ? "cpu-fp32-causal-gqa-kv-cache" : "cpu-fp32-causal-gqa"));
  execution.set("execution_mode", Json(options.chunk_size > 0 ? "chunked-recurrent-state" : "whole-sequence"));
  if (options.chunk_size > 0) {
    execution.set("chunk_size", Json(options.chunk_size));
    execution.set("gdn_conv_state", Json("cpu-fp32-causal-conv-history"));
    execution.set("rope_positions", Json("absolute-offset"));
  }
  execution.set("pooling", Json("cpu-bf16-prefix"));
  execution.set("tokenizer", Json("native-cpp-bpe"));
  execution.set("linear_attention_layers", Json(cfg.linear_layers()));
  execution.set("full_attention_layers", Json(cfg.full_attention_layers()));
  execution.set("ane_layers", Json(0));
  execution.set("gpu_layers", Json(0));
  execution.set("ane_used", Json(false));
  execution.set("formal_ane_success", Json(false));
  report.set("execution", std::move(execution));

  Json thresholds = Json::object();
  thresholds.set("cosine_min", Json(kFp32CosineMin));
  thresholds.set("norm_atol_bf16_prefix", Json(kNormAtolBf16Prefix));
  thresholds.set("profile", Json("fp32"));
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
  summary_text << "ghost-ane-embed self-check: WeMM-Embedding-Omni-0.9B CPU FP32 reference\n";
  summary_text << "model: " << model_id << " @ " << model_revision << "\n";
  summary_text << "source: " << options.model_dir << " (read-only)\n";
  summary_text << "device: cpu   profile: " << kProfile << "   ane_used: false   formal_ane_success: false\n";
  if (options.chunk_size > 0) summary_text << "execution_mode: chunked-recurrent-state   chunk_size: " << options.chunk_size << "\n";
  summary_text << "scope: CPU FP32 reference only; passing does not establish formal ANE acceleration.\n";
  for (const Json &case_json : report.at("cases").as_array()) {
    const std::string cid = case_json.at("case").as_string();
    summary_text << "case " << cid << ": tokens=" << case_json.at("token_count").as_int() << " "
                 << (case_json.at("passed").as_bool() ? "PASS" : "FAIL")
                 << " (min layer cosine=" << safe_text(case_json, "min_layer_cosine")
                 << ", min vector cosine=" << safe_text(case_json, "min_vector_cosine") << ")\n";
    for (const Json &v : case_json.at("vectors").as_array()) {
      summary_text << "  dim " << v.at("dimension").as_int() << ": cosine=" << safe_text(v, "cosine")
                   << " max_abs_diff=" << safe_text(v, "max_abs_diff")
                   << " l2_norm=" << safe_text(v, "l2_norm") << " "
                   << (v.at("passed").as_bool() ? "PASS" : "FAIL") << "\n";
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
        if (const Json *norm = dev->find("norm_abs_error"); norm != nullptr && norm->is_number()) {
          line << " norm_abs_error=" << format_number(norm->as_number());
        }
        if (const Json *reason = dev->find("reason"); reason != nullptr && reason->is_string()) {
          line << " reason=\"" << reason->as_string() << "\"";
        }
      }
      summary_text << line.str() << "\n";
    }
  }
  summary_text << "self-check " << (all_passed ? "PASSED" : "FAILED") << ": " << checks_passed << "/" << checks_total
               << " checks passed, " << checks_failed << " failed across " << cases_passed << "/" << cases_total
               << " cases (CPU FP32 reference only; formal_ane_success=false)\n";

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

int run_self_check(const SelfCheckOptions &options) {
  try {
    return run_impl(options);
  } catch (const std::exception &error) {
    std::fprintf(stderr, "ghost-ane-embed: self-check failed: %s\n", error.what());
    return 2;
  }
}

}  // namespace ghostane
