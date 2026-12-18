#include "self_check.h"

#include <mach-o/dyld.h>
#include <sys/stat.h>
#include <unistd.h>
#include <pwd.h>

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
#include "coreml_cache.h"
#include "gemma_embedding.h"
#include "gemma_safetensors_converter.h"
#include "model_metadata.h"
#include "tokenizer.h"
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
// T12: EmbeddingGemma 2 Core ML offline self-check thresholds. Gemma is a
// high-precision source (FP16 ML Program + BF16 external embedding table), so
// the common FP16-vs-official threshold is cosine >= 0.999.
constexpr double kGemmaFp16CosineMin = 0.999;
constexpr double kGemmaNormalizedNormAtol = 1e-5;
constexpr double kGemmaRawNormAtol = 0.005;
constexpr const char *kGemmaModelId = "google/embeddinggemma-2";
constexpr const char *kGemmaReferenceDirName = "google-embeddinggemma-2";
constexpr const char *kGemmaReferenceProfile = "official-pytorch-fp32-cpu";
constexpr const char *kGemmaTokenBucket = "embed_64";
constexpr const char *kGemmaDevice = "coreml-cpuAndNeuralEngine";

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
  std::string profile = kProfile;  // cpu-fp32-reference for T20; fp16 for T12 Gemma
  std::vector<Json> checks;
  bool all_passed = true;

  Json &begin(const std::string &case_id, const std::string &bucket, const std::string &kind) {
    Json entry = Json::object();
    entry.set("model", Json(model_id));
    entry.set("case", Json(case_id));
    entry.set("bucket", Json(std::string(bucket)));
    entry.set("profile", Json(profile));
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
  bool numeric_values(const std::string &case_id, const std::string &bucket, const std::string &kind,
                      const std::vector<float> *reference, const std::vector<float> &candidate, double threshold) {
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

  // WeMM overload: comparisons against NPZ reference arrays.
  bool numeric(const std::string &case_id, const std::string &bucket, const std::string &kind,
               const NpyArray *reference, const std::vector<float> &candidate, double threshold) {
    return numeric_values(case_id, bucket, kind, reference == nullptr ? nullptr : &reference->values,
                          candidate, threshold);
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


// ---------------------------------------------------------------------------
// T12: EmbeddingGemma 2 Core ML offline golden-vector self-check
// ---------------------------------------------------------------------------

bool is_gemma_self_check_directory(const std::string &model_dir) {
  if (!dir_exists(model_dir)) return false;
  if (dir_exists(model_dir + "/EmbeddingGemma2Text.mlpackage")) return true;
  return looks_like_gemma_safetensors_directory(model_dir);
}

// Resolves the Gemma golden reference directory (manifest.json + cases.json +
// mrl_manifest.json + mrl_cases.json). Mirrors resolve_reference_dir for WeMM.
std::string resolve_gemma_reference_dir(const std::string &explicit_dir) {
  auto valid = [](const std::string &dir) {
    return dir_exists(dir) && file_exists(dir + "/manifest.json") && file_exists(dir + "/cases.json");
  };
  if (!explicit_dir.empty()) {
    if (valid(explicit_dir)) return explicit_dir;
    const std::string nested = explicit_dir + "/" + kGemmaReferenceDirName;
    if (valid(nested)) return nested;
    throw Error("Gemma reference directory '" + explicit_dir +
                "' does not contain manifest.json and cases.json (golden reference artifacts missing)");
  }
  const std::string exe_dir = parent_dir(executable_path());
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
        root + "/tools/gemma_embedding_reference/references/" + kGemmaReferenceDirName;
    if (std::find(tried.begin(), tried.end(), candidate) == tried.end()) {
      tried.push_back(candidate);
      if (valid(candidate)) return candidate;
    }
  }
  std::string message = "Gemma reference directory not found; pass --reference-dir <dir>. Tried:";
  for (const std::string &path : tried) message += "\n  " + path;
  throw Error(message);
}

std::vector<float> gemma_parse_float_vector(const Json &value, const std::string &what) {
  if (!value.is_array()) throw Error(what + " is not an array");
  std::vector<float> out;
  out.reserve(value.as_array().size());
  for (const Json &item : value.as_array()) {
    if (!item.is_number()) throw Error(what + " contains a non-number element");
    // JSON numbers such as 1e999 parse to +/-inf; keep them so the numeric
    // checks report a non-finite reference (exit 1) instead of silently
    // treating the golden file as malformed configuration (exit 2).
    out.push_back(static_cast<float>(item.as_number()));
  }
  return out;
}

std::vector<long long> gemma_parse_token_ids(const Json &value, const std::string &what) {
  if (!value.is_array()) throw Error(what + " is not an array");
  std::vector<long long> out;
  out.reserve(value.as_array().size());
  for (const Json &item : value.as_array()) {
    if (!item.is_number()) throw Error(what + " contains a non-number token id");
    const double number = item.as_number();
    if (!std::isfinite(number) || number != std::floor(number) || number < -9.0e15 || number > 9.0e15) {
      throw Error(what + " contains a non-integer token id");
    }
    out.push_back(static_cast<long long>(number));
  }
  return out;
}

Json gemma_ids_json(const std::vector<long long> &ids) {
  Json arr = Json::array();
  for (const long long id : ids) arr.push(Json(id));
  return arr;
}

Json gemma_int_ids_json(const std::vector<int64_t> &ids) {
  Json arr = Json::array();
  for (const int64_t id : ids) arr.push(Json(static_cast<long long>(id)));
  return arr;
}

// Per-bucket MRL vector summary for the Gemma report. Shares the same field
// vocabulary as the WeMM make_case_vector_json but uses the FP16-source
// threshold (0.999) and the normalized-output norm tolerance (1e-5).
Json make_gemma_vector_json(const CaseVectorSummary &v) {
  Json entry = Json::object();
  char bucket[64];
  std::snprintf(bucket, sizeof(bucket), "mrl/%03d", v.dimension);
  entry.set("bucket", Json(std::string(bucket)));
  entry.set("token_bucket", Json(kGemmaTokenBucket));
  entry.set("dimension", Json(v.dimension));
  entry.set("cosine", number_or_null(v.cosine));
  entry.set("threshold", Json(kGemmaFp16CosineMin));
  entry.set("max_abs_diff", number_or_null(v.max_abs_diff));
  entry.set("l2_norm", number_or_null(v.l2_norm));
  entry.set("l2_norm_abs_error", number_or_null(v.norm_abs_error));
  entry.set("norm_tolerance", Json(kGemmaNormalizedNormAtol));
  entry.set("finite", Json(v.finite));
  entry.set("norm_ok", Json(v.norm_ok));
  entry.set("cosine_ok", Json(v.cosine_ok));
  entry.set("passed", Json(v.passed));
  return entry;
}

struct GemmaGoldenCase {
  std::string id;
  std::string input;
  std::string input_type = "raw";
  std::vector<long long> token_ids;
  int token_count = 0;
  std::vector<float> embedding;  // native 768-dimensional official vector
};

int run_gemma_self_check_impl(const SelfCheckOptions &options) {
  const auto process_start = std::chrono::steady_clock::now();
  if (options.model_dir.empty()) throw Error("--self-check requires -m/--model <model-dir>");
  if (!dir_exists(options.model_dir)) {
    throw Error("model directory does not exist: '" + options.model_dir + "'");
  }
  if (options.ane_segment) {
    throw Error("option '--ane-segment' is only supported for WeMM-Embedding-Omni-0.9B model directories; "
                "Gemma uses the Core ML self-check path");
  }
  if (options.chunk_size != 0) {
    throw Error("option '--chunk-size' is only supported for the WeMM CPU reference self-check; "
                "Gemma uses the Core ML self-check path");
  }

  // --- Resolve and validate the external golden reference set --------------
  const std::string reference_dir = resolve_gemma_reference_dir(options.reference_dir);
  for (const char *name : {"manifest.json", "cases.json", "mrl_manifest.json", "mrl_cases.json"}) {
    if (!file_exists(reference_dir + "/" + name)) {
      throw Error("Gemma reference directory '" + reference_dir +
                  "' is missing required golden file '" + name + "'");
    }
  }
  const std::string manifest_text = read_text_file(reference_dir + "/manifest.json");
  const std::string cases_text = read_text_file(reference_dir + "/cases.json");
  const std::string mrl_manifest_text = read_text_file(reference_dir + "/mrl_manifest.json");
  const std::string mrl_cases_text = read_text_file(reference_dir + "/mrl_cases.json");
  auto parse_reference_json = [](const std::string &text, const std::string &name) {
    try {
      return Json::parse(text);
    } catch (const std::exception &error) {
      throw Error("invalid Gemma reference " + name + ": " + std::string(error.what()));
    }
  };
  const Json manifest = parse_reference_json(manifest_text, "manifest.json");
  const Json cases_doc = parse_reference_json(cases_text, "cases.json");
  const Json mrl_manifest = parse_reference_json(mrl_manifest_text, "mrl_manifest.json");
  const Json mrl_cases_doc = parse_reference_json(mrl_cases_text, "mrl_cases.json");

  auto doc_model_id = [](const Json &doc) -> std::string {
    const Json *model = doc.find("model");
    if (model == nullptr || !model->is_object()) return {};
    const Json *id = model->find("id");
    return id != nullptr && id->is_string() ? id->as_string() : std::string();
  };
  if (!manifest.contains("model") || !manifest.at("model").is_object() || !manifest.contains("reference") ||
      !manifest.at("reference").is_object() || !manifest.contains("cases") || !manifest.at("cases").is_array()) {
    throw Error("Gemma reference manifest is missing model/reference/cases");
  }
  const std::string model_id = doc_model_id(manifest);
  if (model_id != kGemmaModelId) {
    throw Error("Gemma reference directory '" + reference_dir + "' belongs to model '" + model_id +
                "', expected '" + kGemmaModelId + "'");
  }
  const Json &manifest_model = manifest.at("model");
  const std::string model_revision =
      manifest_model.contains("revision") ? manifest_model.at("revision").as_string() : std::string();
  const std::string reference_profile = manifest.at("reference").contains("profile")
                                           ? manifest.at("reference").at("profile").as_string()
                                           : std::string(kGemmaReferenceProfile);
  const std::string reference_precision =
      manifest.at("reference").contains("precision") ? manifest.at("reference").at("precision").as_string()
                                                     : std::string();
  if (cases_doc.contains("model") && !doc_model_id(cases_doc).empty() && doc_model_id(cases_doc) != kGemmaModelId) {
    throw Error("Gemma reference cases.json belongs to model '" + doc_model_id(cases_doc) + "', expected '" +
                kGemmaModelId + "'");
  }
  if (!cases_doc.contains("cases") || !cases_doc.at("cases").is_array()) {
    throw Error("Gemma reference cases.json is missing cases array");
  }
  std::vector<GemmaGoldenCase> golden_cases;
  std::set<std::string> seen_case_ids;
  for (const Json &item : cases_doc.at("cases").as_array()) {
    if (!item.is_object() || !item.contains("id") || !item.at("id").is_string() || item.at("id").as_string().empty()) {
      throw Error("Gemma reference cases.json contains a case without a valid id");
    }
    GemmaGoldenCase golden;
    golden.id = item.at("id").as_string();
    if (!seen_case_ids.insert(golden.id).second) {
      throw Error("Gemma reference cases.json contains duplicate case id '" + golden.id + "'");
    }
    if (!item.contains("input") || !item.at("input").is_string()) {
      throw Error("Gemma reference case '" + golden.id + "' is missing input text");
    }
    golden.input = item.at("input").as_string();
    if (item.contains("input_type")) {
      if (!item.at("input_type").is_string() || item.at("input_type").as_string() != "raw") {
        throw Error("unsupported Gemma reference input_type for case '" + golden.id + "' (expected raw)");
      }
      golden.input_type = item.at("input_type").as_string();
    }
    if (!item.contains("token_ids")) throw Error("Gemma reference case '" + golden.id + "' is missing token_ids");
    golden.token_ids = gemma_parse_token_ids(item.at("token_ids"), "Gemma reference case '" + golden.id + "' token_ids");
    golden.token_count = item.contains("token_count") && item.at("token_count").is_number()
                             ? item.at("token_count").as_int()
                             : static_cast<int>(golden.token_ids.size());
    if (!item.contains("embedding")) throw Error("Gemma reference case '" + golden.id + "' is missing embedding");
    golden.embedding = gemma_parse_float_vector(item.at("embedding"), "Gemma reference case '" + golden.id + "' embedding");
    golden_cases.push_back(std::move(golden));
  }
  if (golden_cases.empty()) throw Error("Gemma reference cases.json contains no cases");
  if (manifest.at("cases").as_array().size() != golden_cases.size()) {
    throw Error("Gemma reference manifest lists " + std::to_string(manifest.at("cases").as_array().size()) +
                " cases but cases.json has " + std::to_string(golden_cases.size()));
  }

  if (!mrl_manifest.contains("model") || !mrl_manifest.at("model").is_object() ||
      !mrl_manifest.contains("dimensions") || !mrl_manifest.at("dimensions").is_array() ||
      !mrl_manifest.contains("cases") || !mrl_manifest.at("cases").is_array()) {
    throw Error("Gemma MRL reference manifest is missing model/dimensions/cases");
  }
  if (doc_model_id(mrl_manifest) != kGemmaModelId) {
    throw Error("Gemma MRL reference manifest belongs to model '" + doc_model_id(mrl_manifest) + "', expected '" +
                kGemmaModelId + "'");
  }
  std::vector<int> reference_dims;
  for (const Json &dim : mrl_manifest.at("dimensions").as_array()) {
    if (!dim.is_number()) throw Error("Gemma MRL reference dimensions must be integers");
    reference_dims.push_back(static_cast<int>(dim.as_int64()));
  }
  std::sort(reference_dims.begin(), reference_dims.end());
  reference_dims.erase(std::unique(reference_dims.begin(), reference_dims.end()), reference_dims.end());
  if (reference_dims.empty()) throw Error("Gemma MRL reference manifest lists no dimensions");

  if (mrl_cases_doc.contains("model") && !doc_model_id(mrl_cases_doc).empty() &&
      doc_model_id(mrl_cases_doc) != kGemmaModelId) {
    throw Error("Gemma MRL reference cases.json belongs to model '" + doc_model_id(mrl_cases_doc) + "', expected '" +
                kGemmaModelId + "'");
  }
  if (!mrl_cases_doc.contains("cases") || !mrl_cases_doc.at("cases").is_array()) {
    throw Error("Gemma MRL reference cases.json is missing cases array");
  }
  std::map<std::string, std::map<int, std::vector<float>>> mrl_embeddings;
  for (const Json &item : mrl_cases_doc.at("cases").as_array()) {
    if (!item.is_object() || !item.contains("id") || !item.at("id").is_string()) {
      throw Error("Gemma MRL reference cases.json contains a case without a valid id");
    }
    const std::string id = item.at("id").as_string();
    if (!item.contains("mrl_embeddings") || !item.at("mrl_embeddings").is_object()) {
      throw Error("Gemma MRL reference case '" + id + "' is missing mrl_embeddings");
    }
    for (const auto &entry : item.at("mrl_embeddings").as_object()) {
      const int dim = approx_int(entry.first);
      if (dim <= 0) throw Error("invalid MRL dimension key '" + entry.first + "' for case '" + id + "'");
      mrl_embeddings[id][dim] = gemma_parse_float_vector(entry.second, "Gemma MRL reference case '" + id + "' dimension " + std::to_string(dim));
    }
  }
  for (const GemmaGoldenCase &golden : golden_cases) {
    const auto mrl_it = mrl_embeddings.find(golden.id);
    if (mrl_it == mrl_embeddings.end()) {
      throw Error("Gemma MRL reference cases.json is missing case '" + golden.id + "'");
    }
    for (const int dim : reference_dims) {
      if (mrl_it->second.find(dim) == mrl_it->second.end()) {
        throw Error("Gemma MRL reference is missing dimension " + std::to_string(dim) + " for case '" + golden.id + "'");
      }
    }
  }

  // --- Load the real Core ML engine through the shared production path -----
  CacheDirInputs cache_inputs;
  cache_inputs.cli_cache_dir = options.cache_dir;
  if (const char *env = std::getenv("GHOST_ANE_EMBED_CACHE_DIR"); env != nullptr && *env != '\0') {
    cache_inputs.env_cache_dir = env;
  }
  if (const char *home = std::getenv("HOME"); home != nullptr && *home != '\0') cache_inputs.home = home;
  if (const passwd *entry = ::getpwuid(::getuid()); entry != nullptr && entry->pw_dir != nullptr) {
    cache_inputs.passwd_home = entry->pw_dir;
  }
  const CacheDirResolution cache_resolution = resolve_cache_directory(cache_inputs);
  GemmaEmbeddingOptions gemma_options;
  gemma_options.model_dir = options.model_dir;
  gemma_options.cache_dir = cache_resolution.path;
  gemma_options.quant = AneQuantMode::kOriginal;
  std::string load_error;
  const auto load_start = std::chrono::steady_clock::now();
  const std::shared_ptr<const GemmaEmbeddingEngine> engine = GemmaEmbeddingEngine::load(gemma_options, &load_error);
  const double model_load_ms = ms_since(load_start);
  if (!engine) throw Error("failed to load EmbeddingGemma 2 Core ML model: " + load_error);
  const ModelMetadata &metadata = engine->metadata();
  const GemmaEmbeddingInfo &info = engine->info();
  const GemmaTokenizer *tokenizer = engine->tokenizer();
  if (tokenizer == nullptr) throw Error("Gemma Core ML engine did not provide a tokenizer");

  std::vector<int> model_dims;
  for (const std::size_t dim : metadata.mrl_dimensions) model_dims.push_back(static_cast<int>(dim));
  std::sort(model_dims.begin(), model_dims.end());
  model_dims.erase(std::unique(model_dims.begin(), model_dims.end()), model_dims.end());
  if (model_dims != reference_dims) {
    auto join = [](const std::vector<int> &values) {
      std::string out;
      for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) out += ",";
        out += std::to_string(values[i]);
      }
      return out;
    };
    throw Error("model/reference MRL dimensions mismatch: model advertises [" + join(model_dims) +
                "], reference provides [" + join(reference_dims) + "]");
  }

  const std::string profile_string = metadata.profile.empty() ? std::string("fp16") : metadata.profile;
  const std::string requested_quant = metadata.requested_quant.empty() ? std::string("original") : metadata.requested_quant;
  const std::string effective_profile = metadata.effective_profile.empty() ? profile_string : metadata.effective_profile;
  const bool ane_used = metadata.compute_units.find("NeuralEngine") != std::string::npos &&
                        info.compute_plan_neural_engine_ops > 0;
  const std::string device_string = ane_used ? std::string(kGemmaDevice) : std::string("coreml-cpu");
  const std::string weight_source = info.gguf_mode
                                        ? std::string("gemma-gguf")
                                        : (info.raw_safetensors_mode ? std::string("gemma-safetensors")
                                                                     : std::string("coreml-mlpackage"));

  Json model_files = Json::object();
  const bool generated_source = info.raw_safetensors_mode || info.gguf_mode;
  const std::string weight_root = generated_source ? parent_dir(info.cache_manifest_path) : options.model_dir;
  for (const auto &entry : metadata.weight_source_files) {
    const std::string full = weight_root + "/" + entry.first;
    Json record = Json::object();
    record.set("sha256", Json(file_exists(full) ? sha256_file(full) : entry.second));
    record.set("bytes", Json(static_cast<long long>(file_exists(full) ? file_size_bytes(full) : 0)));
    model_files.set(entry.first, std::move(record));
  }

  CheckContext checks;
  checks.model_id = model_id;
  checks.profile = profile_string;

  Json cases_json = Json::array();
  Json results_json = Json::array();
  Json timings = Json::object();
  timings.set("model_load_ms", Json(model_load_ms));
  timings.set("cache_validate_ms", Json(info.cache_validate_ms));
  timings.set("cache_compile_ms", Json(info.cache_compile_ms));
  timings.set("cache_load_ms", Json(info.cache_load_ms));
  timings.set("cache_total_ms", Json(info.cache_total_ms));
  timings.set("conversion_ms", Json(info.conversion_ms));
  int cases_total = 0;
  int cases_passed = 0;

  for (const GemmaGoldenCase &golden : golden_cases) {
    ++cases_total;
    const std::string case_id = golden.id;
    const std::size_t case_check_start = checks.checks.size();
    const auto tokenize_start = std::chrono::steady_clock::now();
    const std::vector<int64_t> actual_ids = tokenizer->encode(golden.input, TokenizeOptions{});
    const double tokenize_ms = ms_since(tokenize_start);
    const std::vector<long long> actual_long_ids(actual_ids.begin(), actual_ids.end());

    {
      Json &entry = checks.begin(case_id, "embed_64/tokenization/input_ids", "tokenization");
      entry.set("expected", gemma_ids_json(golden.token_ids));
      entry.set("actual", gemma_int_ids_json(actual_ids));
      Json deviation = Json::object();
      bool ok = actual_long_ids.size() == golden.token_ids.size();
      std::size_t first_diff = std::numeric_limits<std::size_t>::max();
      if (!ok) {
        first_diff = std::min(actual_long_ids.size(), golden.token_ids.size());
      } else {
        for (std::size_t i = 0; i < actual_long_ids.size(); ++i) {
          if (actual_long_ids[i] != golden.token_ids[i]) {
            ok = false;
            first_diff = i;
            break;
          }
        }
      }
      if (!ok) {
        deviation.set("reason", Json("tokenization mismatch: first difference at index " + std::to_string(first_diff)));
        deviation.set("expected_token_count", Json(static_cast<long long>(golden.token_ids.size())));
        deviation.set("actual_token_count", Json(static_cast<long long>(actual_long_ids.size())));
        if (first_diff < actual_long_ids.size() && first_diff < golden.token_ids.size()) {
          deviation.set("expected_token_id", Json(golden.token_ids[first_diff]));
          deviation.set("actual_token_id", Json(actual_long_ids[first_diff]));
        }
      }
      entry.set("deviation", std::move(deviation));
      checks.finish(entry, ok);
    }

    const auto embed_start = std::chrono::steady_clock::now();
    EmbeddingVector vector;
    std::string embed_error;
    const EmbedResultKind embed_kind = engine->embed_raw_text(golden.input, &vector, &embed_error);
    const double embed_ms = ms_since(embed_start);

    bool raw_finite = false;
    double raw_l2_norm = std::numeric_limits<double>::quiet_NaN();
    double raw_norm_error = std::numeric_limits<double>::quiet_NaN();
    double min_vector_cosine = std::numeric_limits<double>::quiet_NaN();
    bool have_vector_cosine = false;
    Json vectors_json = Json::array();

    if (embed_kind != EmbedResultKind::kOk) {
      Json &entry = checks.begin(case_id, "embed_64/inference", "inference");
      entry.set("expected", Json("Core ML embed_64 inference returns a finite embedding"));
      entry.set("actual", Json(embed_error));
      Json deviation = Json::object();
      deviation.set("reason", Json(embed_error.empty() ? "Core ML embed_64 inference failed" : embed_error));
      entry.set("deviation", std::move(deviation));
      checks.finish(entry, false);
    } else {
      const std::vector<float> &raw = vector.values;
      raw_finite = !raw.empty() && all_finite(raw);
      const bool raw_shape_ok = raw.size() == metadata.default_dimensions;
      if (raw_shape_ok) {
        raw_l2_norm = l2_norm(raw);
        raw_norm_error = std::fabs(raw_l2_norm - 1.0);
      }
      const bool raw_norm_ok = raw_shape_ok && raw_finite && std::isfinite(raw_l2_norm) &&
                               std::isfinite(raw_norm_error) && raw_norm_error <= kGemmaRawNormAtol;
      {
        Json &entry = checks.begin(case_id, "embed_64/raw/finite_unit_norm", "vector_norm");
        char expected[192];
        std::snprintf(expected, sizeof(expected), "finite, dimension %zu, |v|=1 +/- %.3f",
                      metadata.default_dimensions, kGemmaRawNormAtol);
        entry.set("expected", Json(std::string(expected)));
        entry.set("actual", number_or_null(raw_l2_norm));
        entry.set("finite", Json(raw_finite));
        entry.set("size_match", Json(raw_shape_ok));
        entry.set("l2_norm", number_or_null(raw_l2_norm));
        entry.set("norm_abs_error", number_or_null(raw_norm_error));
        entry.set("threshold", Json(kGemmaRawNormAtol));
        Json deviation = Json::object();
        deviation.set("norm_abs_error", number_or_null(raw_norm_error));
        if (!raw_finite) {
          deviation.set("reason", Json("candidate contains non-finite values"));
        } else if (!raw_shape_ok) {
          deviation.set("reason", Json("shape/dimension mismatch"));
        } else if (!raw_norm_ok) {
          deviation.set("reason", Json("raw Core ML output L2 norm outside tolerance"));
        }
        entry.set("deviation", std::move(deviation));
        checks.finish(entry, raw_shape_ok && raw_finite && raw_norm_ok);
      }

      std::vector<float> native_candidate;
      std::string native_norm_error;
      const bool native_norm_returned = normalize_mrl(raw, metadata.default_dimensions, &native_candidate, &native_norm_error);
      if (!native_norm_returned) native_candidate.clear();

      const auto mrl_it = mrl_embeddings.find(case_id);
      for (const int dim : reference_dims) {
        std::vector<float> candidate;
        std::string normalize_error;
        const bool norm_returned = normalize_mrl(raw, static_cast<std::size_t>(dim), &candidate, &normalize_error);
        if (!norm_returned) candidate.clear();
        const bool candidate_finite = !candidate.empty() && all_finite(candidate);
        const bool candidate_shape_ok = candidate.size() == static_cast<std::size_t>(dim);
        double l2 = std::numeric_limits<double>::quiet_NaN();
        double norm_abs_error = std::numeric_limits<double>::quiet_NaN();
        if (candidate_shape_ok) {
          l2 = l2_norm(candidate);
          norm_abs_error = std::fabs(l2 - 1.0);
        }
        const bool norm_ok = candidate_shape_ok && candidate_finite && std::isfinite(l2) &&
                             std::isfinite(norm_abs_error) && norm_abs_error <= kGemmaNormalizedNormAtol;
        char bucket[128];
        std::snprintf(bucket, sizeof(bucket), "embed_64/mrl/%03d", dim);
        {
          Json &entry = checks.begin(case_id, std::string(bucket) + "/finite_unit_norm", "vector_norm");
          char expected[192];
          std::snprintf(expected, sizeof(expected), "finite, dimension %d, |v|=1 +/- %.6g", dim, kGemmaNormalizedNormAtol);
          entry.set("expected", Json(std::string(expected)));
          entry.set("actual", number_or_null(l2));
          entry.set("finite", Json(candidate_finite));
          entry.set("size_match", Json(candidate_shape_ok));
          entry.set("l2_norm", number_or_null(l2));
          entry.set("norm_abs_error", number_or_null(norm_abs_error));
          entry.set("threshold", Json(kGemmaNormalizedNormAtol));
          Json deviation = Json::object();
          deviation.set("norm_abs_error", number_or_null(norm_abs_error));
          if (!norm_returned) {
            deviation.set("reason", Json(normalize_error.empty() ? "cannot normalize candidate vector" : normalize_error));
          } else if (!candidate_finite) {
            deviation.set("reason", Json("candidate contains non-finite values"));
          } else if (!candidate_shape_ok) {
            deviation.set("reason", Json("shape/dimension mismatch"));
          } else if (!norm_ok) {
            deviation.set("reason", Json("normalized L2 norm outside tolerance"));
          }
          entry.set("deviation", std::move(deviation));
          checks.finish(entry, norm_ok);
        }
        const std::vector<float> &official = mrl_it->second.at(dim);
        const bool cosine_ok = checks.numeric_values(case_id, std::string(bucket) + "/cosine_vs_official", "vector_cosine",
                                                    &official, candidate, kGemmaFp16CosineMin);
        CaseVectorSummary summary;
        summary.dimension = dim;
        summary.finite = candidate_finite;
        if (candidate.size() == official.size()) {
          summary.cosine = cosine_similarity(candidate, official);
          summary.max_abs_diff = max_abs_diff(candidate, official);
        }
        if (candidate_shape_ok) {
          summary.l2_norm = l2;
          summary.norm_abs_error = norm_abs_error;
        }
        summary.norm_ok = norm_ok;
        summary.cosine_ok = cosine_ok;
        summary.passed = summary.finite && norm_ok && cosine_ok;
        if (std::isfinite(summary.cosine)) {
          if (!have_vector_cosine) min_vector_cosine = summary.cosine;
          else min_vector_cosine = std::min(min_vector_cosine, summary.cosine);
          have_vector_cosine = true;
        }
        vectors_json.push(make_gemma_vector_json(summary));

        Json result = Json::object();
        result.set("case", Json(case_id));
        result.set("dimension", Json(dim));
        Json embedding = Json::array();
        for (const float value : candidate) embedding.push(number_or_null(value));
        result.set("embedding", std::move(embedding));
        results_json.push(std::move(result));
      }
      checks.numeric_values(case_id, "embed_64/native/cosine_vs_official", "vector_cosine", &golden.embedding,
                            native_candidate, kGemmaFp16CosineMin);
    }

    bool case_passed = true;
    for (std::size_t i = case_check_start; i < checks.checks.size(); ++i) {
      const Json *passed = checks.checks[i].find("passed");
      if (passed == nullptr || !passed->is_bool() || !passed->as_bool()) case_passed = false;
    }
    if (case_passed) ++cases_passed;

    Json case_json = Json::object();
    case_json.set("case", Json(case_id));
    case_json.set("input", Json(golden.input));
    case_json.set("input_type", Json(golden.input_type));
    case_json.set("token_bucket", Json(kGemmaTokenBucket));
    case_json.set("token_bucket_tokens", Json(static_cast<long long>(metadata.bucket_tokens)));
    case_json.set("token_count", Json(static_cast<long long>(actual_ids.size())));
    case_json.set("expected_token_count", Json(golden.token_count));
    case_json.set("token_ids", gemma_int_ids_json(actual_ids));
    case_json.set("expected_token_ids", gemma_ids_json(golden.token_ids));
    case_json.set("raw_finite", Json(raw_finite));
    case_json.set("raw_l2_norm", number_or_null(raw_l2_norm));
    case_json.set("raw_l2_norm_abs_error", number_or_null(raw_norm_error));
    case_json.set("raw_norm_tolerance", Json(kGemmaRawNormAtol));
    case_json.set("passed", Json(case_passed));
    case_json.set("min_vector_cosine", number_or_null(min_vector_cosine));
    case_json.set("vectors", std::move(vectors_json));
    cases_json.push(std::move(case_json));

    timings.set("tokenize_" + case_id + "_ms", Json(tokenize_ms));
    timings.set("embed_" + case_id + "_ms", Json(embed_ms));
  }
  timings.set("total_ms", Json(ms_since(process_start)));

  Json failures_json = Json::array();
  for (const Json &check : checks.checks) {
    const Json *passed = check.find("passed");
    if (passed != nullptr && passed->is_bool() && !passed->as_bool()) failures_json.push(check);
  }
  const int checks_total = static_cast<int>(checks.checks.size());
  const int checks_failed = static_cast<int>(failures_json.as_array().size());
  const int checks_passed = checks_total - checks_failed;
  const bool all_passed = checks.all_passed && cases_passed == cases_total;

  // --- Assemble the structured report ---------------------------------------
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
  report.set("device", Json(device_string));
  report.set("profile", Json(profile_string));
  report.set("requested_quant", Json(requested_quant));
  report.set("effective_profile", Json(effective_profile));
  report.set("source_dtype", Json(metadata.source_dtype));
  report.set("weight_conversion", Json(metadata.weight_conversion));
  report.set("ane_used", Json(ane_used));
  report.set("formal_ane_success", Json(false));
  report.set("reference_only", Json(false));
  report.set("offline_self_check", Json(true));
  report.set("scope_note", Json("Offline EmbeddingGemma 2 Core ML golden-vector self-check: executes the same fp16 ML Program text trunk (embed_64) with Core ML compute units cpuAndNeuralEngine as the service and validates finite values, L2 normalization, tokenization and per-bucket cosine against official PyTorch golden vectors. Passing validates this offline model numerics path only and does not establish formal service readiness or runtime ANE occupancy (external hardware trace not collected)."));

  Json model_json = Json::object();
  model_json.set("id", Json(model_id));
  model_json.set("name", Json(metadata.model));
  model_json.set("revision", Json(model_revision));
  model_json.set("directory", Json(options.model_dir));
  model_json.set("weight_source", Json(weight_source));
  model_json.set("source_dtype", Json(metadata.source_dtype));
  model_json.set("compute_dtype", Json(profile_string));
  model_json.set("profile", Json(profile_string));
  model_json.set("effective_profile", Json(effective_profile));
  model_json.set("requested_quant", Json(requested_quant));
  model_json.set("weight_conversion", Json(metadata.weight_conversion));
  model_json.set("compute_units", Json(metadata.compute_units));
  model_json.set("function", Json(metadata.function_name));
  model_json.set("bucket_tokens", Json(static_cast<long long>(metadata.bucket_tokens)));
  model_json.set("context_length", Json(static_cast<long long>(metadata.context_length)));
  {
    Json modalities = Json::array();
    for (const std::string &m : metadata.modalities) modalities.push(Json(m));
    model_json.set("modalities", std::move(modalities));
    Json scope_modalities = Json::array();
    scope_modalities.push(Json("text"));
    model_json.set("self_check_modalities", std::move(scope_modalities));
  }
  {
    Json dims = Json::array();
    for (const int dim : reference_dims) dims.push(Json(dim));
    model_json.set("mrl_dimensions", std::move(dims));
    model_json.set("default_dimensions", Json(static_cast<long long>(metadata.default_dimensions)));
  }
  model_json.set("normalization", Json(metadata.normalization));
  model_json.set("source_read_only", Json(true));
  model_json.set("python_required", Json(false));
  model_json.set("source_fingerprint_sha256", Json(info.cache_source_fingerprint));
  model_json.set("weight_source_sha256", Json(metadata.weight_source_sha256));
  Json tokenizer_json = Json::object();
  tokenizer_json.set("vocab_size", Json(static_cast<long long>(tokenizer->vocabulary_size())));
  tokenizer_json.set("merges", Json(static_cast<long long>(tokenizer->merge_count())));
  tokenizer_json.set("added_tokens", Json(static_cast<long long>(tokenizer->added_token_count())));
  model_json.set("tokenizer", std::move(tokenizer_json));
  model_json.set("files", std::move(model_files));
  report.set("model", std::move(model_json));

  Json reference_json = Json::object();
  reference_json.set("directory", Json(reference_dir));
  reference_json.set("manifest_sha256", Json(sha256_bytes(manifest_text)));
  reference_json.set("cases_json_sha256", Json(sha256_bytes(cases_text)));
  reference_json.set("mrl_manifest_sha256", Json(sha256_bytes(mrl_manifest_text)));
  reference_json.set("mrl_cases_json_sha256", Json(sha256_bytes(mrl_cases_text)));
  reference_json.set("model_id", Json(model_id));
  reference_json.set("model_revision", Json(model_revision));
  reference_json.set("profile", Json(reference_profile));
  reference_json.set("precision", Json(reference_precision));
  reference_json.set("runtime", manifest.at("reference"));
  reference_json.set("dimensions", [&] {
    Json arr = Json::array();
    for (const int dim : reference_dims) arr.push(Json(dim));
    return arr;
  }());
  reference_json.set("cases_total", Json(static_cast<long long>(golden_cases.size())));
  report.set("reference", std::move(reference_json));

  Json execution = Json::object();
  execution.set("backend", Json("coreml"));
  execution.set("device", Json(device_string));
  execution.set("compute_units", Json(metadata.compute_units));
  execution.set("function", Json(metadata.function_name));
  execution.set("bucket_tokens", Json(static_cast<long long>(metadata.bucket_tokens)));
  execution.set("token_buckets", [&] {
    Json arr = Json::array();
    arr.push(Json(kGemmaTokenBucket));
    return arr;
  }());
  execution.set("mrl_dimensions", [&] {
    Json arr = Json::array();
    for (const int dim : reference_dims) arr.push(Json(dim));
    return arr;
  }());
  execution.set("requested_quant", Json(requested_quant));
  execution.set("profile", Json(profile_string));
  execution.set("effective_profile", Json(effective_profile));
  execution.set("source_dtype", Json(metadata.source_dtype));
  execution.set("weight_conversion", Json(metadata.weight_conversion));
  execution.set("compute_plan_ops", Json(static_cast<long long>(info.compute_plan_ops)));
  execution.set("compute_plan_neural_engine_ops", Json(static_cast<long long>(info.compute_plan_neural_engine_ops)));
  execution.set("compute_plan_neural_engine_weight", Json(info.compute_plan_neural_engine_weight));
  execution.set("compute_plan_unassigned_ops", Json(static_cast<long long>(info.compute_plan_unassigned_ops)));
  execution.set("compute_plan_unassigned_weight", Json(info.compute_plan_unassigned_weight));
  execution.set("compute_plan_summary", Json(info.compute_plan_summary));
  execution.set("ane_used", Json(ane_used));
  execution.set("formal_ane_success", Json(false));
  execution.set("runtime_ane_trace_collected", Json(false));
  execution.set("scope", Json("offline-gemma-text-trunk"));
  report.set("execution", std::move(execution));

  Json cache_json = Json::object();
  cache_json.set("root", Json(cache_resolution.path));
  cache_json.set("source", Json(cache_resolution.source));
  cache_json.set("key", Json(info.cache_key));
  cache_json.set("manifest_path", Json(info.cache_manifest_path));
  cache_json.set("decision", Json(info.cache_decision));
  cache_json.set("action", Json(info.cache_action));
  cache_json.set("reason", Json(info.cache_reason));
  cache_json.set("compile_calls", Json(info.cache_compile_calls));
  cache_json.set("conversion_calls", Json(info.conversion_calls));
  cache_json.set("profile", Json(info.cache_profile));
  cache_json.set("compute_units", Json(info.cache_compute_units));
  cache_json.set("bucket_tokens", Json(static_cast<long long>(info.bucket_tokens)));
  cache_json.set("validate_ms", Json(info.cache_validate_ms));
  cache_json.set("compile_ms", Json(info.cache_compile_ms));
  cache_json.set("load_ms", Json(info.cache_load_ms));
  cache_json.set("total_ms", Json(info.cache_total_ms));
  report.set("cache", std::move(cache_json));

  Json thresholds = Json::object();
  thresholds.set("cosine_min", Json(kGemmaFp16CosineMin));
  thresholds.set("normalized_l2_norm_atol", Json(kGemmaNormalizedNormAtol));
  thresholds.set("raw_l2_norm_atol", Json(kGemmaRawNormAtol));
  thresholds.set("profile", Json(profile_string));
  thresholds.set("reference_profile", Json(reference_profile));
  thresholds.set("reference_precision", Json(reference_precision));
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
  summary_text << "ghost-ane-embed self-check: EmbeddingGemma 2 Core ML fp16 text trunk\n";
  summary_text << "model: " << model_id << " @ " << model_revision << " (engine: " << metadata.model << ")\n";
  summary_text << "source: " << options.model_dir << " (read-only)\n";
  summary_text << "device: " << device_string << "   profile: " << profile_string
               << "   requested_quant: " << requested_quant << "   ane_used: " << (ane_used ? "true" : "false")
               << "   formal_ane_success: false\n";
  summary_text << "function: " << metadata.function_name << "   bucket: " << metadata.bucket_tokens
               << " tokens   compute_units: " << metadata.compute_units << "\n";
  summary_text << "scope: Offline Core ML self-check only; passing validates model numerics and does not establish formal service or runtime ANE occupancy.\n";
  for (const Json &case_json : report.at("cases").as_array()) {
    const std::string cid = case_json.at("case").as_string();
    summary_text << "case " << cid << ": tokens=" << case_json.at("token_count").as_int() << " "
                 << (case_json.at("passed").as_bool() ? "PASS" : "FAIL")
                 << " (raw L2 norm=" << safe_text(case_json, "raw_l2_norm")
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
               << " cases (offline Gemma Core ML self-check; formal_ane_success=false)\n";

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

int run_impl(const SelfCheckOptions &options) {
  if (!options.model_dir.empty() && is_gemma_self_check_directory(options.model_dir)) {
    return run_gemma_self_check_impl(options);
  }
  if (options.model_dir.empty()) throw Error("--self-check requires -m/--model <model-dir>");
  if (!options.cache_dir.empty()) {
    throw Error("option '--cache-dir' is only supported for the Gemma Core ML self-check; the WeMM CPU reference self-check does not use a compiled cache");
  }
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
