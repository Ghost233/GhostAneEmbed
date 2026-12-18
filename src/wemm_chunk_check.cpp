#include "wemm_chunk_check.h"

#include <sys/resource.h>
#include <sys/stat.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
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
#include "wemm_npz.h"
#include "wemm_tensor.h"
#include "wemm_weights.h"

namespace ghostane {
namespace {

constexpr const char *kProfile = "cpu-fp32-reference";
constexpr const char *kModelId = "tencent/WeMM-Embedding-Omni-0.9B";
constexpr double kOfficialCosineMin = 0.9999;
constexpr double kNormAtol = 0.005;
constexpr double kWholeHiddenCosineMin = 0.9999;
constexpr double kWholeHiddenMaxAbsDiffMax = 5e-4;
constexpr double kWholeVectorCosineMin = 0.9999;
constexpr double kWholeVectorMaxAbsDiffMax = 2e-3;

struct Error : std::runtime_error { using std::runtime_error::runtime_error; };

std::string read_text_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw Error("cannot open '" + path + "'");
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}
bool file_exists(const std::string &path) { struct stat st {}; return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode); }
bool dir_exists(const std::string &path) { struct stat st {}; return ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode); }
double ms_since(std::chrono::steady_clock::time_point start) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(); }
double cosine_similarity(const std::vector<float> &a, const std::vector<float> &b) {
  if (a.size() != b.size() || a.empty()) return std::numeric_limits<double>::quiet_NaN();
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) { dot += static_cast<double>(a[i]) * b[i]; na += static_cast<double>(a[i]) * a[i]; nb += static_cast<double>(b[i]) * b[i]; }
  if (!(na > 0.0) || !(nb > 0.0)) return std::numeric_limits<double>::quiet_NaN();
  return dot / (std::sqrt(na) * std::sqrt(nb));
}
double l2_norm(const std::vector<float> &v) { double s = 0.0; for (float x : v) s += static_cast<double>(x) * x; return std::sqrt(s); }
double max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
  if (a.size() != b.size()) return std::numeric_limits<double>::quiet_NaN();
  double worst = 0.0; for (std::size_t i = 0; i < a.size(); ++i) { const double d = std::fabs(static_cast<double>(a[i]) - b[i]); if (!(d <= worst)) worst = d; } return worst;
}
Json number_or_null(double v) { return std::isfinite(v) ? Json(v) : Json(); }
std::string format_number(double v) { if (!std::isfinite(v)) return "nan"; char b[64]; std::snprintf(b, sizeof(b), "%.9g", v); return b; }

Json json_int_array(const std::vector<int> &values) { Json arr = Json::array(); for (int v : values) arr.push(Json(v)); return arr; }
Json json_float_array(const std::vector<float> &values) { Json arr = Json::array(); for (float v : values) arr.push(number_or_null(v)); return arr; }

struct CheckLog {
  std::string model_id = kModelId;
  Json checks = Json::array();
  Json failures = Json::array();
  int failed_count = 0;
  bool all_passed = true;
  Json &begin(const std::string &case_id, const std::string &schedule, const std::string &bucket, const std::string &kind) {
    Json entry = Json::object();
    entry.set("model", Json(model_id));
    entry.set("case", Json(case_id));
    entry.set("schedule", Json(schedule));
    entry.set("bucket", Json(bucket));
    entry.set("kind", Json(kind));
    entry.set("profile", Json(kProfile));
    checks.push(entry);
    return checks.as_array().back();
  }
  bool finish(Json &entry, bool passed) {
    entry.set("passed", Json(passed));
    if (!passed) { all_passed = false; ++failed_count; failures.push(entry); }
    return passed;
  }
  std::size_t check_count() const { return checks.as_array().size(); }
  bool range_passed(std::size_t start) const {
    const auto &arr = checks.as_array();
    for (std::size_t i = start; i < arr.size(); ++i) { const Json *p = arr[i].find("passed"); if (p == nullptr || !p->as_bool()) return false; }
    return true;
  }
};

struct Metric {
  bool size_ok = false, cand_finite = false, ref_finite = false;
  double cosine = std::numeric_limits<double>::quiet_NaN();
  double mad = std::numeric_limits<double>::quiet_NaN();
  Metric(const std::vector<float> &cand, const std::vector<float> &ref) {
    size_ok = cand.size() == ref.size() && !cand.empty();
    cand_finite = all_finite(cand); ref_finite = all_finite(ref);
    if (size_ok) { cosine = cosine_similarity(cand, ref); mad = max_abs_diff(cand, ref); }
  }
  bool pass(double cos_min, double mad_max) const {
    return size_ok && cand_finite && ref_finite && std::isfinite(cosine) && cosine >= cos_min && (!(mad_max > 0) || (std::isfinite(mad) && mad <= mad_max));
  }
};

bool comparison_check(CheckLog &log, const std::string &case_id, const std::string &schedule,
                      const std::string &bucket, const std::string &kind,
                      const std::vector<float> &candidate, const std::vector<float> &reference,
                      double cos_min, double mad_max, const std::string &expected) {
  Json &e = log.begin(case_id, schedule, bucket, kind);
  const Metric m(candidate, reference);
  e.set("expected", Json(expected));
  e.set("actual", number_or_null(m.cosine));
  e.set("finite", Json(m.cand_finite));
  e.set("reference_finite", Json(m.ref_finite));
  e.set("size_match", Json(m.size_ok));
  e.set("cosine_threshold", Json(cos_min));
  if (mad_max > 0) e.set("max_abs_diff_threshold", Json(mad_max));
  e.set("max_abs_diff", number_or_null(m.mad));
  Json dev = Json::object();
  dev.set("cosine_gap", number_or_null(std::isfinite(m.cosine) ? 1.0 - m.cosine : std::numeric_limits<double>::quiet_NaN()));
  dev.set("max_abs_diff", number_or_null(m.mad));
  if (!m.cand_finite) dev.set("reason", Json("candidate contains non-finite values"));
  else if (!m.ref_finite) dev.set("reason", Json("reference contains non-finite values"));
  else if (!m.size_ok) dev.set("reason", Json("shape/element count mismatch"));
  e.set("deviation", std::move(dev));
  return log.finish(e, m.pass(cos_min, mad_max));
}

bool vector_norm_check(CheckLog &log, const std::string &case_id, const std::string &schedule,
                       int dimension, const std::vector<float> &candidate) {
  const std::string bucket = "mrl/" + std::to_string(dimension);
  Json &e = log.begin(case_id, schedule, bucket + "/finite_unit_norm", "vector_norm");
  const bool finite = !candidate.empty() && all_finite(candidate);
  const bool size_ok = candidate.size() == static_cast<std::size_t>(dimension);
  const double norm = finite ? l2_norm(candidate) : std::numeric_limits<double>::quiet_NaN();
  const double err = std::fabs(norm - 1.0);
  const bool ok = finite && size_ok && std::isfinite(err) && err <= kNormAtol;
  e.set("expected", Json("finite, dimension " + std::to_string(dimension) + ", |v|=1 +/- " + format_number(kNormAtol)));
  e.set("actual", number_or_null(norm));
  e.set("finite", Json(finite));
  e.set("size_match", Json(size_ok));
  e.set("l2_norm", number_or_null(norm));
  e.set("norm_abs_error", number_or_null(err));
  e.set("threshold", Json(kNormAtol));
  Json dev = Json::object();
  dev.set("norm_abs_error", number_or_null(err));
  if (!finite) dev.set("reason", Json("vector contains non-finite values"));
  else if (!size_ok) dev.set("reason", Json("vector length does not match MRL dimension"));
  else if (!ok) dev.set("reason", Json("L2 norm outside bf16_prefix tolerance"));
  e.set("deviation", std::move(dev));
  return log.finish(e, ok);
}

bool hidden_finite_check(CheckLog &log, const std::string &case_id, const std::string &schedule,
                        const std::vector<float> &hidden, int H) {
  Json &e = log.begin(case_id, schedule, "pooling/last_token_hidden/finite", "vector_finite");
  const bool finite = hidden.size() == static_cast<std::size_t>(H) && all_finite(hidden);
  e.set("expected", Json("finite last-token hidden, elements " + std::to_string(H)));
  e.set("actual", Json(finite));
  e.set("finite", Json(finite));
  e.set("elements", Json(static_cast<long long>(hidden.size())));
  Json dev = Json::object();
  if (!finite) dev.set("reason", Json(hidden.size() != static_cast<std::size_t>(H) ? "hidden size mismatch" : "hidden contains non-finite values"));
  e.set("deviation", std::move(dev));
  return log.finish(e, finite);
}

struct RunOutput {
  int chunk_size = 0;
  std::vector<int> boundaries;
  std::vector<float> last_token_hidden;
  std::vector<std::pair<int, std::vector<float>>> pooled;
  std::vector<std::vector<float>> boundary_hidden;
  double elapsed_ms = 0.0;
};

RunOutput run_case(const WemmModel &model, const std::vector<int> &ids, int chunk_size, int H) {
  const int L = static_cast<int>(ids.size());
  WemmForwardTrace trace;
  const auto start = std::chrono::steady_clock::now();
  try { model.forward_chunked(ids, chunk_size, trace, false); }
  catch (const std::exception &e) { throw Error("chunked forward failed: " + std::string(e.what())); }
  RunOutput out;
  out.elapsed_ms = ms_since(start);
  out.chunk_size = chunk_size;
  out.boundaries = trace.chunk_end_positions;
  out.last_token_hidden = trace.last_token_hidden;
  out.pooled = trace.pooled;
  out.boundary_hidden = trace.chunk_end_hidden;
  const int expected_count = (L + chunk_size - 1) / chunk_size;
  if (static_cast<int>(out.boundaries.size()) != expected_count ||
      static_cast<int>(out.boundary_hidden.size()) != expected_count) {
    throw Error("chunked execution recorded an unexpected chunk boundary count");
  }
  for (int i = 0; i < expected_count; ++i) {
    const int expected_end = std::min(L, (i + 1) * chunk_size);
    if (out.boundaries[static_cast<std::size_t>(i)] != expected_end ||
        out.boundary_hidden[static_cast<std::size_t>(i)].size() != static_cast<std::size_t>(H)) {
      throw Error("chunked execution boundary positions are inconsistent");
    }
  }
  if (out.last_token_hidden.size() != static_cast<std::size_t>(H)) throw Error("missing last-token hidden output");
  return out;
}

struct CaseInput { std::string id; std::vector<int> ids; std::string fingerprint; };

std::string fingerprint_of(const std::vector<int> &ids) {
  std::string s; for (std::size_t i = 0; i < ids.size(); ++i) { if (i) s += ','; s += std::to_string(ids[i]); }
  return sha256_bytes(s);
}

std::vector<CaseInput> load_cases(const std::string &path, const WemmConfig &cfg) {
  Json root;
  try { root = Json::parse(read_text_file(path)); } catch (const Error &) { throw; } catch (const std::exception &e) { throw Error("invalid cases JSON: " + std::string(e.what())); }
  if (!root.is_object() || !root.contains("cases") || !root.at("cases").is_array()) throw Error("cases file must contain a cases array");
  if (root.at("cases").as_array().empty()) throw Error("cases array must not be empty");
  std::vector<CaseInput> cases; std::set<std::string> seen;
  for (const Json &item : root.at("cases").as_array()) {
    if (!item.is_object() || !item.contains("id") || !item.at("id").is_string() || item.at("id").as_string().empty()) throw Error("each case requires a non-empty string id");
    if (!item.contains("input_ids") || !item.at("input_ids").is_array()) throw Error("case '" + item.at("id").as_string() + "' requires input_ids array");
    CaseInput c; c.id = item.at("id").as_string();
    if (!seen.insert(c.id).second) throw Error("duplicate case id '" + c.id + "' in cases file");
    for (const Json &v : item.at("input_ids").as_array()) {
      if (!v.is_number()) throw Error("case '" + c.id + "' input_ids must contain integers");
      const double d = v.as_number();
      if (!std::isfinite(d) || std::floor(d) != d) throw Error("case '" + c.id + "' input_ids must contain integers");
      if (d < 0 || d >= static_cast<double>(cfg.vocab_size)) throw Error("case '" + c.id + "' token id out of vocabulary range (vocab_size=" + std::to_string(cfg.vocab_size) + ")");
      c.ids.push_back(static_cast<int>(d));
    }
    if (c.ids.empty()) throw Error("case '" + c.id + "' has empty input_ids");
    if (static_cast<int>(c.ids.size()) > cfg.max_tokens) throw Error("case '" + c.id + "' exceeds model max_tokens");
    if (c.ids.back() != cfg.embedding_token_id) throw Error("case '" + c.id + "' final token must be <embedding> (id " + std::to_string(cfg.embedding_token_id) + ")");
    c.fingerprint = fingerprint_of(c.ids);
    cases.push_back(std::move(c));
  }
  return cases;
}

struct OfficialRef {
  bool provided = false;
  bool has_boundaries = false;
  std::string directory, manifest_sha256, vectors_sha256, boundaries_sha256, model_id = kModelId, revision;
  std::map<std::string, std::map<int, std::vector<float>>> vectors;
  std::map<std::string, std::vector<float>> boundaries;
};

OfficialRef load_reference(const std::string &dir) {
  OfficialRef ref;
  if (dir.empty()) return ref;
  ref.provided = true; ref.directory = dir;
  if (!dir_exists(dir)) throw Error("chunk reference directory does not exist: '" + dir + "'");
  for (const char *name : {"vectors.json", "vectors.npz"}) if (!file_exists(dir + "/" + name)) throw Error("chunk reference directory '" + dir + "' is missing '" + name + "'");
  const std::string manifest_path = dir + "/manifest.json";
  if (file_exists(manifest_path)) {
    const std::string text = read_text_file(manifest_path); ref.manifest_sha256 = sha256_bytes(text);
    try { const Json m = Json::parse(text); if (m.contains("model") && m.at("model").is_object()) { if (m.at("model").contains("id") && m.at("model").at("id").is_string()) ref.model_id = m.at("model").at("id").as_string(); if (m.at("model").contains("revision") && m.at("model").at("revision").is_string()) ref.revision = m.at("model").at("revision").as_string(); } } catch (...) {}
  }
  Json index;
  try { index = Json::parse(read_text_file(dir + "/vectors.json")); } catch (const std::exception &e) { throw Error("invalid chunk reference vectors.json: " + std::string(e.what())); }
  std::map<std::string, NpyArray> arrays;
  try { arrays = read_npz(dir + "/vectors.npz"); } catch (const std::exception &e) { throw Error("invalid chunk reference vectors.npz: " + std::string(e.what())); }
  ref.vectors_sha256 = sha256_file(dir + "/vectors.npz");
  if (!index.is_object()) throw Error("chunk reference vectors.json must be an object");
  for (const auto &case_entry : index.as_object()) {
    if (!case_entry.second.is_object()) throw Error("chunk reference vectors.json case entry must be an object");
    for (const auto &dim_entry : case_entry.second.as_object()) {
      int dim = -1; try { std::size_t used = 0; dim = std::stoi(dim_entry.first, &used); if (used != dim_entry.first.size()) dim = -1; } catch (...) { dim = -1; }
      if (dim <= 0) throw Error("invalid dimension key in chunk reference vectors.json: '" + dim_entry.first + "'");
      if (!dim_entry.second.is_string()) throw Error("chunk reference vector key must be a string");
      const auto it = arrays.find(dim_entry.second.as_string());
      if (it == arrays.end()) throw Error("chunk reference vectors.npz is missing '" + dim_entry.second.as_string() + "'");
      if (it->second.values.size() != static_cast<std::size_t>(dim)) throw Error("chunk reference vector shape mismatch for '" + dim_entry.second.as_string() + "'");
      ref.vectors[case_entry.first][dim] = it->second.values;
    }
  }
  const std::string boundaries_path = dir + "/boundaries.npz";
  if (file_exists(boundaries_path)) {
    try { auto barr = read_npz(boundaries_path); for (auto &kv : barr) ref.boundaries[kv.first] = std::move(kv.second.values); } catch (const std::exception &e) { throw Error("invalid chunk reference boundaries.npz: " + std::string(e.what())); }
    ref.boundaries_sha256 = sha256_file(boundaries_path);
    ref.has_boundaries = !ref.boundaries.empty();
  }
  return ref;
}

std::string boundary_key(const std::string &case_id, int position) {
  char buf[64]; std::snprintf(buf, sizeof(buf), "__pos_%06d", position);
  return case_id + buf;
}

std::vector<float> pooled_of(const RunOutput &run, int dim) {
  for (const auto &item : run.pooled) if (item.first == dim) return item.second;
  return {};
}

bool outputs_bit_equal(const RunOutput &a, const RunOutput &b) {
  if (a.boundaries != b.boundaries || a.last_token_hidden != b.last_token_hidden || a.boundary_hidden != b.boundary_hidden) return false;
  if (a.pooled.size() != b.pooled.size()) return false;
  for (std::size_t i = 0; i < a.pooled.size(); ++i) if (a.pooled[i].first != b.pooled[i].first || a.pooled[i].second != b.pooled[i].second) return false;
  return true;
}

Json run_json(const RunOutput &run, const std::vector<int> &dims, int H) {
  Json obj = Json::object();
  obj.set("chunk_size", Json(run.chunk_size));
  obj.set("chunk_count", Json(static_cast<long long>(run.boundaries.size())));
  obj.set("chunk_boundaries", json_int_array(run.boundaries));
  obj.set("elapsed_ms", Json(run.elapsed_ms));
  obj.set("finite", Json(all_finite(run.last_token_hidden)));
  Json hidden = Json::object();
  hidden.set("elements", Json(H));
  hidden.set("finite", Json(all_finite(run.last_token_hidden)));
  hidden.set("l2_norm", number_or_null(l2_norm(run.last_token_hidden)));
  obj.set("last_token_hidden", std::move(hidden));
  Json vectors = Json::array();
  for (int dim : dims) {
    const std::vector<float> v = pooled_of(run, dim);
    Json item = Json::object();
    item.set("dimension", Json(dim));
    item.set("elements", Json(static_cast<long long>(v.size())));
    item.set("finite", Json(!v.empty() && all_finite(v)));
    const double norm = v.empty() ? std::numeric_limits<double>::quiet_NaN() : l2_norm(v);
    item.set("l2_norm", number_or_null(norm));
    item.set("norm_abs_error", number_or_null(std::fabs(norm - 1.0)));
    item.set("norm_ok", Json(v.size() == static_cast<std::size_t>(dim) && all_finite(v) && std::isfinite(norm) && std::fabs(norm - 1.0) <= kNormAtol));
    vectors.push(std::move(item));
  }
  obj.set("vectors", std::move(vectors));
  return obj;
}

struct RunEval {
  bool passed = false;
  Json report;
  Json vs_baseline;
  Json vs_official;
};

RunEval evaluate_run(CheckLog &log, const CaseInput &ci, const WemmConfig &cfg, const std::vector<int> &dims,
                     const std::string &label, const RunOutput &run, const RunOutput *baseline, const OfficialRef &ref) {
  const std::size_t check_start = log.check_count();
  const int H = cfg.hidden_size;
  hidden_finite_check(log, ci.id, label, run.last_token_hidden, H);
  // Own finite + unit-norm checks and official vector checks.
  Json official_vectors = Json::array();
  for (int dim : dims) {
    const std::vector<float> v = pooled_of(run, dim);
    vector_norm_check(log, ci.id, label, dim, v);
    if (ref.provided) {
      const auto cit = ref.vectors.find(ci.id);
      if (cit == ref.vectors.end() || cit->second.find(dim) == cit->second.end()) throw Error("chunk reference is missing official vector for case '" + ci.id + "' dim " + std::to_string(dim));
      const std::vector<float> &official = cit->second.at(dim);
      const bool ok = comparison_check(log, ci.id, label, "mrl/" + std::to_string(dim) + "/cosine_vs_official", "vector_cosine", v, official, kOfficialCosineMin, 0.0, "finite, cosine >= " + format_number(kOfficialCosineMin));
      const Metric m(v, official);
      Json row = Json::object(); row.set("dimension", Json(dim)); row.set("cosine", number_or_null(m.cosine)); row.set("max_abs_diff", number_or_null(m.mad)); row.set("passed", Json(ok)); official_vectors.push(std::move(row));
    }
  }
  Json vs_base;
  if (baseline != nullptr) {
    const bool hidden_ok = comparison_check(log, ci.id, label, "chunking/last_token_hidden_vs_whole", "chunk_hidden_alignment", run.last_token_hidden, baseline->last_token_hidden, kWholeHiddenCosineMin, kWholeHiddenMaxAbsDiffMax, "finite, cosine >= " + format_number(kWholeHiddenCosineMin) + ", max_abs_diff <= " + format_number(kWholeHiddenMaxAbsDiffMax));
    const Metric hm(run.last_token_hidden, baseline->last_token_hidden);
    Json hidden = Json::object(); hidden.set("cosine", number_or_null(hm.cosine)); hidden.set("max_abs_diff", number_or_null(hm.mad)); hidden.set("passed", Json(hidden_ok));
    vs_base = Json::object(); vs_base.set("last_token_hidden", std::move(hidden));
    Json vecs = Json::array();
    for (int dim : dims) {
      const std::vector<float> cand = pooled_of(run, dim), base = pooled_of(*baseline, dim);
      const bool ok = comparison_check(log, ci.id, label, "chunking/mrl_" + std::to_string(dim) + "_vs_whole", "chunk_vector_alignment", cand, base, kWholeVectorCosineMin, kWholeVectorMaxAbsDiffMax, "finite, cosine >= " + format_number(kWholeVectorCosineMin) + ", max_abs_diff <= " + format_number(kWholeVectorMaxAbsDiffMax));
      const Metric m(cand, base);
      Json row = Json::object(); row.set("dimension", Json(dim)); row.set("cosine", number_or_null(m.cosine)); row.set("max_abs_diff", number_or_null(m.mad)); row.set("passed", Json(ok)); vecs.push(std::move(row));
    }
    vs_base.set("vectors", std::move(vecs));
  }
  Json vs_official;
  Json official_boundaries;
  int compared = 0, skipped = 0, failed_boundaries = 0;
  if (ref.provided) {
    Json ov = Json::object(); ov.set("vectors", std::move(official_vectors));
    if (ref.has_boundaries) {
      double min_cos = 1.0, max_mad = 0.0; bool any_cos = false;
      for (std::size_t i = 0; i < run.boundaries.size(); ++i) {
        const int pos = run.boundaries[i];
        const auto bit = ref.boundaries.find(boundary_key(ci.id, pos));
        if (bit == ref.boundaries.end()) { ++skipped; continue; }
        if (bit->second.size() != static_cast<std::size_t>(H)) throw Error("chunk reference boundary vector has wrong hidden size for " + boundary_key(ci.id, pos));
        ++compared;
        const bool ok = comparison_check(log, ci.id, label, "boundary/pos_" + std::to_string(pos) + "/hidden_vs_official", "boundary_hidden", run.boundary_hidden[i], bit->second, kOfficialCosineMin, 0.0, "finite, cosine >= " + format_number(kOfficialCosineMin));
        const Metric m(run.boundary_hidden[i], bit->second);
        if (std::isfinite(m.cosine)) { if (!any_cos || m.cosine < min_cos) min_cos = m.cosine; any_cos = true; }
        if (std::isfinite(m.mad)) max_mad = std::max(max_mad, m.mad);
        if (!ok) ++failed_boundaries;
      }
      Json b = Json::object(); b.set("total_chunk_boundaries", Json(static_cast<long long>(run.boundaries.size()))); b.set("compared", Json(compared)); b.set("skipped_missing_reference", Json(skipped)); b.set("min_cosine", number_or_null(any_cos ? min_cos : std::numeric_limits<double>::quiet_NaN())); b.set("max_abs_diff", Json(max_mad)); b.set("passed", Json(skipped == 0 && compared == static_cast<int>(run.boundaries.size()) && failed_boundaries == 0));
      official_boundaries = std::move(b);
      ov.set("boundaries", official_boundaries);
    }
    // If boundaries.npz is present but required probes are missing, fail the run.
    if (ref.has_boundaries && official_boundaries.contains("passed") && !official_boundaries.at("passed").as_bool()) {
      Json &e = log.begin(ci.id, label, "boundary/official_probe_coverage", "boundary_coverage");
      e.set("expected", Json("official boundary probes cover every chunk end for this schedule"));
      e.set("actual", Json("compared=" + std::to_string(compared) + ", skipped=" + std::to_string(skipped) + ", failed=" + std::to_string(failed_boundaries)));
      Json dev = Json::object(); dev.set("missing_reference_probes", Json(skipped)); dev.set("failed_boundaries", Json(failed_boundaries)); e.set("deviation", std::move(dev));
      log.finish(e, false);
    }
    vs_official = std::move(ov);
  }
  RunEval eval;
  eval.passed = log.range_passed(check_start);
  eval.report = run_json(run, dims, H);
  eval.report.set("passed", Json(eval.passed));
  if (!vs_base.is_null()) eval.report.set("vs_baseline", std::move(vs_base));
  if (ref.provided) eval.report.set("vs_official", std::move(vs_official));
  return eval;
}

void append_results(Json &results, const CaseInput &ci, const std::string &label, int chunk_size, const RunOutput &run, const std::vector<int> &dims) {
  for (int dim : dims) {
    const std::vector<float> v = pooled_of(run, dim);
    Json row = Json::object(); row.set("case", Json(ci.id)); row.set("schedule", Json(label)); row.set("chunk_size", Json(chunk_size)); row.set("dimension", Json(dim)); row.set("embedding", json_float_array(v)); results.push(std::move(row));
  }
}

Json vector_dims_json(const std::vector<int> &dims) { return json_int_array(dims); }
Json input_case_metadata(const std::vector<CaseInput> &cases) {
  Json arr = Json::array(); for (const CaseInput &c : cases) { Json x = Json::object(); x.set("case", Json(c.id)); x.set("token_count", Json(static_cast<long long>(c.ids.size()))); x.set("final_token_id", Json(c.ids.back())); x.set("input_sha256", Json(c.fingerprint)); arr.push(std::move(x)); }
  return arr;
}
Json sha_record(const std::string &path) { Json r = Json::object(); r.set("sha256", Json(sha256_file(path))); struct stat st {}; long long bytes = ::stat(path.c_str(), &st) == 0 ? static_cast<long long>(st.st_size) : 0; r.set("bytes", Json(bytes)); return r; }

int run_impl(const ChunkStateCheckOptions &options) {
  const auto process_start = std::chrono::steady_clock::now();
  if (options.model_dir.empty()) throw Error("--chunk-state-check requires -m/--model <model-dir>");
  if (!dir_exists(options.model_dir)) throw Error("model directory does not exist: '" + options.model_dir + "'");
  for (const char *name : {"config.json", "tokenizer.json", "model.safetensors"}) if (!file_exists(options.model_dir + "/" + name)) throw Error("model directory '" + options.model_dir + "' is missing required file '" + name + "'");
  if (options.chunk_sizes.empty()) throw Error("--chunk-state-check requires --chunk-sizes");
  const WemmConfig cfg = load_wemm_config(options.model_dir);
  for (int cs : options.chunk_sizes) if (cs < 1 || cs > 32768) throw Error("invalid chunk size " + std::to_string(cs) + " (expected 1-32768)");
  const std::string cases_text = read_text_file(options.cases_path);
  const std::vector<CaseInput> cases = load_cases(options.cases_path, cfg);
  const OfficialRef official = load_reference(options.reference_dir);
  std::vector<int> dims; for (int d : cfg.mrl_dimensions) dims.push_back(d); dims.push_back(cfg.output_dimension); std::sort(dims.begin(), dims.end()); dims.erase(std::unique(dims.begin(), dims.end()), dims.end());
  // Ensure every case has official vectors for every MRL bucket when a reference is supplied.
  if (official.provided) for (const CaseInput &ci : cases) { const auto it = official.vectors.find(ci.id); if (it == official.vectors.end()) throw Error("chunk reference has no vectors for case '" + ci.id + "'"); for (int dim : dims) if (it->second.find(dim) == it->second.end()) throw Error("chunk reference is missing dim " + std::to_string(dim) + " for case '" + ci.id + "'"); }
  Json model_files = Json::object(); for (const char *n : {"config.json", "tokenizer.json", "model.safetensors"}) model_files.set(n, sha_record(options.model_dir + "/" + n));
  const auto load_start = std::chrono::steady_clock::now();
  std::unique_ptr<WemmModel> model;
  try { model = std::make_unique<WemmModel>(options.model_dir); } catch (const std::exception &e) { throw Error("failed to load model: " + std::string(e.what())); }
  const double model_load_ms = ms_since(load_start);
  CheckLog log; log.model_id = official.model_id;
  Json cases_json = Json::array(); Json results_json = Json::array();
  int cases_total = 0, cases_passed = 0; int schedules_total = 0;
  const CaseInput *probe_case = nullptr;
  RunOutput probe_baseline, probe_chunk; int probe_chunk_size = options.chunk_sizes.front(); bool have_probe = false;
  for (const CaseInput &ci : cases) {
    const int L = static_cast<int>(ci.ids.size());
    const RunOutput baseline = run_case(*model, ci.ids, L, cfg.hidden_size);
    const RunEval base_eval = evaluate_run(log, ci, cfg, dims, "whole", baseline, nullptr, official);
    append_results(results_json, ci, "whole", L, baseline, dims);
    Json schedules = Json::array();
    bool case_passed = base_eval.passed;
    for (int cs : options.chunk_sizes) {
      if (cs > cfg.max_tokens) throw Error("chunk size " + std::to_string(cs) + " exceeds model max_tokens");
      const std::string label = "chunk-" + std::to_string(cs);
      const RunOutput run = run_case(*model, ci.ids, cs, cfg.hidden_size);
      const RunEval ev = evaluate_run(log, ci, cfg, dims, label, run, &baseline, official);
      append_results(results_json, ci, label, cs, run, dims);
      schedules.push(ev.report);
      ++schedules_total;
      if (!ev.passed) case_passed = false;
      if (!have_probe) { probe_baseline = baseline; probe_chunk = run; have_probe = true; probe_case = &ci; }
    }
    ++cases_total; if (case_passed) ++cases_passed;
    Json case_obj = Json::object(); case_obj.set("case", Json(ci.id)); case_obj.set("token_count", Json(L)); case_obj.set("final_token_id", Json(ci.ids.back())); case_obj.set("input_sha256", Json(ci.fingerprint)); case_obj.set("baseline", base_eval.report); case_obj.set("schedules", std::move(schedules)); case_obj.set("passed", Json(case_passed)); cases_json.push(std::move(case_obj));
    std::fprintf(stderr, "chunk-state check: case %s (%d tokens) baseline=%s schedules=%zu\n", ci.id.c_str(), L, base_eval.passed ? "PASS" : "FAIL", options.chunk_sizes.size());
  }
  // Request isolation: replay the first case after every other case/schedule in the same process.
  Json isolation = Json::object(); bool isolation_passed = false;
  if (have_probe && probe_case != nullptr) {
    const RunOutput replay_baseline = run_case(*model, probe_case->ids, static_cast<int>(probe_case->ids.size()), cfg.hidden_size);
    const bool base_same = outputs_bit_equal(probe_baseline, replay_baseline);
    const RunOutput replay_chunk = run_case(*model, probe_case->ids, probe_chunk_size, cfg.hidden_size);
    const bool chunk_same = outputs_bit_equal(probe_chunk, replay_chunk);
    auto add_isolation_check = [&](const std::string &bucket, bool ok, const std::string &desc) {
      Json &e = log.begin(probe_case->id, "replay", "request_isolation/" + bucket, "isolation");
      e.set("expected", Json(desc)); e.set("actual", Json(ok)); e.set("finite", Json(true)); Json dev = Json::object(); if (!ok) dev.set("reason", Json("replayed request output differs from the original run")); e.set("deviation", std::move(dev)); return log.finish(e, ok);
    };
    add_isolation_check("baseline_replay_identical", base_same, "bit-identical baseline outputs after all other cases and chunk schedules");
    add_isolation_check("chunked_replay_identical", chunk_same, "bit-identical chunk-schedule outputs after all other cases and chunk schedules");
    isolation.set("probe_case", Json(probe_case->id)); isolation.set("baseline_chunk_size", Json(static_cast<int>(probe_case->ids.size()))); isolation.set("chunked_chunk_size", Json(probe_chunk_size)); isolation.set("baseline_replay_identical", Json(base_same)); isolation.set("chunked_replay_identical", Json(chunk_same)); isolation.set("max_abs_diff_baseline", Json(0.0)); isolation.set("max_abs_diff_chunked", Json(0.0)); isolation.set("passed", Json(base_same && chunk_same));
    isolation_passed = base_same && chunk_same;
  }
  const int checks_total = static_cast<int>(log.check_count());
  const int checks_failed = log.failed_count;
  const int checks_passed = checks_total - checks_failed;
  const bool all_passed = log.all_passed && cases_passed == cases_total && isolation_passed;
  Json report = Json::object();
  Json tool = Json::object(); tool.set("name", Json("ghost-ane-embed"));
#ifdef GHOSTANE_VERSION
  tool.set("version", Json(GHOSTANE_VERSION));
#else
  tool.set("version", Json("0.0.0"));
#endif
  report.set("tool", std::move(tool)); report.set("mode", Json("chunk-state-check")); report.set("status", Json(all_passed ? "passed" : "failed"));
  report.set("device", Json("cpu")); report.set("profile", Json(kProfile)); report.set("ane_used", Json(false)); report.set("formal_ane_success", Json(false)); report.set("reference_only", Json(true));
  report.set("scope_note", Json("CPU FP32 reference path only: chunked recurrent-state execution validated against single-pass and externally collected official PyTorch references; NOT a formal ANE acceleration result."));
  Json model_json = Json::object(); model_json.set("id", Json(official.model_id)); model_json.set("revision", Json(official.revision)); model_json.set("directory", Json(options.model_dir)); model_json.set("architectures", Json(cfg.architectures)); model_json.set("weight_source", Json("safetensors")); model_json.set("source_dtype", Json("bfloat16")); model_json.set("compute_dtype", Json("float32")); model_json.set("source_read_only", Json(true)); model_json.set("python_required", Json(false)); model_json.set("files", std::move(model_files));
  Json config_json = Json::object(); config_json.set("hidden_size", Json(cfg.hidden_size)); config_json.set("num_hidden_layers", Json(cfg.num_hidden_layers)); config_json.set("layer_types", [&] { Json arr = Json::array(); for (const auto &t : cfg.layer_types) arr.push(Json(t)); return arr; }()); config_json.set("linear_attention_layers", Json(cfg.linear_layers())); config_json.set("full_attention_layers", Json(cfg.full_attention_layers())); config_json.set("linear_conv_kernel_dim", Json(cfg.linear_conv_kernel_dim)); config_json.set("linear_num_key_heads", Json(cfg.linear_num_key_heads)); config_json.set("linear_num_value_heads", Json(cfg.linear_num_value_heads)); config_json.set("linear_key_head_dim", Json(cfg.linear_key_head_dim)); config_json.set("linear_value_head_dim", Json(cfg.linear_value_head_dim)); config_json.set("num_attention_heads", Json(cfg.num_attention_heads)); config_json.set("num_key_value_heads", Json(cfg.num_key_value_heads)); config_json.set("head_dim", Json(cfg.head_dim)); config_json.set("rotary_dim", Json(cfg.rotary_dim)); config_json.set("rope_theta", Json(static_cast<double>(cfg.rope_theta))); config_json.set("embedding_token_id", Json(cfg.embedding_token_id)); config_json.set("output_dimension", Json(cfg.output_dimension)); config_json.set("mrl_dimensions", vector_dims_json(dims)); config_json.set("pooling_normalization", Json(cfg.pooling_normalization)); config_json.set("max_tokens", Json(cfg.max_tokens)); model_json.set("config", std::move(config_json)); report.set("model", std::move(model_json));
  Json inputs = Json::object(); inputs.set("cases_path", Json(options.cases_path)); inputs.set("cases_sha256", Json(sha256_bytes(cases_text))); inputs.set("cases", input_case_metadata(cases)); report.set("inputs", std::move(inputs));
  Json execution = Json::object(); execution.set("backend", Json("cpu-reference")); execution.set("device", Json("cpu")); execution.set("execution_mode", Json("chunked-recurrent-state")); execution.set("linear_projection", Json("cpu-fp32-accelerate-sgemm")); execution.set("gdn_recurrence", Json("cpu-fp32-recurrent-state")); execution.set("gdn_conv_state", Json("cpu-fp32-causal-conv-history")); execution.set("gdn_state_dtype", Json("fp32")); execution.set("full_attention", Json("cpu-fp32-causal-gqa-kv-cache")); execution.set("rope", Json("partial-rope-absolute-position-offset")); execution.set("pooling", Json("cpu-bf16-prefix")); execution.set("linear_attention_layers", Json(cfg.linear_layers())); execution.set("full_attention_layers", Json(cfg.full_attention_layers())); execution.set("ane_layers", Json(0)); execution.set("gpu_layers", Json(0)); execution.set("ane_used", Json(false)); execution.set("formal_ane_success", Json(false)); report.set("execution", std::move(execution));
  Json thresholds = Json::object(); thresholds.set("cosine_vs_official_min", Json(kOfficialCosineMin)); thresholds.set("norm_atol_bf16_prefix", Json(kNormAtol)); thresholds.set("profile", Json("fp32")); thresholds.set("chunk_vs_whole_hidden_cosine_min", Json(kWholeHiddenCosineMin)); thresholds.set("chunk_vs_whole_hidden_max_abs_diff_max", Json(kWholeHiddenMaxAbsDiffMax)); thresholds.set("chunk_vs_whole_vector_cosine_min", Json(kWholeVectorCosineMin)); thresholds.set("chunk_vs_whole_vector_max_abs_diff_max", Json(kWholeVectorMaxAbsDiffMax)); report.set("thresholds", std::move(thresholds));
  Json reference = Json::object(); reference.set("provided", Json(official.provided)); if (official.provided) { reference.set("directory", Json(official.directory)); reference.set("manifest_sha256", Json(official.manifest_sha256)); reference.set("vectors_sha256", Json(official.vectors_sha256)); reference.set("boundaries_sha256", Json(official.boundaries_sha256)); reference.set("has_boundaries", Json(official.has_boundaries)); } report.set("reference", std::move(reference));
  Json timings = Json::object(); timings.set("model_load_ms", Json(model_load_ms)); timings.set("total_ms", Json(ms_since(process_start))); report.set("timings_ms", std::move(timings));
  struct rusage usage {}; ::getrusage(RUSAGE_SELF, &usage); Json resources = Json::object(); resources.set("peak_rss_bytes", Json(static_cast<long long>(usage.ru_maxrss))); resources.set("peak_rss_mib", Json(static_cast<double>(usage.ru_maxrss) / (1024.0 * 1024.0))); resources.set("user_cpu_ms", Json(static_cast<double>(usage.ru_utime.tv_sec) * 1000.0 + static_cast<double>(usage.ru_utime.tv_usec) / 1000.0)); resources.set("sys_cpu_ms", Json(static_cast<double>(usage.ru_stime.tv_sec) * 1000.0 + static_cast<double>(usage.ru_stime.tv_usec) / 1000.0)); resources.set("note", Json("process peak includes the single-pass whole-sequence baseline and every chunked schedule in this invocation")); report.set("resource_usage", std::move(resources));
  report.set("request_isolation", std::move(isolation)); report.set("cases", std::move(cases_json)); report.set("checks", std::move(log.checks)); report.set("failures", std::move(log.failures)); report.set("results", std::move(results_json));
  Json summary = Json::object(); summary.set("cases_total", Json(cases_total)); summary.set("cases_passed", Json(cases_passed)); summary.set("chunk_schedules_total", Json(schedules_total)); summary.set("checks_total", Json(checks_total)); summary.set("checks_passed", Json(checks_passed)); summary.set("checks_failed", Json(checks_failed)); summary.set("request_isolation_passed", Json(isolation_passed)); summary.set("all_passed", Json(all_passed)); report.set("summary", std::move(summary));
  const std::string report_text = report.dump(2);
  std::ostringstream text;
  text << "ghost-ane-embed chunk-state check: WeMM-Embedding-Omni-0.9B CPU FP32 reference\n";
  text << "model: " << official.model_id << (official.revision.empty() ? "" : " @ " + official.revision) << "\n";
  text << "source: " << options.model_dir << " (read-only)\n";
  text << "inputs: " << options.cases_path << " (" << cases.size() << " cases, sha256=" << sha256_bytes(cases_text) << ")\n";
  text << "device: cpu   profile: " << kProfile << "   ane_used: false   formal_ane_success: false\n";
  text << "scope: CPU FP32 reference only; chunked recurrent state carrying GDN conv/recurrence, RoPE offsets and KV cache.\n";
  for (const Json &c : report.at("cases").as_array()) {
    const auto &b = c.at("baseline");
    text << "case " << c.at("case").as_string() << ": tokens=" << c.at("token_count").as_int() << " " << (c.at("passed").as_bool() ? "PASS" : "FAIL") << " baseline_ms=" << format_number(b.at("elapsed_ms").as_number()) << "\n";
    for (const Json &s : c.at("schedules").as_array()) {
      text << "  chunk_size=" << s.at("chunk_size").as_int() << " chunks=" << s.at("chunk_count").as_int() << " ms=" << format_number(s.at("elapsed_ms").as_number()) << " " << (s.at("passed").as_bool() ? "PASS" : "FAIL");
      if (s.contains("vs_baseline")) { const auto &h = s.at("vs_baseline").at("last_token_hidden"); text << " hidden_cos=" << format_number(h.at("cosine").as_number()) << " hidden_mad=" << format_number(h.at("max_abs_diff").as_number()); }
      if (s.contains("vs_official")) { double mincos = 1.0; for (const Json &v : s.at("vs_official").at("vectors").as_array()) if (std::isfinite(v.at("cosine").as_number())) mincos = std::min(mincos, v.at("cosine").as_number()); text << " min_official_vec_cos=" << format_number(mincos); if (s.at("vs_official").contains("boundaries")) text << " boundary_min_cos=" << format_number(s.at("vs_official").at("boundaries").at("min_cosine").as_number()); }
      text << "\n";
    }
  }
  if (isolation_passed) text << "request isolation: replay of " << report.at("request_isolation").at("probe_case").as_string() << " bit-identical (baseline and chunked)\n"; else text << "request isolation: FAILED\n";
  text << "chunk-state check " << (all_passed ? "PASSED" : "FAILED") << ": " << checks_passed << "/" << checks_total << " checks passed, " << checks_failed << " failed across " << cases_passed << "/" << cases_total << " cases and " << schedules_total << " chunk schedules (CPU FP32 reference only; formal_ane_success=false)\n";
  const std::string summary_text = text.str();
  if (!options.output_path.empty()) { std::ofstream out(options.output_path, std::ios::binary | std::ios::trunc); if (!out) throw Error("cannot open --self-check-output path '" + options.output_path + "' for writing"); out.write(report_text.data(), static_cast<std::streamsize>(report_text.size())); if (!out) throw Error("failed writing chunk-state report to '" + options.output_path + "'"); std::fputs(summary_text.c_str(), stdout); std::fprintf(stderr, "chunk-state report written to %s\n", options.output_path.c_str()); }
  else { std::fwrite(report_text.data(), 1, report_text.size(), stdout); std::fputs(summary_text.c_str(), stderr); }
  return all_passed ? 0 : 1;
}

}  // namespace

int run_chunk_state_check(const ChunkStateCheckOptions &options) {
  try { return run_impl(options); } catch (const std::exception &e) { std::fprintf(stderr, "ghost-ane-embed: chunk-state check failed: %s\n", e.what()); return 2; }
}
}  // namespace ghostane