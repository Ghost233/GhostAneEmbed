// Black-box acceptance tests for T12: offline golden-vector self-check on the
// real EmbeddingGemma 2 Core ML model path.
//
// Drives the real ghost-ane-embed process through its public CLI:
//   - --help exposes both the WeMM CPU reference and Gemma Core ML self-check semantics
//   - usage/missing input/reference format errors exit with code 2
//   - real Core ML embed_64 model + official PyTorch golden vectors (native 768 and
//     MRL 128/256/512/768) pass with exit 0, structured JSON report, model/bucket/
//     profile/device/deviation fields, results:[{case,dimension,embedding}]
//   - stdout-report mode, automatic reference discovery and no listening socket
//   - tampered golden references (offset native vector, offset MRL vector, non-finite
//     reference value) fail with exit 1 and report model/case/bucket/profile/deviation
//   - source model directory and golden reference directory stay untouched (read-only)

#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <fcntl.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "json_dom.h"
#include "wemm_weights.h"

namespace fs = std::filesystem;

namespace {

int g_checks = 0;
int g_failures = 0;
int g_skips = 0;

void check(bool condition, const std::string &what) {
  ++g_checks;
  if (condition) {
    std::printf("ok   %s\n", what.c_str());
  } else {
    ++g_failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}

std::string make_temp_dir() {
  const char *tmpdir = std::getenv("TMPDIR");
  std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/ghostane-t12-XXXXXX";
  std::vector<char> buffer(pattern.begin(), pattern.end());
  buffer.push_back('\0');
  char *dir = ::mkdtemp(buffer.data());
  if (dir == nullptr) {
    std::perror("mkdtemp");
    std::exit(2);
  }
  return std::string(dir);
}

void remove_tree(const std::string &path) {
  std::error_code ec;
  fs::remove_all(path, ec);
}

std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

void write_file(const std::string &path, const std::string &content) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(content.data(), static_cast<std::streamsize>(content.size()));
}

struct RunResult {
  int exit_code = -1;
  bool timed_out = false;
  std::string stdout_text;
  std::string stderr_text;
};

RunResult run_process(const std::string &exe, const std::vector<std::string> &args,
                      const std::string &cwd, int timeout_ms) {
  RunResult result;
  const std::string out_path = make_temp_dir() + "/stdout";
  const std::string err_path = fs::path(out_path).parent_path().string() + "/stderr";
  const pid_t pid = ::fork();
  if (pid < 0) {
    std::perror("fork");
    std::exit(2);
  }
  if (pid == 0) {
    if (!cwd.empty() && ::chdir(cwd.c_str()) != 0) ::_exit(126);
    const int out_fd = ::open(out_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    const int err_fd = ::open(err_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (out_fd < 0 || err_fd < 0) ::_exit(126);
    ::dup2(out_fd, STDOUT_FILENO);
    ::dup2(err_fd, STDERR_FILENO);
    ::close(out_fd);
    ::close(err_fd);
    std::vector<std::string> storage;
    storage.push_back(exe);
    storage.insert(storage.end(), args.begin(), args.end());
    std::vector<char *> argv;
    for (std::string &value : storage) argv.push_back(value.data());
    argv.push_back(nullptr);
    ::execv(exe.c_str(), argv.data());
    ::_exit(127);
  }
  constexpr int kStepMs = 20;
  int waited = 0;
  int status = 0;
  for (;;) {
    const pid_t r = ::waitpid(pid, &status, WNOHANG);
    if (r == pid) break;
    if (r < 0 && errno != EINTR) {
      result.timed_out = true;
      break;
    }
    if (waited >= timeout_ms) {
      ::kill(pid, SIGKILL);
      ::waitpid(pid, &status, 0);
      result.timed_out = true;
      break;
    }
    ::usleep(kStepMs * 1000);
    waited += kStepMs;
  }
  if (!result.timed_out) {
    if (WIFEXITED(status)) result.exit_code = WEXITSTATUS(status);
    else if (WIFSIGNALED(status)) result.exit_code = 128 + WTERMSIG(status);
  }
  result.stdout_text = read_file(out_path);
  result.stderr_text = read_file(err_path);
  remove_tree(fs::path(out_path).parent_path().string());
  return result;
}

struct DirSnapshot {
  std::map<std::string, std::pair<std::uintmax_t, long long>> entries;
};

DirSnapshot snapshot_dir(const std::string &path) {
  DirSnapshot snap;
  for (const auto &entry : fs::directory_iterator(path)) {
    struct stat st {};
    if (::stat(entry.path().c_str(), &st) == 0) {
      snap.entries[entry.path().filename().string()] = {static_cast<std::uintmax_t>(st.st_size),
                                                        static_cast<long long>(st.st_mtimespec.tv_sec) * 1000000000LL + st.st_mtimespec.tv_nsec};
    }
  }
  return snap;
}

bool same_snapshot(const DirSnapshot &a, const DirSnapshot &b) {
  if (a.entries.size() != b.entries.size()) return false;
  for (const auto &entry : a.entries) {
    const auto it = b.entries.find(entry.first);
    if (it == b.entries.end() || it->second != entry.second) return false;
  }
  return true;
}

const ghostane::Json *find_by(const ghostane::Json &array, const std::string &key, const std::string &value) {
  for (const ghostane::Json &item : array.as_array()) {
    const ghostane::Json *field = item.find(key);
    if (field != nullptr && field->is_string() && field->as_string() == value) return &item;
  }
  return nullptr;
}

const ghostane::Json *find_by_int(const ghostane::Json &array, const std::string &key, int value) {
  for (const ghostane::Json &item : array.as_array()) {
    const ghostane::Json *field = item.find(key);
    if (field != nullptr && field->is_number() && static_cast<int>(field->as_int64()) == value) return &item;
  }
  return nullptr;
}

double cosine_of(const std::vector<float> &a, const std::vector<float> &b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * b[i];
    na += static_cast<double>(a[i]) * a[i];
    nb += static_cast<double>(b[i]) * b[i];
  }
  return dot / (std::sqrt(na) * std::sqrt(nb));
}

double norm_of(const std::vector<float> &v) {
  double sum = 0.0;
  for (const float x : v) sum += static_cast<double>(x) * x;
  return std::sqrt(sum);
}

bool all_finite_json(const ghostane::Json &values) {
  for (const ghostane::Json &v : values.as_array()) {
    if (!v.is_number() || !std::isfinite(v.as_number())) return false;
  }
  return true;
}

void copy_reference_dir(const std::string &src, const std::string &dst) {
  fs::create_directories(dst);
  for (const auto &entry : fs::directory_iterator(src)) {
    if (!entry.is_regular_file()) continue;
    fs::copy_file(entry.path(), fs::path(dst) / entry.path().filename(), fs::copy_options::overwrite_existing);
  }
}

// Replaces the first number following case_marker + key_marker in a reference JSON file.
bool replace_reference_number(const std::string &path, const std::string &case_marker, const std::string &key_marker,
                              const std::function<std::string(double)> &transform) {
  std::string text = read_file(path);
  std::size_t pos = text.find(case_marker);
  if (pos == std::string::npos) return false;
  pos = text.find(key_marker, pos);
  if (pos == std::string::npos) return false;
  pos += key_marker.size();
  while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) ++pos;
  const std::size_t start = pos;
  while (pos < text.size() && text[pos] != ',' && text[pos] != ']' &&
         !std::isspace(static_cast<unsigned char>(text[pos]))) {
    ++pos;
  }
  if (start == pos) return false;
  char *end = nullptr;
  const std::string token = text.substr(start, pos - start);
  const double original = std::strtod(token.c_str(), &end);
  if (end == nullptr || *end != '\0') return false;
  text.replace(start, pos - start, transform(original));
  write_file(path, text);
  return true;
}

void test_help(const std::string &exe) {
  std::printf("\n[help]\n");
  const RunResult r = run_process(exe, {"--help"}, "", 10000);
  check(r.exit_code == 0 && !r.timed_out, "--help exits 0");
  for (const char *needle : {"--self-check", "--ane-segment", "-m, --model", "--reference-dir",
                             "--self-check-output", "--cache-dir", "cpu-fp32-reference",
                             "ane_used=false", "formal_ane_success=false", "reference path only",
                             "without listening", "EmbeddingGemma 2", "Core ML", "coreml",
                             "fp16", "embed_64", "cpuAndNeuralEngine", "0.999", "ane_used=true",
                             "exit code 1", "exit code 2"}) {
    check(r.stdout_text.find(needle) != std::string::npos, std::string("--help mentions ") + needle);
  }
}

void test_cli_rejections(const std::string &exe, const std::string &model_dir, const std::string &ref_dir,
                         const std::string &temp_root) {
  std::printf("\n[cli rejections]\n");
  {
    const RunResult r = run_process(exe, {"--self-check"}, "", 10000);
    check(r.exit_code == 2 && !r.timed_out && r.stderr_text.find("model") != std::string::npos,
          "--self-check without -m exits 2 and names the missing model");
  }
  {
    const RunResult r = run_process(exe, {"-m", temp_root + "/does-not-exist", "--self-check"}, "", 10000);
    check(r.exit_code == 2 && r.stderr_text.find("does-not-exist") != std::string::npos,
          "non-existent model directory exits 2 and names the path");
  }
  {
    const RunResult r = run_process(exe, {"-m", model_dir, "--self-check", "--ane-segment"}, "", 30000);
    check(r.exit_code == 2 && r.stderr_text.find("--ane-segment") != std::string::npos &&
              r.stderr_text.find("WeMM") != std::string::npos,
          "--ane-segment on a Gemma Core ML model exits 2 and stays WeMM-only");
  }
  {
    const RunResult r = run_process(exe, {"-m", model_dir, "--self-check", "--chunk-size", "8"}, "", 30000);
    check(r.exit_code == 2 && r.stderr_text.find("--chunk-size") != std::string::npos &&
              r.stderr_text.find("WeMM") != std::string::npos,
          "--chunk-size on a Gemma Core ML model exits 2 and stays WeMM-only");
  }
  {
    const RunResult r = run_process(exe, {"-m", model_dir, "--self-check", "--reference-dir", temp_root + "/no-such-ref"},
                                   "", 30000);
    check(r.exit_code == 2 && r.stderr_text.find("reference directory") != std::string::npos,
          "missing Gemma reference directory exits 2 and names reference directory");
  }
  {
    const std::string ref_copy = temp_root + "/ref-wrong-model";
    copy_reference_dir(ref_dir, ref_copy);
    std::string manifest = read_file(ref_copy + "/manifest.json");
    const std::string needle = "\"id\": \"google/embeddinggemma-2\"";
    const std::size_t pos = manifest.find(needle);
    if (pos != std::string::npos) manifest.replace(pos, needle.size(), "\"id\": \"other/model\"");
    write_file(ref_copy + "/manifest.json", manifest);
    const RunResult r = run_process(exe, {"-m", model_dir, "--self-check", "--reference-dir", ref_copy}, "", 30000);
    check(r.exit_code == 2 && r.stderr_text.find("belongs to model") != std::string::npos,
          "reference manifest for another model exits 2 with explicit model mismatch");
  }
  {
    const std::string ref_copy = temp_root + "/ref-missing-mrl";
    copy_reference_dir(ref_dir, ref_copy);
    fs::remove(ref_copy + "/mrl_manifest.json");
    const RunResult r = run_process(exe, {"-m", model_dir, "--self-check", "--reference-dir", ref_copy}, "", 30000);
    check(r.exit_code == 2 && r.stderr_text.find("mrl_manifest.json") != std::string::npos,
          "missing MRL reference manifest exits 2 and names mrl_manifest.json");
  }
}

void check_report(const ghostane::Json &report, const std::string &model_dir, const std::string &ref_dir,
                  const ghostane::Json &official, const ghostane::Json &mrl, const std::string &cache_dir) {
  std::printf("\n[report structure and values]\n");
  check(report.at("mode").as_string() == "self-check", "report mode is self-check");
  check(report.at("status").as_string() == "passed", "report status passed");
  check(report.at("device").as_string() == "coreml-cpuAndNeuralEngine", "report device is coreml-cpuAndNeuralEngine");
  check(report.at("profile").as_string() == "fp16", "report profile is actual fp16");
  check(report.at("requested_quant").as_string() == "original", "report requested_quant original");
  check(report.at("source_dtype").as_string() == "fp16-mlprogram+bf16-embedding-table",
        "report source_dtype names fp16 ML Program + bf16 embedding table");
  check(report.at("ane_used").is_bool() && report.at("ane_used").as_bool(), "report ane_used true for Core ML ANE path");
  check(report.at("formal_ane_success").is_bool() && !report.at("formal_ane_success").as_bool(),
        "report formal_ane_success false (offline self-check)");
  check(report.at("reference_only").is_bool() && !report.at("reference_only").as_bool(),
        "report reference_only false (model actually executed)");
  check(report.at("offline_self_check").as_bool(), "report marks offline_self_check true");
  const std::string scope = report.at("scope_note").as_string();
  check(scope.find("OFFLINE") != std::string::npos || scope.find("Offline") != std::string::npos || scope.find("offline") != std::string::npos,
        "scope_note states offline self-check scope");
  check(scope.find("does not establish") != std::string::npos, "scope_note does not claim formal service/ANE occupancy");

  const ghostane::Json &model = report.at("model");
  check(model.at("id").as_string() == "google/embeddinggemma-2", "report names official model id");
  check(model.at("name").as_string() == "embeddinggemma-2", "report names engine model embeddinggemma-2");
  check(model.at("revision").as_string() == official.at("model").at("revision").as_string(), "report records official revision");
  check(model.at("directory").as_string() == model_dir, "report records source directory");
  check(model.at("weight_source").as_string() == "coreml-mlpackage", "report weight source is coreml-mlpackage");
  check(model.at("source_read_only").as_bool(), "report source_read_only true");
  check(model.at("python_required").is_bool() && !model.at("python_required").as_bool(), "report python_required false");
  check(model.at("profile").as_string() == "fp16" && model.at("effective_profile").as_string() == "fp16",
        "model records actual effective profile fp16");
  check(model.at("requested_quant").as_string() == "original", "model records requested_quant original");
  check(model.at("function").as_string() == "embed_64" && model.at("bucket_tokens").as_int() == 64,
        "model records function embed_64 and 64-token bucket");
  const ghostane::Json &files = model.at("files");
  for (const char *relative : {"EmbeddingGemma2Text.mlpackage/Manifest.json",
                              "EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel",
                              "EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/weights/weight.bin",
                              "embeddings.bf16", "tokenizer.json"}) {
    const std::string full = model_dir + "/" + relative;
    const ghostane::Json *entry = files.find(relative);
    check(entry != nullptr && entry->is_object(), std::string("model.files records ") + relative);
    if (entry != nullptr) {
      check(entry->at("sha256").as_string() == ghostane::sha256_file(full), std::string("model.files sha256 matches ") + relative);
      check(static_cast<std::uintmax_t>(entry->at("bytes").as_int64()) == fs::file_size(full),
            std::string("model.files bytes matches ") + relative);
    }
  }

  const ghostane::Json &reference = report.at("reference");
  check(reference.at("directory").as_string() == ref_dir, "reference records directory");
  check(reference.at("manifest_sha256").as_string() == ghostane::sha256_file(ref_dir + "/manifest.json"),
        "reference records manifest SHA-256");
  check(reference.at("cases_json_sha256").as_string() == ghostane::sha256_file(ref_dir + "/cases.json"),
        "reference records cases.json SHA-256");
  check(reference.at("mrl_manifest_sha256").as_string() == ghostane::sha256_file(ref_dir + "/mrl_manifest.json"),
        "reference records mrl_manifest SHA-256");
  check(reference.at("mrl_cases_json_sha256").as_string() == ghostane::sha256_file(ref_dir + "/mrl_cases.json"),
        "reference records mrl_cases.json SHA-256");
  check(reference.at("model_id").as_string() == "google/embeddinggemma-2", "reference records model id");
  check(reference.at("profile").as_string() == "official-pytorch-fp32-cpu", "reference records official profile");
  check(reference.at("dimensions").as_array().size() == 4, "reference records four MRL dimensions");

  const ghostane::Json &execution = report.at("execution");
  check(execution.at("backend").as_string() == "coreml", "execution backend coreml");
  check(execution.at("compute_units").as_string() == "cpuAndNeuralEngine", "execution compute_units cpuAndNeuralEngine");
  check(execution.at("function").as_string() == "embed_64" && execution.at("bucket_tokens").as_int() == 64,
        "execution function embed_64 bucket 64");
  check(execution.at("ane_used").as_bool(), "execution ane_used true");
  check(execution.at("formal_ane_success").is_bool() && !execution.at("formal_ane_success").as_bool(),
        "execution formal_ane_success false");
  check(execution.at("runtime_ane_trace_collected").is_bool() && !execution.at("runtime_ane_trace_collected").as_bool(),
        "execution records no runtime ANE trace was collected by offline self-check");
  check(execution.at("compute_plan_ops").as_int64() > 0 && execution.at("compute_plan_neural_engine_ops").as_int64() > 0,
        "execution records real compute plan ops and neural_engine ops");
  check(execution.at("compute_plan_neural_engine_weight").as_number() >= 0.999, "execution neural_engine preferred weight is 1.0");

  const ghostane::Json &thresholds = report.at("thresholds");
  check(thresholds.at("cosine_min").as_number() == 0.999, "threshold cosine_min 0.999 for high-precision source FP16");
  check(thresholds.at("normalized_l2_norm_atol").as_number() == 1e-5, "threshold normalized L2 norm atol 1e-5");
  check(thresholds.at("raw_l2_norm_atol").as_number() == 0.005, "threshold raw L2 norm atol 0.005");
  check(thresholds.at("profile").as_string() == "fp16", "thresholds profile fp16");

  const ghostane::Json &cache = report.at("cache");
  check(cache.at("root").is_string() && !cache.at("root").as_string().empty(), "cache records root");
  if (!cache_dir.empty()) {
    check(cache.at("root").as_string() == cache_dir && cache.at("source").as_string() == "cli:--cache-dir",
          "cache records CLI --cache-dir root and source");
  }
  check(cache.at("profile").as_string() == "fp16" && cache.at("compute_units").as_string() == "cpuAndNeuralEngine",
        "cache records actual profile and compute units");
  check(cache.at("compile_calls").is_number() && cache.at("conversion_calls").is_number(),
        "cache records compile/conversion call counts");

  const ghostane::Json &summary = report.at("summary");
  check(summary.at("cases_total").as_int() == 9 && summary.at("cases_passed").as_int() == 9,
        "summary: 9/9 cases passed");
  check(summary.at("checks_total").as_int() == 99 && summary.at("checks_passed").as_int() == 99 &&
            summary.at("checks_failed").as_int() == 0,
        "summary: 99/99 checks passed, 0 failed");
  check(summary.at("all_passed").as_bool(), "summary all_passed true");
  check(report.at("checks").as_array().size() == 99, "report has 99 check entries");
  check(report.at("failures").as_array().empty(), "report has no failures");
  bool every_check_shaped = true;
  for (const ghostane::Json &entry : report.at("checks").as_array()) {
    const std::string case_id = entry.at("case").as_string();
    const std::string bucket = entry.at("bucket").as_string();
    const bool shape_ok = entry.at("model").as_string() == "google/embeddinggemma-2" &&
                          entry.at("profile").as_string() == "fp16" && entry.at("passed").as_bool() &&
                          entry.find("deviation") != nullptr && entry.at("deviation").is_object() &&
                          !case_id.empty() && bucket.rfind("embed_64/", 0) == 0;
    if (!shape_ok) every_check_shaped = false;
  }
  check(every_check_shaped, "every check entry names model, case, embed_64 bucket, profile and deviation and passed");

  const ghostane::Json &results = report.at("results");
  check(results.as_array().size() == 36, "report has 36 result vectors (9 cases x 4 MRL dimensions)");
  const ghostane::Json &cases = report.at("cases");
  check(cases.as_array().size() == 9, "report has 9 cases");
  const ghostane::Json &timings = report.at("timings_ms");
  check(timings.at("model_load_ms").as_number() >= 0.0 && timings.at("total_ms").as_number() >= 0.0,
        "timings record model_load_ms and total_ms");
  double worst_cosine = 1.0;
  double worst_norm_error = 0.0;
  for (const ghostane::Json &official_case : official.at("cases").as_array()) {
    const std::string id = official_case.at("id").as_string();
    const ghostane::Json *case_json = find_by(cases, "case", id);
    check(case_json != nullptr, "report contains case " + id);
    const ghostane::Json *mrl_case = find_by(mrl.at("cases"), "id", id);
    check(mrl_case != nullptr, "official MRL reference contains case " + id);
    if (case_json == nullptr || mrl_case == nullptr) continue;
    check(case_json->at("passed").as_bool(), "case " + id + " passed");
    check(case_json->at("input").as_string() == official_case.at("input").as_string(), "case " + id + " records input text");
    check(case_json->at("token_bucket").as_string() == "embed_64" && case_json->at("token_bucket_tokens").as_int() == 64,
          "case " + id + " records embed_64 token bucket");
    const ghostane::Json &actual_ids = case_json->at("token_ids");
    const ghostane::Json &golden_ids = official_case.at("token_ids");
    bool tokens_equal = actual_ids.as_array().size() == golden_ids.as_array().size();
    if (tokens_equal) {
      for (std::size_t i = 0; i < actual_ids.as_array().size(); ++i) {
        if (actual_ids.as_array()[i].as_int64() != golden_ids.as_array()[i].as_int64()) tokens_equal = false;
      }
    }
    check(tokens_equal, "case " + id + " token ids exactly match official tokenization");
    check(case_json->at("token_count").as_int() == official_case.at("token_count").as_int(),
          "case " + id + " token_count matches official");
    check(case_json->at("raw_finite").as_bool(), "case " + id + " raw Core ML output finite");
    check(std::fabs(case_json->at("raw_l2_norm_abs_error").as_number()) <= 0.005,
          "case " + id + " raw output unit norm within 0.005");
    check(case_json->at("vectors").as_array().size() == 4, "case " + id + " has 4 MRL vector buckets");
    check(timings.contains("tokenize_" + id + "_ms") && timings.contains("embed_" + id + "_ms"),
          "timings record tokenize/embed for " + id);
    for (const int dim : {128, 256, 512, 768}) {
      const ghostane::Json *summary_vec = find_by_int(case_json->at("vectors"), "dimension", dim);
      check(summary_vec != nullptr, "case " + id + " vectors summary has dimension " + std::to_string(dim));
      if (summary_vec != nullptr) {
        const std::string bucket = "mrl/" + std::to_string(dim);
        check(summary_vec->at("bucket").as_string() == bucket, "case " + id + " summary bucket " + bucket);
        check(summary_vec->at("token_bucket").as_string() == "embed_64", "case " + id + " summary token bucket embed_64");
        check(summary_vec->at("passed").as_bool() && summary_vec->at("finite").as_bool() &&
                  summary_vec->at("norm_ok").as_bool() && summary_vec->at("cosine_ok").as_bool(),
              "case " + id + " dim " + std::to_string(dim) + " finite/norm/cosine checks pass");
        check(summary_vec->at("cosine").as_number() >= 0.999, "case " + id + " dim " + std::to_string(dim) + " cosine >= 0.999");
        check(summary_vec->at("l2_norm_abs_error").as_number() <= 1e-5,
              "case " + id + " dim " + std::to_string(dim) + " L2 norm error <= 1e-5");
        check(summary_vec->at("threshold").as_number() == 0.999 && summary_vec->at("norm_tolerance").as_number() == 1e-5,
              "case " + id + " dim " + std::to_string(dim) + " records thresholds");
        worst_cosine = std::min(worst_cosine, summary_vec->at("cosine").as_number());
        worst_norm_error = std::max(worst_norm_error, summary_vec->at("l2_norm_abs_error").as_number());
      }
      const ghostane::Json *result = nullptr;
      for (const ghostane::Json &item : results.as_array()) {
        if (item.at("case").as_string() == id && static_cast<int>(item.at("dimension").as_int64()) == dim) {
          result = &item;
          break;
        }
      }
      check(result != nullptr, "results contains " + id + " dim " + std::to_string(dim));
      if (result == nullptr) continue;
      const ghostane::Json &embedding = result->at("embedding");
      check(static_cast<int>(embedding.as_array().size()) == dim, "result embedding length matches dimension");
      check(all_finite_json(embedding), "result embedding values are finite");
      std::vector<float> candidate;
      for (const ghostane::Json &x : embedding.as_array()) candidate.push_back(static_cast<float>(x.as_number()));
      const ghostane::Json &source = dim == 768 ? official_case.at("embedding") : mrl_case->at("mrl_embeddings").at(std::to_string(dim));
      std::vector<float> reference;
      for (const ghostane::Json &x : source.as_array()) reference.push_back(static_cast<float>(x.as_number()));
      check(candidate.size() == reference.size(), "result and reference dimensions match for " + id + " dim " + std::to_string(dim));
      if (candidate.size() == reference.size()) {
        const double cosine = cosine_of(candidate, reference);
        const double norm_error = std::fabs(norm_of(candidate) - 1.0);
        check(cosine >= 0.999, "independent cosine >= 0.999 for " + id + " dim " + std::to_string(dim) + " (got " + std::to_string(cosine) + ")");
        check(norm_error <= 1e-5, "independent L2 norm error <= 1e-5 for " + id + " dim " + std::to_string(dim) + " (got " + std::to_string(norm_error) + ")");
      }
    }
  }
  std::printf("info worst report cosine=%.9f worst report L2 norm error=%.9g\n", worst_cosine, worst_norm_error);

  // Bucket naming coverage for the raw/native/tokenization checks.
  std::set<std::string> buckets;
  for (const ghostane::Json &entry : report.at("checks").as_array()) {
    if (entry.at("case").as_string() == "text-en-short") buckets.insert(entry.at("bucket").as_string());
  }
  for (const char *bucket : {"embed_64/tokenization/input_ids", "embed_64/raw/finite_unit_norm",
                             "embed_64/native/cosine_vs_official", "embed_64/mrl/128/finite_unit_norm",
                             "embed_64/mrl/128/cosine_vs_official", "embed_64/mrl/256/cosine_vs_official",
                             "embed_64/mrl/512/cosine_vs_official", "embed_64/mrl/768/finite_unit_norm",
                             "embed_64/mrl/768/cosine_vs_official"}) {
    check(buckets.count(bucket) > 0, std::string("checks include bucket ") + bucket);
  }
}

void test_positive(const std::string &exe, const std::string &model_dir, const std::string &ref_dir,
                   const std::string &temp_root, const std::string &cache_dir) {
  std::printf("\n[real Core ML model + official golden vectors: output-file mode]\n");
  const std::string report_path = temp_root + "/gemma-selfcheck-report.json";
  std::vector<std::string> args{"-m", model_dir, "--self-check", "--reference-dir", ref_dir,
                                 "--self-check-output", report_path};
  if (!cache_dir.empty()) {
    args.push_back("--cache-dir");
    args.push_back(cache_dir);
  }
  const RunResult r = run_process(exe, args, "", 600000);
  check(!r.timed_out && r.exit_code == 0, "positive Gemma self-check exits 0 (code " + std::to_string(r.exit_code) + ")");
  check(r.stdout_text.find("self-check PASSED") != std::string::npos, "summary reports PASSED on stdout");
  check(r.stdout_text.find("device: coreml-cpuAndNeuralEngine") != std::string::npos, "summary states Core ML ANE device");
  check(r.stdout_text.find("profile: fp16") != std::string::npos, "summary states actual profile fp16");
  check(r.stdout_text.find("ane_used: true") != std::string::npos, "summary states ane_used: true");
  check(r.stdout_text.find("formal_ane_success: false") != std::string::npos, "summary states formal_ane_success: false");
  check(r.stdout_text.find("does not establish") != std::string::npos, "summary carries offline self-check scope note");
  check(r.stderr_text.find(report_path) != std::string::npos, "stderr confirms report written to path");
  ghostane::Json report;
  try {
    report = ghostane::Json::parse(read_file(report_path));
  } catch (const std::exception &e) {
    check(false, std::string("report JSON parses: ") + e.what());
    return;
  }
  check(true, "report JSON parses");
  const ghostane::Json official = ghostane::Json::parse(read_file(ref_dir + "/cases.json"));
  const ghostane::Json mrl = ghostane::Json::parse(read_file(ref_dir + "/mrl_cases.json"));
  check_report(report, model_dir, ref_dir, official, mrl, cache_dir);
}

void test_stdout_auto_discovery_no_listen(const std::string &exe, const std::string &model_dir, const std::string &ref_dir,
                                          const std::string &cache_dir) {
  std::printf("\n[stdout report mode + auto-discovered reference + never listens]\n");
  const std::string abs_ref = fs::absolute(ref_dir).lexically_normal().string();
  const std::size_t marker = abs_ref.find("/tools/gemma_embedding_reference/references/");
  const std::string repo_root = marker == std::string::npos ? std::string() : abs_ref.substr(0, marker);
  if (repo_root.empty()) {
    ++g_skips;
    check(false, "reference directory is not under tools/gemma_embedding_reference/references (cannot test auto-discovery)");
    return;
  }
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  if (fd < 0 || ::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 || ::listen(fd, 1) != 0) {
    std::perror("bind/listen");
    std::exit(2);
  }
  socklen_t len = sizeof(addr);
  ::getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &len);
  const unsigned port = ntohs(addr.sin_port);
  std::vector<std::string> args{"-m", model_dir, "--self-check", "--host", "127.0.0.1", "--port", std::to_string(port)};
  if (!cache_dir.empty()) {
    args.push_back("--cache-dir");
    args.push_back(cache_dir);
  }
  const RunResult r = run_process(exe, args, repo_root, 600000);
  ::close(fd);
  check(!r.timed_out && r.exit_code == 0, "auto-discovered Gemma self-check exits 0 even with --port bound");
  check(r.stderr_text.find("listening") == std::string::npos, "self-check never logs a listening port");
  check(r.stderr_text.find("self-check PASSED") != std::string::npos, "stdout-report mode prints summary to stderr");
  bool parsed = false;
  try {
    const ghostane::Json stdout_report = ghostane::Json::parse(r.stdout_text);
    parsed = stdout_report.at("status").as_string() == "passed" &&
             stdout_report.at("mode").as_string() == "self-check" &&
             stdout_report.at("results").as_array().size() == 36 &&
             stdout_report.at("summary").at("all_passed").as_bool();
  } catch (...) {
  }
  check(parsed, "without --self-check-output the JSON report is printed to stdout");
}

void test_negative_controls(const std::string &exe, const std::string &model_dir, const std::string &ref_dir,
                            const std::string &temp_root, const std::string &cache_dir) {
  std::printf("\n[negative controls: tampered golden references]\n");
  auto run_tampered = [&](const std::string &name, const std::function<void(const std::string &)> &mutate,
                          const std::string &expected_case, const std::string &expected_bucket,
                          const std::string &expected_reason) {
    const std::string ref_copy = temp_root + "/tampered-" + name;
    copy_reference_dir(ref_dir, ref_copy);
    mutate(ref_copy);
    const std::string out_path = temp_root + "/tampered-" + name + ".json";
    std::vector<std::string> args{"-m", model_dir, "--self-check", "--reference-dir", ref_copy,
                                   "--self-check-output", out_path};
    if (!cache_dir.empty()) {
      args.push_back("--cache-dir");
      args.push_back(cache_dir);
    }
    const RunResult r = run_process(exe, args, "", 600000);
    check(!r.timed_out && r.exit_code == 1, "tampered " + name + " fails with exit code 1 (got " + std::to_string(r.exit_code) + ")");
    check(r.stdout_text.find("self-check FAILED") != std::string::npos, "tampered " + name + " prints FAILED summary");
    const std::string prefix = "FAIL model=google/embeddinggemma-2 case=" + expected_case + " bucket=" + expected_bucket + " profile=fp16";
    check(r.stdout_text.find(prefix) != std::string::npos, "tampered " + name + " failure line names model/case/bucket/profile");
    ghostane::Json rep;
    try {
      rep = ghostane::Json::parse(read_file(out_path));
    } catch (const std::exception &e) {
      check(false, "tampered " + name + " report parses: " + e.what());
      return;
    }
    check(rep.at("status").as_string() == "failed", "tampered " + name + " report status failed");
    check(rep.at("profile").as_string() == "fp16" && rep.at("device").as_string() == "coreml-cpuAndNeuralEngine" &&
              rep.at("ane_used").as_bool() && rep.at("formal_ane_success").is_bool() && !rep.at("formal_ane_success").as_bool(),
          "tampered " + name + " report keeps device/profile/ANE fields");
    check(!rep.at("summary").at("all_passed").as_bool() && rep.at("summary").at("cases_passed").as_int() == 8,
          "tampered " + name + " report marks 8/9 cases passed");
    const ghostane::Json &failures = rep.at("failures");
    const ghostane::Json *match = nullptr;
    for (const ghostane::Json &f : failures.as_array()) {
      if (f.at("case").as_string() == expected_case && f.at("bucket").as_string() == expected_bucket) match = &f;
    }
    check(failures.as_array().size() == 1, "tampered " + name + " lists exactly the affected failure");
    check(match != nullptr, "tampered " + name + " failure names case " + expected_case + " and bucket " + expected_bucket);
    if (match != nullptr) {
      check(match->at("model").as_string() == "google/embeddinggemma-2", "tampered failure names model");
      check(match->at("profile").as_string() == "fp16", "tampered failure names profile fp16");
      check(!match->at("passed").as_bool(), "tampered failure passed false");
      const ghostane::Json *dev = match->find("deviation");
      check(dev != nullptr && dev->is_object(), "tampered failure includes deviation");
      if (dev != nullptr) {
        if (expected_reason == "non-finite") {
          const ghostane::Json *reason = dev->find("reason");
          check(reason != nullptr && reason->is_string() && reason->as_string().find("non-finite") != std::string::npos,
                "tampered " + name + " deviation carries non-finite reason");
          check(match->at("actual").is_null(), "tampered " + name + " reports null actual cosine for non-finite reference");
          check(match->at("reference_finite").is_bool() && !match->at("reference_finite").as_bool(),
                "tampered " + name + " marks reference_finite false");
        } else {
          const ghostane::Json *gap = dev->find("cosine_gap");
          const ghostane::Json *mad = dev->find("max_abs_diff");
          check(gap != nullptr && gap->is_number() && gap->as_number() > 0.0005, "tampered " + name + " deviation has cosine_gap");
          check(mad != nullptr && mad->is_number() && mad->as_number() > 0.1, "tampered " + name + " deviation has max_abs_diff");
        }
      }
    }
  };

  // 1. Offset the native 768-dimensional golden embedding for text-en-short.
  run_tampered("native-offset", [&](const std::string &dir) {
    const bool ok = replace_reference_number(dir + "/cases.json", "\"id\": \"text-en-short\"", "\"embedding\": [",
      [](double v) { char buf[64]; std::snprintf(buf, sizeof(buf), "%.17g", v + 2.0); return std::string(buf); });
    if (!ok) { std::fprintf(stderr, "tamper native-offset failed\n"); std::exit(2); }
  }, "text-en-short", "embed_64/native/cosine_vs_official", "");

  // 2. Offset the MRL 512-dimensional golden embedding for text-code.
  run_tampered("mrl-offset", [&](const std::string &dir) {
    const bool ok = replace_reference_number(dir + "/mrl_cases.json", "\"id\": \"text-code\"", "\"512\": [",
      [](double v) { char buf[64]; std::snprintf(buf, sizeof(buf), "%.17g", v + 2.0); return std::string(buf); });
    if (!ok) { std::fprintf(stderr, "tamper mrl-offset failed\n"); std::exit(2); }
  }, "text-code", "embed_64/mrl/512/cosine_vs_official", "");

  // 3. Non-finite golden value for text-zh-basic native embedding (JSON 1e999 -> +inf).
  run_tampered("nonfinite-reference", [&](const std::string &dir) {
    const bool ok = replace_reference_number(dir + "/cases.json", "\"id\": \"text-zh-basic\"", "\"embedding\": [",
      [](double) { return std::string("1e999"); });
    if (!ok) { std::fprintf(stderr, "tamper nonfinite-reference failed\n"); std::exit(2); }
  }, "text-zh-basic", "embed_64/native/cosine_vs_official", "non-finite");
}

}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 4) {
    std::fprintf(stderr, "usage: offline_selfcheck_tests <ghost-ane-embed> <gemma-model-dir> <gemma-reference-dir> [cache-dir]\n");
    return 2;
  }
  const std::string exe = argv[1];
  const std::string model_dir = argv[2];
  const std::string ref_dir = argv[3];
  std::string cache_dir = argc > 4 ? argv[4] : "";
  if (cache_dir.empty()) {
    if (const char *env = std::getenv("GHOSTANE_TEST_CACHE_DIR"); env != nullptr) cache_dir = env;
  }
  if (::access(exe.c_str(), X_OK) != 0) {
    std::fprintf(stderr, "not executable: %s\n", exe.c_str());
    return 2;
  }
  test_help(exe);
  const bool have_gemma_model = fs::is_directory(model_dir + "/EmbeddingGemma2Text.mlpackage");
  const bool have_reference = fs::is_regular_file(ref_dir + "/manifest.json") && fs::is_regular_file(ref_dir + "/cases.json") &&
                              fs::is_regular_file(ref_dir + "/mrl_manifest.json") && fs::is_regular_file(ref_dir + "/mrl_cases.json");
  if (!have_gemma_model) {
    ++g_skips;
    std::printf("\nSKIP real Gemma Core ML self-check: model package not found at %s/EmbeddingGemma2Text.mlpackage\n", model_dir.c_str());
  } else if (!have_reference) {
    ++g_skips;
    std::printf("\nSKIP real Gemma Core ML self-check: golden reference files missing at %s\n", ref_dir.c_str());
  } else {
    const std::string temp_root = make_temp_dir();
    const DirSnapshot model_before = snapshot_dir(model_dir);
    const DirSnapshot ref_before = snapshot_dir(ref_dir);
    test_cli_rejections(exe, model_dir, ref_dir, temp_root);
    test_positive(exe, model_dir, ref_dir, temp_root, cache_dir);
    test_stdout_auto_discovery_no_listen(exe, model_dir, ref_dir, cache_dir);
    test_negative_controls(exe, model_dir, ref_dir, temp_root, cache_dir);
    const DirSnapshot model_after = snapshot_dir(model_dir);
    const DirSnapshot ref_after = snapshot_dir(ref_dir);
    check(same_snapshot(model_before, model_after), "model source directory is unchanged after all self-check runs (read-only)");
    check(same_snapshot(ref_before, ref_after), "golden reference directory is unchanged after all self-check runs (read-only)");
    remove_tree(temp_root);
  }
  std::printf("\n%d checks, %d failures, %d skipped groups\n", g_checks, g_failures, g_skips);
  return g_failures == 0 ? 0 : 1;
}
