// Black-box acceptance tests for T22: WeMM 0.9B first ANE compute segment.
//
// Drives the real ghost-ane-embed process through its public CLI:
//   --self-check --ane-segment runs layer 0 GDN input projection on the real
//   private AppleNeuralEngine backend, reuses T20 CPU FP32 GDN recurrence, then
//   runs the output projection on ANE and checks finite/cosine/norm metrics
//   against CPU FP32 T20 output and the T19 official PyTorch checkpoint.
// It also covers unavailable private interfaces (dlopen / class resolution),
// tampered golden references, T20 isolation, help/CLI rejection, and read-only
// source discipline.

#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "json_dom.h"
#include "wemm_npz.h"

namespace fs = std::filesystem;

namespace {

int g_checks = 0;
int g_failures = 0;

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
  std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/ghostane-t22-XXXXXX";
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

void copy_file(const std::string &from, const std::string &to) {
  fs::copy_file(from, to, fs::copy_options::overwrite_existing);
}

struct RunResult {
  int exit_code = -1;
  bool timed_out = false;
  std::string stdout_text;
  std::string stderr_text;
};

RunResult run_process(const std::string &exe, const std::vector<std::string> &args,
                      const std::string &cwd, int timeout_ms,
                      const std::map<std::string, std::string> &env = {}) {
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
    ::unsetenv("GHOSTANE_ANE_LIBRARY_PATH");
    for (const auto &entry : env) ::setenv(entry.first.c_str(), entry.second.c_str(), 1);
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
      snap.entries[entry.path().filename().string()] = {
          static_cast<std::uintmax_t>(st.st_size),
          static_cast<long long>(st.st_mtimespec.tv_sec) * 1000000000LL + st.st_mtimespec.tv_nsec};
    }
  }
  return snap;
}

const ghostane::Json *find_by(const ghostane::Json &array, const std::string &key, const std::string &value) {
  for (const ghostane::Json &item : array.as_array()) {
    const ghostane::Json *field = item.find(key);
    if (field != nullptr && field->is_string() && field->as_string() == value) return &item;
  }
  return nullptr;
}

const ghostane::Json *find_check(const ghostane::Json &report, const std::string &case_id,
                                 const std::string &bucket) {
  for (const ghostane::Json &item : report.at("checks").as_array()) {
    if (item.at("case").as_string() == case_id && item.at("bucket").as_string() == bucket) return &item;
  }
  return nullptr;
}

double cosine_of(const std::vector<float> &a, const std::vector<float> &b) {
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

double norm_of(const std::vector<float> &v) {
  double sum = 0.0;
  for (const float x : v) sum += static_cast<double>(x) * x;
  return std::sqrt(sum);
}

void copy_reference_dir(const std::string &src, const std::string &dst) {
  fs::create_directories(dst);
  for (const auto &entry : fs::directory_iterator(src)) {
    if (!entry.is_regular_file()) continue;
    copy_file(entry.path().string(), (fs::path(dst) / entry.path().filename()).string());
  }
}

void tamper_npz_entry(const std::string &npz_path, const std::string &key,
                      const std::function<void(std::vector<float> &)> &mutate) {
  auto arrays = ghostane::read_npz(npz_path);
  auto it = arrays.find(key);
  if (it == arrays.end()) {
    std::fprintf(stderr, "tamper: key '%s' not found in %s\n", key.c_str(), npz_path.c_str());
    std::exit(2);
  }
  mutate(it->second.values);
  ghostane::write_npz(npz_path, arrays);
}

void test_help(const std::string &exe) {
  std::printf("\n[help]\n");
  const RunResult r = run_process(exe, {"--help"}, "", 10000);
  check(r.exit_code == 0 && !r.timed_out, "--help exits 0");
  for (const char *needle : {"--self-check", "--ane-segment", "-m, --model", "--reference-dir",
                             "--self-check-output", "cpu-fp32-reference", "ane_used=false",
                             "formal_ane_success=false", "CPU", "reference path only",
                             "without listening", "private", "AppleNeuralEngine", "IOSurface"}) {
    check(r.stdout_text.find(needle) != std::string::npos, std::string("--help mentions ") + needle);
  }
}

void test_cli_rejections(const std::string &exe) {
  std::printf("\n[cli rejections]\n");
  {
    const RunResult r = run_process(exe, {"--ane-segment"}, "", 10000);
    check(r.exit_code != 0 && r.exit_code != 127, "--ane-segment without --self-check is rejected");
    check(r.stderr_text.find("--self-check") != std::string::npos, "rejection names --self-check");
  }
  {
    const RunResult r = run_process(exe, {"--self-check", "--ane-segment"}, "", 10000);
    check(r.exit_code != 0 && r.exit_code != 127, "--self-check --ane-segment without -m is rejected");
    check(r.stderr_text.find("model") != std::string::npos, "missing model diagnostic mentions model");
  }
}

void test_backend_diagnostics_and_isolation(const std::string &exe, const std::string &temp_root,
                                             const std::string &model_dir, const std::string &ref_dir) {
  std::printf("\n[unavailable private backend diagnostics and T20 isolation]\n");
  {
    // Simulate an unavailable framework path: the loader must fail cleanly at dlopen.
    const std::string missing_lib = temp_root + "/missing/AppleNeuralEngine.framework/AppleNeuralEngine";
    const RunResult r = run_process(exe, {"-m", model_dir, "--self-check", "--ane-segment",
                                           "--reference-dir", ref_dir}, "", 60000,
                                    {{"GHOSTANE_ANE_LIBRARY_PATH", missing_lib}});
    check(!r.timed_out && r.exit_code != 0 && r.exit_code != 127,
          "unavailable ANE framework path exits non-zero without crashing (code " +
              std::to_string(r.exit_code) + ")");
    check(r.stderr_text.find("stage=dlopen") != std::string::npos,
          "unavailable framework diagnostic names stage=dlopen");
    check(r.stderr_text.find(missing_lib) != std::string::npos,
          "unavailable framework diagnostic names the library path");
    check(r.stderr_text.find("ANE") != std::string::npos, "unavailable framework diagnostic names ANE");
  }
  {
    // A loadable library without the private classes: diagnose class resolution.
    const RunResult r = run_process(exe, {"-m", model_dir, "--self-check", "--ane-segment",
                                           "--reference-dir", ref_dir}, "", 60000,
                                    {{"GHOSTANE_ANE_LIBRARY_PATH", "/usr/lib/libSystem.B.dylib"}});
    check(!r.timed_out && r.exit_code != 0 && r.exit_code != 127,
          "library without ANE classes exits non-zero without crashing (code " +
              std::to_string(r.exit_code) + ")");
    check(r.stderr_text.find("stage=resolve_classes") != std::string::npos,
          "missing classes diagnostic names stage=resolve_classes");
    check(r.stderr_text.find("_ANEInMemoryModel") != std::string::npos,
          "missing classes diagnostic names required class _ANEInMemoryModel");
    check(r.stderr_text.find("_ANEClient") != std::string::npos,
          "missing classes diagnostic names required class _ANEClient");
  }
  {
    // Existing T20 CPU self-check must stay completely independent from the private backend.
    const std::string report_path = temp_root + "/t20-isolated-report.json";
    const RunResult r = run_process(exe, {"-m", model_dir, "--self-check", "--reference-dir", ref_dir,
                                           "--self-check-output", report_path}, "", 120000,
                                    {{"GHOSTANE_ANE_LIBRARY_PATH", temp_root + "/nonexistent"}});
    check(!r.timed_out && r.exit_code == 0, "T20 --self-check still succeeds with unavailable ANE library");
    check(r.stdout_text.find("CPU FP32 reference") != std::string::npos,
          "T20 summary remains CPU FP32 reference");
    try {
      const ghostane::Json rep = ghostane::Json::parse(read_file(report_path));
      check(rep.at("profile").as_string() == "cpu-fp32-reference" &&
                rep.at("ane_used").is_bool() && !rep.at("ane_used").as_bool(),
            "T20 report remains cpu-fp32-reference / ane_used=false");
    } catch (const std::exception &e) {
      check(false, std::string("T20 report parses: ") + e.what());
    }
  }
}

struct OfficialCase {
  std::string id;
  std::vector<float> mixer;
};

void check_numeric_check(const ghostane::Json &report, const std::string &case_id,
                         const std::string &bucket, double min_cosine) {
  const ghostane::Json *c = find_check(report, case_id, bucket);
  check(c != nullptr, "check exists: " + case_id + " / " + bucket);
  if (c == nullptr) return;
  check(c->at("passed").as_bool(), "check passed: " + case_id + " / " + bucket);
  check(c->find("finite") != nullptr && c->at("finite").is_bool() && c->at("finite").as_bool(),
        "finite values: " + case_id + " / " + bucket);
  const ghostane::Json *actual = c->find("actual");
  check(actual != nullptr && actual->is_number() && actual->as_number() >= min_cosine,
        "cosine >= " + std::to_string(min_cosine) + ": " + case_id + " / " + bucket);
  const ghostane::Json *threshold = c->find("threshold");
  check(threshold != nullptr && threshold->is_number() &&
            std::fabs(threshold->as_number() - min_cosine) < 1e-12,
        "threshold recorded: " + case_id + " / " + bucket);
  const ghostane::Json *deviation = c->find("deviation");
  check(deviation != nullptr && deviation->is_object() && deviation->find("max_abs_diff") != nullptr &&
            deviation->find("max_abs_diff")->is_number() &&
            deviation->find("max_abs_diff")->as_number() >= 0.0,
        "max_abs_diff recorded: " + case_id + " / " + bucket);
  const ghostane::Json *gap = deviation != nullptr ? deviation->find("cosine_gap") : nullptr;
  check(gap != nullptr && gap->is_number() && gap->as_number() >= 0.0,
        "cosine_gap recorded: " + case_id + " / " + bucket);
}

void test_real_model(const std::string &exe, const std::string &model_dir, const std::string &ref_dir,
                     const std::string &temp_root, const DirSnapshot &before_snapshot) {
  std::printf("\n[positive: real weights, real private ANE backend, golden references]\n");
  const ghostane::Json manifest = ghostane::Json::parse(read_file(ref_dir + "/manifest.json"));
  constexpr double kCosineMin = 0.999;
  const std::string report_path = temp_root + "/ane-segment-report.json";
  {
    const RunResult r = run_process(exe, {"-m", model_dir, "--self-check", "--ane-segment",
                                           "--reference-dir", ref_dir,
                                           "--self-check-output", report_path}, "", 180000);
    check(!r.timed_out && r.exit_code == 0,
          "positive ANE segment self-check exits 0 (code " + std::to_string(r.exit_code) + ")");
    check(r.stdout_text.find("self-check PASSED") != std::string::npos, "summary reports PASSED");
    check(r.stdout_text.find("ANE") != std::string::npos, "summary names ANE");
    if (r.exit_code != 0) {
      std::printf("stdout:\n%s\nstderr:\n%s\n", r.stdout_text.c_str(), r.stderr_text.c_str());
    }
  }
  ghostane::Json report;
  try {
    report = ghostane::Json::parse(read_file(report_path));
  } catch (const std::exception &e) {
    check(false, std::string("ANE segment report JSON parses: ") + e.what());
    return;
  }
  check(true, "ANE segment report JSON parses");
  check(report.at("mode").as_string() == "ane-segment-self-check", "report mode is ane-segment-self-check");
  check(report.at("status").as_string() == "passed", "report status passed");
  check(report.at("device").as_string() == "ane+cpu", "report device is ane+cpu");
  check(report.at("profile").as_string() == "wemm-ane-fp16-segment-l0-gdn",
        "report profile names ANE FP16 l0 GDN segment");
  check(report.at("ane_used").is_bool() && report.at("ane_used").as_bool(), "report ane_used is true");
  check(report.at("formal_ane_success").is_bool() && !report.at("formal_ane_success").as_bool(),
        "report formal_ane_success stays false (offline segment only)");
  check(report.at("reference_only").is_bool() && !report.at("reference_only").as_bool(),
        "report reference_only is false");
  check(report.at("scope_note").as_string().find("offline") != std::string::npos,
        "scope_note marks offline segment self-check");
  check(report.at("model").at("id").as_string() == "tencent/WeMM-Embedding-Omni-0.9B",
        "report names official model id");
  check(report.at("model").at("revision").as_string() == manifest.at("model").at("revision").as_string(),
        "report records official revision");
  check(report.at("model").at("source_read_only").as_bool(), "report source_read_only true");
  check(report.at("model").at("files").at("model.safetensors").at("sha256").as_string() ==
            manifest.at("model").at("files").at("model.safetensors").at("sha256").as_string(),
        "recorded weights sha256 matches official manifest");
  check(report.at("reference").at("manifest_sha256").is_string(), "reference manifest sha256 recorded");

  const ghostane::Json &backend = report.at("ane_backend");
  check(backend.at("available").as_bool(), "ane_backend.available true");
  check(backend.at("library_path").as_string().find("AppleNeuralEngine.framework") != std::string::npos,
        "ane_backend records AppleNeuralEngine framework path");
  check(backend.at("library_load_mode").as_string().find("RTLD_LOCAL") != std::string::npos,
        "ane_backend uses isolated RTLD_LOCAL loading");
  check(backend.at("shared_connection").as_bool(), "ane_backend _ANEClient sharedConnection is live");
  bool has_client = false, has_imm = false, has_req = false, has_desc = false, has_io = false;
  for (const ghostane::Json &name : backend.at("resolved_classes").as_array()) {
    if (name.as_string() == "_ANEClient") has_client = true;
    if (name.as_string() == "_ANEInMemoryModel") has_imm = true;
    if (name.as_string() == "_ANERequest") has_req = true;
    if (name.as_string() == "_ANEInMemoryModelDescriptor") has_desc = true;
    if (name.as_string() == "_ANEIOSurfaceObject") has_io = true;
  }
  check(has_client && has_imm && has_req && has_desc && has_io,
        "ane_backend lists all resolved private classes");
  const ghostane::Json &dev = backend.at("device_info");
  check(dev.at("has_ane").is_bool() && dev.at("has_ane").as_bool(), "device_info.has_ane true");
  check(dev.at("num_anes").as_int() > 0, "device_info.num_anes > 0");
  check(dev.at("num_ane_cores").as_int() > 0, "device_info.num_ane_cores > 0");
  check(!dev.at("architecture_type").as_string().empty(), "device_info.architecture_type recorded");
  check(dev.at("product_name").is_string(), "device_info.product_name recorded");

  const ghostane::Json &exec = report.at("execution");
  check(exec.at("linear_projection").as_string().find("ANE") != std::string::npos,
        "execution linear_projection is on ANE");
  check(exec.at("gdn_recurrence").as_string().find("CPU FP32") != std::string::npos &&
            exec.at("gdn_recurrence").as_string().find("T20") != std::string::npos,
        "execution GDN recurrence reuses T20 CPU FP32");
  check(exec.at("output_projection").as_string().find("ANE") != std::string::npos,
        "execution output_projection is on ANE");
  check(exec.at("cpu_fallback").is_bool() && !exec.at("cpu_fallback").as_bool(),
        "execution cpu_fallback is false");
  check(exec.at("ane_kernels").as_int() == 2, "execution runs 2 ANE projection kernels");
  check(exec.at("ane_layers").as_int() == 1, "execution covers 1 GDN layer segment");
  check(exec.at("gdn_state_dtype").as_string() == "fp32", "execution GDN state dtype fp32");
  check(exec.at("segment_layer").as_int() == 0 && exec.at("segment_layer_type").as_string() == "linear_attention",
        "execution names layer 0 linear_attention");

  check(report.at("thresholds").at("cosine_min").as_number() == kCosineMin, "threshold cosine_min 0.999");
  check(report.at("thresholds").at("profile").as_string() == "fp16", "threshold profile fp16");
  check(report.at("summary").at("all_passed").as_bool(), "summary all_passed");
  check(report.at("failures").as_array().empty(), "report has no failures");
  check(report.at("checks").as_array().size() ==
            static_cast<std::size_t>(report.at("summary").at("checks_total").as_int64()),
        "checks count matches summary");
  check(report.at("timings_ms").contains("model_load_ms") && report.at("timings_ms").contains("total_ms"),
        "timings record model load and total");
  check(report.at("timings_ms").contains("ane_compile_ms") && report.at("timings_ms").contains("ane_evaluate_ms"),
        "timings record ANE compile and evaluate");

  const ghostane::Json &official_arrays = report.at("results");
  check(official_arrays.is_array() && official_arrays.as_array().size() == 3,
        "results contain 3 layer-0 mixer outputs");
  for (const char *case_id_c : {"text-en-basic", "text-zh-basic", "text-mixed-short"}) {
    const std::string case_id(case_id_c);
    const ghostane::Json *case_json = find_by(report.at("cases"), "case", case_id);
    check(case_json != nullptr, "report contains case " + case_id);
    if (case_json == nullptr) continue;
    check(case_json->at("passed").as_bool(), "case " + case_id + " passed");
    check(case_json->at("final_token_id").as_int() == 248077, "case " + case_id + " ends with <embedding>");
    check(case_json->at("kernels").as_array().size() == 2,
          "case " + case_id + " records 2 ANE kernels");
    check(case_json->at("segment_layer").as_int() == 0, "case " + case_id + " records layer 0");
    check_numeric_check(report, case_id, "ane/in_proj_qkv_vs_cpu_fp32", kCosineMin);
    check_numeric_check(report, case_id, "ane/out_proj_vs_cpu_fp32", kCosineMin);
    check_numeric_check(report, case_id, "segment/mixer_vs_cpu_fp32", kCosineMin);
    check_numeric_check(report, case_id, "segment/mixer_vs_official", kCosineMin);
    const ghostane::Json *gated = find_check(report, case_id, "recurrence/gated_input_vs_cpu_fp32");
    check(gated != nullptr && gated->at("passed").as_bool(),
          "recurrence gated input check passed for " + case_id);
    const ghostane::Json *norm_check = find_check(report, case_id, "segment/mixer_l2_norm");
    check(norm_check != nullptr && norm_check->at("passed").as_bool(),
          "segment mixer L2 norm check passed for " + case_id);

    // Independent black-box verification against the official PyTorch checkpoint array.
    const auto ref_npz = ghostane::read_npz(ref_dir + "/" + case_id + ".npz");
    const auto mixer_it = ref_npz.find("recurrence/layer_00.mixer");
    check(mixer_it != ref_npz.end(), "independent official layer_00 mixer present for " + case_id);
    const ghostane::Json *result = find_by(official_arrays, "case", case_id);
    check(result != nullptr, "result output present for " + case_id);
    if (mixer_it != ref_npz.end() && result != nullptr) {
      check(result->at("layer").as_string() == "recurrence/layer_00.mixer",
            "result names recurrence/layer_00.mixer for " + case_id);
      const ghostane::Json &values = result->at("values");
      check(values.as_array().size() == mixer_it->second.values.size(),
            "result vector length matches official checkpoint for " + case_id);
      std::vector<float> candidate;
      bool finite = true;
      for (const ghostane::Json &v : values.as_array()) {
        if (!v.is_number() || !std::isfinite(v.as_number())) finite = false;
        else candidate.push_back(static_cast<float>(v.as_number()));
      }
      check(finite, "official result vector is finite for " + case_id);
      const double cosine = cosine_of(candidate, mixer_it->second.values);
      check(std::isfinite(cosine) && cosine >= kCosineMin,
            "independent cosine vs official >= 0.999 for " + case_id + " (got " + std::to_string(cosine) + ")");
      const ghostane::Json *official_check = find_check(report, case_id, "segment/mixer_vs_official");
      if (official_check != nullptr && official_check->find("actual") != nullptr &&
          official_check->at("actual").is_number()) {
        check(std::fabs(official_check->at("actual").as_number() - cosine) < 1e-6,
              "reported official cosine matches independent calculation for " + case_id);
      }
      const double candidate_norm = norm_of(candidate);
      const double reference_norm = norm_of(mixer_it->second.values);
      check(candidate_norm > 0.0 && std::isfinite(candidate_norm),
            "candidate mixer has positive finite L2 norm for " + case_id);
      check(std::fabs(candidate_norm - reference_norm) / reference_norm <= 0.01,
            "candidate L2 norm close to official checkpoint for " + case_id);
    }
  }

  std::printf("\n[negative: tampered official checkpoint]\n");
  auto run_tampered = [&](const std::string &name, const std::function<void(const std::string &)> &mutate,
                          const std::string &expected_case, const std::string &expected_reason) {
    const std::string ref_copy = temp_root + "/tampered-" + name;
    copy_reference_dir(ref_dir, ref_copy);
    mutate(ref_copy);
    const std::string out_path = temp_root + "/tampered-" + name + ".json";
    const RunResult r = run_process(exe, {"-m", model_dir, "--self-check", "--ane-segment",
                                           "--reference-dir", ref_copy,
                                           "--self-check-output", out_path}, "", 180000);
    check(!r.timed_out && r.exit_code == 1,
          "tampered " + name + " fails with exit code 1 (got " + std::to_string(r.exit_code) + ")");
    check(r.stdout_text.find("self-check FAILED") != std::string::npos,
          "tampered " + name + " prints FAILED summary");
    check(r.stdout_text.find("profile=wemm-ane-fp16-segment-l0-gdn") != std::string::npos,
          "tampered " + name + " summary names ANE segment profile");
    check(r.stdout_text.find("bucket=segment/mixer_vs_official") != std::string::npos,
          "tampered " + name + " summary names failing bucket");
    ghostane::Json rep;
    try {
      rep = ghostane::Json::parse(read_file(out_path));
    } catch (const std::exception &e) {
      check(false, std::string("tampered " + name + " report parses: ") + e.what());
      return;
    }
    check(rep.at("status").as_string() == "failed", "tampered " + name + " status failed");
    check(rep.at("profile").as_string() == "wemm-ane-fp16-segment-l0-gdn" &&
              rep.at("device").as_string() == "ane+cpu" &&
              rep.at("ane_used").is_bool() && rep.at("ane_used").as_bool() &&
              rep.at("formal_ane_success").is_bool() && !rep.at("formal_ane_success").as_bool(),
          "tampered " + name + " keeps device/profile/ANE fields");
    const ghostane::Json *match = nullptr;
    for (const ghostane::Json &f : rep.at("failures").as_array()) {
      if (f.at("case").as_string() == expected_case &&
          f.at("bucket").as_string() == "segment/mixer_vs_official") match = &f;
    }
    check(match != nullptr, "tampered " + name + " failure names case/bucket");
    if (match != nullptr) {
      check(match->at("model").as_string() == "tencent/WeMM-Embedding-Omni-0.9B",
            "tampered " + name + " failure names model");
      check(match->at("profile").as_string() == "wemm-ane-fp16-segment-l0-gdn",
            "tampered " + name + " failure names profile");
      const ghostane::Json *deviation = match->find("deviation");
      check(deviation != nullptr && deviation->is_object(), "tampered " + name + " has deviation");
      if (deviation != nullptr && expected_reason == "non-finite") {
        const ghostane::Json *reason = deviation->find("reason");
        check(reason != nullptr && reason->is_string() &&
                  reason->as_string().find("non-finite") != std::string::npos,
              "tampered " + name + " reports non-finite reference");
        const ghostane::Json *actual = match->find("actual");
        check(actual != nullptr && actual->is_null(),
              "tampered " + name + " reports null cosine instead of invalid JSON");
      } else if (deviation != nullptr) {
        const ghostane::Json *gap = deviation->find("cosine_gap");
        check(gap != nullptr && gap->is_number() && gap->as_number() > 0.0001,
              "tampered " + name + " reports cosine_gap");
      }
    }
  };

  run_tampered("mixer-offset", [&](const std::string &dir) {
    tamper_npz_entry(dir + "/text-en-basic.npz", "recurrence/layer_00.mixer", [](std::vector<float> &v) {
      for (float &x : v) x = -x;
    });
  }, "text-en-basic", "");
  run_tampered("mixer-nonfinite", [&](const std::string &dir) {
    tamper_npz_entry(dir + "/text-zh-basic.npz", "recurrence/layer_00.mixer", [](std::vector<float> &v) {
      if (!v.empty()) v[0] = std::numeric_limits<float>::quiet_NaN();
    });
  }, "text-zh-basic", "non-finite");

  std::printf("\n[source directory read-only]\n");
  const DirSnapshot after_snapshot = snapshot_dir(model_dir);
  bool same = before_snapshot.entries.size() == after_snapshot.entries.size();
  for (const auto &entry : before_snapshot.entries) {
    const auto it = after_snapshot.entries.find(entry.first);
    if (it == after_snapshot.entries.end() || it->second != entry.second) same = false;
  }
  check(same, "source checkpoint directory is unchanged after ANE segment runs (read-only)");
}

}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc != 4) {
    std::fprintf(stderr, "usage: wemm_ane_segment_tests <ghost-ane-embed> <model-dir> <reference-dir>\n");
    return 2;
  }
  const std::string exe = argv[1];
  const std::string model_dir = argv[2];
  const std::string ref_dir = argv[3];
  if (::access(exe.c_str(), X_OK) != 0) {
    std::fprintf(stderr, "not executable: %s\n", exe.c_str());
    return 2;
  }
  const std::string temp_root = make_temp_dir();
  test_help(exe);
  test_cli_rejections(exe);
  const bool have_model = fs::exists(model_dir + "/config.json") &&
                          fs::exists(model_dir + "/tokenizer.json") &&
                          fs::exists(model_dir + "/model.safetensors");
  const bool have_ref = fs::exists(ref_dir + "/manifest.json");
  if (have_model && have_ref) {
    test_backend_diagnostics_and_isolation(exe, temp_root, model_dir, ref_dir);
    const DirSnapshot before = snapshot_dir(model_dir);
    test_real_model(exe, model_dir, ref_dir, temp_root, before);
  } else {
    remove_tree(temp_root);
    std::printf("\nSKIP real-model ANE segment checks: model or reference artifacts missing\n");
    std::printf("\n%d checks, %d failures, 1 skipped group\n", g_checks, g_failures);
    return g_failures == 0 ? 77 : 1;
  }
  remove_tree(temp_root);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}