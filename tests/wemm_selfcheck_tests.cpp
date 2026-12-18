// Black-box acceptance tests for T20: WeMM 0.9B CPU FP32 self-check.
//
// Drives the real ghost-ane-embed process through its public CLI:
//   - --help exposes the shared self-check command semantics
//   - missing --model / model files / reference artifacts are rejected with
//     clear diagnostics and non-zero exit codes
//   - real official weights + golden references pass (exit 0) with a report
//     containing results:[{case,dimension,embedding}], device=cpu,
//     profile=cpu-fp32-reference, ane_used=false, formal_ane_success=false,
//     layered checkpoints and matching cosines >= 0.9999
//   - reference tampering (offset vector, non-finite value, layer offset,
//     tokenization mismatch) fails with exit code 1 and names model/case/
//     bucket/profile/deviation
//   - self-check never binds a port and does not modify the source directory

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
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
#include "wemm_npz.h"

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
  std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/ghostane-t20-XXXXXX";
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
    if (!cwd.empty()) {
      if (::chdir(cwd.c_str()) != 0) ::_exit(126);
    }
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

// Copies the golden reference directory to dst and returns dst.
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
  for (const char *needle : {"--self-check", "-m, --model", "--reference-dir", "--self-check-output",
                             "cpu-fp32-reference", "ane_used=false", "formal_ane_success=false",
                             "CPU", "reference path only", "without listening"}) {
    check(r.stdout_text.find(needle) != std::string::npos,
          std::string("--help mentions ") + needle);
  }
}

void test_cli_rejections(const std::string &exe, const std::string &temp_root) {
  std::printf("\n[cli rejections]\n");
  {
    const RunResult r = run_process(exe, {"--self-check"}, "", 10000);
    check(r.exit_code != 0 && !r.timed_out, "--self-check without -m exits non-zero");
    check(r.stderr_text.find("model") != std::string::npos,
          "missing model diagnostic mentions model");
  }
  {
    const RunResult r = run_process(exe, {"-m"}, "", 10000);
    check(r.exit_code != 0, "-m without a value exits non-zero");
    check(r.stderr_text.find("-m") != std::string::npos, "missing -m value names the option");
  }
  {
    const RunResult r = run_process(exe, {"-m", temp_root + "/does-not-exist", "--self-check"}, "", 10000);
    check(r.exit_code != 0 && r.exit_code != 127, "non-existent model directory exits non-zero");
    check(r.stderr_text.find("does-not-exist") != std::string::npos,
          "missing model diagnostic names the path");
  }
  {
    // Model dir exists but is missing model.safetensors.
    const std::string dir = temp_root + "/model-missing-weights";
    fs::create_directories(dir);
    write_file(dir + "/config.json", "{}");
    write_file(dir + "/tokenizer.json", "{}");
    const RunResult r = run_process(exe, {"-m", dir, "--self-check"}, "", 10000);
    check(r.exit_code != 0, "model dir missing weights exits non-zero");
    check(r.stderr_text.find("model.safetensors") != std::string::npos,
          "missing weights diagnostic names model.safetensors");
  }
  {
    // Unsupported model family/architecture is rejected clearly.
    const std::string dir = temp_root + "/model-other-architecture";
    fs::create_directories(dir);
    write_file(dir + "/config.json",
               R"({"architectures":["EmbeddingGemmaModel"],"model_type":"gemma3","text_config":{"hidden_size":768}})"
               );
    write_file(dir + "/tokenizer.json", "{}");
    write_file(dir + "/model.safetensors", "");
    const RunResult r = run_process(exe, {"-m", dir, "--self-check"}, "", 10000);
    check(r.exit_code != 0, "unsupported architecture exits non-zero");
    check(r.stderr_text.find("unsupported") != std::string::npos || r.stderr_text.find("WeMM config") != std::string::npos,
          "unsupported architecture diagnostic is explicit");
  }
  {
    const RunResult r = run_process(exe, {"--reference-dir", temp_root, "--port", "1"}, "", 10000);
    check(r.exit_code != 0, "--reference-dir without --self-check is rejected");
  }
  {
    const RunResult r = run_process(exe, {"-m", temp_root + "/does-not-exist"}, "", 10000);
    check(r.exit_code != 0, "-m without --self-check is rejected (no fake serving)");
  }
}

void check_report(const ghostane::Json &report, const std::string &case_id, const ghostane::Json &manifest,
                  const std::map<std::string, ghostane::NpyArray> &official_vectors) {
  check(report.at("status").as_string() == "passed", "report status passed for " + case_id);
  const ghostane::Json *case_json = find_by(report.at("cases"), "case", case_id);
  check(case_json != nullptr, "report contains case " + case_id);
  if (case_json == nullptr) return;
  check(case_json->at("passed").as_bool(), "case " + case_id + " passed");
  check(case_json->at("final_token_id").as_int() == 248077, "final token is <embedding> 248077");
  check(case_json->at("layers").as_array().size() == 24, "report contains 24 layer checkpoints");
  int linear = 0, full = 0, layer_ok = 0;
  double min_mixer = 1.0;
  for (const ghostane::Json &layer : case_json->at("layers").as_array()) {
    const std::string type = layer.at("type").as_string();
    if (type == "linear_attention") ++linear;
    if (type == "full_attention") ++full;
    bool ok = true;
    for (const char *field : {"input", "mixer", "output"}) {
      const ghostane::Json &c = layer.at(field);
      if (!c.at("passed").as_bool()) ok = false;
      const ghostane::Json *cos = c.find("cosine");
      if (cos == nullptr || !cos->is_number()) ok = false;
      else {
        const double v = cos->as_number();
        if (v < 0.9999) ok = false;
        if (std::string(field) == "mixer") min_mixer = std::min(min_mixer, v);
      }
    }
    if (ok) ++layer_ok;
  }
  check(linear == 18 && full == 6, "report shows 18 GDN + 6 full-attention layers");
  check(layer_ok == 24, "all 24 layer inputs/mixers/outputs align (cosine >= 0.9999)");
  const double agg_min = case_json->at("min_layer_cosine").as_number();
  check(agg_min >= 0.9999, "aggregate min layer cosine >= 0.9999 (got " + std::to_string(agg_min) + ")");
  check(min_mixer >= 0.9999, "every mixer checkpoint cosine >= 0.9999");
  const ghostane::Json &vectors = case_json->at("vectors");
  check(vectors.as_array().size() == 5, "report lists 5 MRL dimensions for " + case_id);
  for (const int dim : {64, 128, 256, 512, 1024}) {
    const ghostane::Json *v = find_by_int(vectors, "dimension", dim);
    check(v != nullptr, "report has MRL dimension " + std::to_string(dim));
    if (v == nullptr) continue;
    check(v->at("passed").as_bool(), "vector check passed for dim " + std::to_string(dim));
    check(v->at("finite").as_bool(), "vector finite for dim " + std::to_string(dim));
    check(std::fabs(v->at("l2_norm").as_number() - 1.0) <= 0.005, "L2 norm within bf16 tolerance for dim " + std::to_string(dim));
    check(v->at("cosine").as_number() >= 0.9999, "cosine vs official >= 0.9999 for dim " + std::to_string(dim));
    // Independent black-box verification against the official vectors.npz.
    const ghostane::Json *case_row = nullptr;
    for (const ghostane::Json &item : report.at("results").as_array()) {
      if (item.at("case").as_string() == case_id && static_cast<int>(item.at("dimension").as_int64()) == dim) {
        case_row = &item;
        break;
      }
    }
    check(case_row != nullptr, "results contains " + case_id + " dim " + std::to_string(dim));
    if (case_row == nullptr) continue;
    const ghostane::Json &embedding = case_row->at("embedding");
    check(static_cast<int>(embedding.as_array().size()) == dim, "embedding length matches dimension");
    check(all_finite_json(embedding), "embedding values are finite");
    std::vector<float> candidate;
    for (const ghostane::Json &x : embedding.as_array()) candidate.push_back(static_cast<float>(x.as_number()));
    const auto ref_it = official_vectors.find(case_id + "__" + std::to_string(dim));
    check(ref_it != official_vectors.end(), "independent reference vector present for dim " + std::to_string(dim));
    if (ref_it != official_vectors.end()) {
      const double cosine = cosine_of(candidate, ref_it->second.values);
      check(cosine >= 0.9999, "independent cosine >= 0.9999 for " + case_id + " dim " + std::to_string(dim) + " (got " + std::to_string(cosine) + ")");
      const double norm = norm_of(candidate);
      check(std::fabs(norm - 1.0) <= 0.005, "independent L2 norm within tolerance for dim " + std::to_string(dim));
    }
  }
  (void)manifest;
}

void test_real_model(const std::string &exe, const std::string &model_dir, const std::string &ref_dir,
                     const std::string &temp_root, const DirSnapshot &before_snapshot) {
  std::printf("\n[real official weights + golden reference]\n");
  // Load reference vectors independently via the NPZ reader for black-box checks.
  std::map<std::string, ghostane::NpyArray> official_vectors = ghostane::read_npz(ref_dir + "/vectors.npz");
  const ghostane::Json manifest = ghostane::Json::parse(read_file(ref_dir + "/manifest.json"));

  // 1. Positive run with explicit reference dir and JSON report output path.
  const std::string report_path = temp_root + "/report.json";
  {
    const RunResult r = run_process(exe, {"-m", model_dir, "--self-check", "--reference-dir", ref_dir,
                                           "--self-check-output", report_path}, "", 120000);
    check(!r.timed_out && r.exit_code == 0, "positive self-check exits 0 (code " + std::to_string(r.exit_code) + ")");
    check(r.stdout_text.find("self-check PASSED") != std::string::npos, "summary reports PASSED");
    check(r.stdout_text.find("ane_used: false") != std::string::npos, "summary states ane_used: false");
    check(r.stdout_text.find("formal_ane_success: false") != std::string::npos, "summary states formal_ane_success: false");
    check(r.stdout_text.find("cpu-fp32-reference") != std::string::npos, "summary states cpu-fp32-reference profile");
    check(r.stdout_text.find("does not establish formal ANE acceleration") != std::string::npos, "summary has CPU-reference-only scope note");
  }
  ghostane::Json report;
  try {
    report = ghostane::Json::parse(read_file(report_path));
  } catch (const std::exception &e) {
    check(false, std::string("report JSON parses: ") + e.what());
    return;
  }
  check(true, "report JSON parses");
  check(report.at("device").as_string() == "cpu", "report device is cpu");
  check(report.at("profile").as_string() == "cpu-fp32-reference", "report profile is cpu-fp32-reference");
  check(report.at("ane_used").is_bool() && !report.at("ane_used").as_bool(), "report ane_used is false");
  check(report.at("formal_ane_success").is_bool() && !report.at("formal_ane_success").as_bool(), "report formal_ane_success is false");
  check(report.at("reference_only").as_bool(), "report reference_only is true");
  check(report.at("model").at("id").as_string() == "tencent/WeMM-Embedding-Omni-0.9B", "report names official model id");
  check(report.at("model").at("revision").as_string() == manifest.at("model").at("revision").as_string(), "report records official revision");
  check(report.at("model").at("compute_dtype").as_string() == "float32", "report actual compute dtype is float32");
  check(report.at("model").at("weight_source").as_string() == "safetensors", "report weight source is safetensors");
  check(report.at("model").at("source_read_only").as_bool(), "report source_read_only true");
  check(report.at("execution").at("gdn_state_dtype").as_string() == "fp32", "report GDN state FP32");
  check(report.at("execution").at("ane_layers").as_int() == 0, "report zero ANE layers");
  check(report.at("execution").at("linear_attention_layers").as_int() == 18, "report 18 linear attention layers");
  check(report.at("execution").at("full_attention_layers").as_int() == 6, "report 6 full attention layers");
  check(report.at("summary").at("all_passed").as_bool(), "report summary all_passed");
  check(report.at("failures").as_array().empty(), "report has no failures");
  check(report.at("checks").as_array().size() == static_cast<std::size_t>(report.at("summary").at("checks_total").as_int64()),
        "report checks count matches summary");
  check(report.at("results").as_array().size() == 15, "report has 15 result vectors (3 cases x 5 dimensions)");
  check(report.at("timings_ms").contains("source_hash_ms") && report.at("timings_ms").contains("model_load_ms"),
        "report records timing of hash and model load");
  const ghostane::Json &model_files = report.at("model").at("files");
  check(model_files.contains("config.json") && model_files.contains("tokenizer.json") && model_files.contains("model.safetensors"),
        "report records input file hashes");
  check(model_files.at("model.safetensors").at("sha256").as_string() ==
            manifest.at("model").at("files").at("model.safetensors").at("sha256").as_string(),
        "recorded weights sha256 matches official manifest");
  for (const char *case_id : {"text-en-basic", "text-zh-basic", "text-mixed-short"}) {
    check_report(report, case_id, manifest, official_vectors);
  }

  // 2. stdout report mode + no listening port even when --port points at an
  //    already bound socket (self-check must exit before binding anything).
  {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    if (::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 || ::listen(fd, 1) != 0) {
      std::perror("bind/listen");
      std::exit(2);
    }
    socklen_t len = sizeof(addr);
    ::getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &len);
    const unsigned port = ntohs(addr.sin_port);
    const RunResult r = run_process(exe, {"-m", model_dir, "--self-check", "--reference-dir", ref_dir,
                                           "--host", "127.0.0.1", "--port", std::to_string(port)}, "", 120000);
    ::close(fd);
    check(!r.timed_out && r.exit_code == 0, "self-check succeeds even when --port is already bound (does not listen)");
    check(r.stderr_text.find("listening") == std::string::npos, "self-check never logs a listening port");
    bool parsed = false;
    try {
      const ghostane::Json stdout_report = ghostane::Json::parse(r.stdout_text);
      parsed = stdout_report.at("status").as_string() == "passed" &&
               stdout_report.at("results").as_array().size() == 15;
    } catch (...) {
    }
    check(parsed, "without --self-check-output the JSON report is printed to stdout");
    check(r.stderr_text.find("self-check PASSED") != std::string::npos, "summary goes to stderr in stdout-report mode");
  }

  // 3. Automatic reference discovery from the repository working tree.
  {
    std::string repo_root;
    const std::string abs_ref = fs::absolute(ref_dir).lexically_normal().string();
    const std::size_t marker = abs_ref.find("/tools/wemm_reference/references/");
    if (marker != std::string::npos) repo_root = abs_ref.substr(0, marker);
    const std::string out_path = temp_root + "/default-ref-report.json";
    const RunResult r = run_process(exe, {"-m", model_dir, "--self-check", "--self-check-output", out_path},
                                    repo_root, 120000);
    check(!repo_root.empty() && !r.timed_out && r.exit_code == 0, "default --reference-dir discovery from repo cwd succeeds");
    if (r.exit_code == 0) {
      try {
        const ghostane::Json rep = ghostane::Json::parse(read_file(out_path));
        check(rep.at("status").as_string() == "passed", "auto-discovered reference report passed");
      } catch (const std::exception &e) {
        check(false, std::string("auto-discovered report parses: ") + e.what());
      }
    }
  }

  // 4. Missing reference directory is rejected with a clear diagnostic.
  {
    const RunResult r = run_process(exe, {"-m", model_dir, "--self-check", "--reference-dir", temp_root + "/no-such-ref"}, "", 30000);
    check(r.exit_code != 0 && !r.timed_out, "missing reference dir exits non-zero");
    check(r.stderr_text.find("reference directory") != std::string::npos, "missing reference diagnostic names reference directory");
  }

  // 5. Negative controls: tampered golden references must fail with exit code 1
  //    and report model, bucket, profile and deviation.
  auto run_tampered = [&](const std::string &name, const std::function<void(const std::string &)> &mutate,
                          const std::string &expected_case, const std::string &expected_bucket,
                          const std::string &expected_reason) -> ghostane::Json {
    const std::string ref_copy = temp_root + "/tampered-" + name;
    copy_reference_dir(ref_dir, ref_copy);
    mutate(ref_copy);
    const std::string out_path = temp_root + "/tampered-" + name + ".json";
    const RunResult r = run_process(exe, {"-m", model_dir, "--self-check", "--reference-dir", ref_copy,
                                           "--self-check-output", out_path}, "", 120000);
    check(!r.timed_out && r.exit_code == 1, "tampered " + name + " fails with exit code 1 (got " + std::to_string(r.exit_code) + ")");
    check(r.stdout_text.find("self-check FAILED") != std::string::npos, "tampered " + name + " prints FAILED summary");
    check(r.stdout_text.find("profile=cpu-fp32-reference") != std::string::npos, "tampered " + name + " names profile");
    check(r.stdout_text.find("bucket=" + expected_bucket) != std::string::npos, "tampered " + name + " names bucket " + expected_bucket);
    ghostane::Json rep;
    try {
      rep = ghostane::Json::parse(read_file(out_path));
    } catch (const std::exception &e) {
      check(false, std::string("tampered report parses: ") + e.what());
      return ghostane::Json::object();
    }
    check(rep.at("status").as_string() == "failed", "tampered " + name + " report status failed");
    check(rep.at("profile").as_string() == "cpu-fp32-reference" &&
              rep.at("device").as_string() == "cpu" &&
              rep.at("ane_used").is_bool() && !rep.at("ane_used").as_bool() &&
              rep.at("formal_ane_success").is_bool() && !rep.at("formal_ane_success").as_bool(),
          "tampered " + name + " report keeps device/profile/ANE fields");
    const ghostane::Json &failures = rep.at("failures");
    const ghostane::Json *match = nullptr;
    for (const ghostane::Json &f : failures.as_array()) {
      if (f.at("case").as_string() == expected_case && f.at("bucket").as_string() == expected_bucket) match = &f;
    }
    check(!failures.as_array().empty(), "tampered " + name + " report lists failures");
    check(match != nullptr, "tampered " + name + " failure names case " + expected_case + " and bucket " + expected_bucket);
    if (match != nullptr) {
      check(match->at("model").as_string() == "tencent/WeMM-Embedding-Omni-0.9B", "tampered failure names model");
      check(match->at("profile").as_string() == "cpu-fp32-reference", "tampered failure names profile");
      const ghostane::Json *dev = match->find("deviation");
      check(dev != nullptr && dev->is_object(), "tampered failure includes deviation");
      if (dev != nullptr) {
        if (expected_reason == "tokenization") {
          const ghostane::Json *actual = match->find("actual");
          check(actual != nullptr && actual->is_string() &&
                    actual->as_string().find("first difference") != std::string::npos,
                "tampered tokenization failure reports the first differing token");
        } else if (!expected_reason.empty()) {
          const ghostane::Json *reason = dev->find("reason");
          check(reason != nullptr && reason->is_string() &&
                    reason->as_string().find("non-finite") != std::string::npos,
                "tampered failure deviation carries non-finite reason for " + name);
        } else {
          const ghostane::Json *gap = dev->find("cosine_gap");
          check(gap != nullptr && gap->is_number() && gap->as_number() > 0.0001, "tampered failure deviation has cosine_gap");
        }
      }
    }
    return rep;
  };

  // 5a. Offset golden vector (vectors.npz entry for text-en-basic dim 64).
  run_tampered("offset-vector", [&](const std::string &dir) {
    tamper_npz_entry(dir + "/vectors.npz", "text-en-basic__64", [](std::vector<float> &v) {
      if (!v.empty()) v[0] += 0.10f;
    });
  }, "text-en-basic", "mrl/064/cosine_vs_official", "");

  // 5b. Non-finite golden vector (NaN in vectors.npz entry for text-zh-basic dim 128).
  {
    const ghostane::Json rep = run_tampered("non-finite", [&](const std::string &dir) {
      tamper_npz_entry(dir + "/vectors.npz", "text-zh-basic__128", [](std::vector<float> &v) {
        if (!v.empty()) v[0] = std::numeric_limits<float>::quiet_NaN();
      });
    }, "text-zh-basic", "mrl/128/cosine_vs_official", "non-finite");
    const ghostane::Json *f = nullptr;
    for (const ghostane::Json &item : rep.at("failures").as_array()) {
      if (item.at("bucket").as_string() == "mrl/128/cosine_vs_official") f = &item;
    }
    if (f != nullptr) {
      const ghostane::Json *actual = f->find("actual");
      check(actual != nullptr && actual->is_null(), "non-finite check reports null cosine instead of invalid JSON");
    }
  }

  // 5c. Layer checkpoint tampering: negate recurrence/layer_03.mixer in the
  //     text-mixed-short checkpoint archive.
  run_tampered("layer-offset", [&](const std::string &dir) {
    tamper_npz_entry(dir + "/text-mixed-short.npz", "recurrence/layer_03.mixer", [](std::vector<float> &v) {
      for (float &x : v) x = -x;
    });
  }, "text-mixed-short", "recurrence/layer_03.mixer", "");

  // 5d. Tokenization mismatch: change the first reference token id.
  run_tampered("tokenization", [&](const std::string &dir) {
    tamper_npz_entry(dir + "/text-en-basic.npz", "tokenization/input_ids", [](std::vector<float> &v) {
      if (!v.empty()) v[0] = 1.0f;
    });
  }, "text-en-basic", "tokenization/input_ids", "tokenization");

  // 6. Source directory must remain untouched (read-only discipline).
  const DirSnapshot after_snapshot = snapshot_dir(model_dir);
  bool same = before_snapshot.entries.size() == after_snapshot.entries.size();
  for (const auto &entry : before_snapshot.entries) {
    const auto it = after_snapshot.entries.find(entry.first);
    if (it == after_snapshot.entries.end() || it->second != entry.second) same = false;
  }
  check(same, "source checkpoint directory is unchanged after self-check runs (read-only)");
}

}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc != 4) {
    std::fprintf(stderr, "usage: wemm_selfcheck_tests <ghost-ane-embed> <model-dir> <reference-dir>\n");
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
  test_cli_rejections(exe, temp_root);

  const bool have_model = fs::exists(model_dir + "/config.json") && fs::exists(model_dir + "/tokenizer.json") &&
                          fs::exists(model_dir + "/model.safetensors");
  if (!have_model) {
    ++g_skips;
    std::printf("\nSKIP real-model self-check: official checkpoint not found at %s\n", model_dir.c_str());
  } else if (!fs::exists(ref_dir + "/manifest.json")) {
    ++g_skips;
    std::printf("\nSKIP real-model self-check: reference manifest missing at %s\n", ref_dir.c_str());
  } else {
    const DirSnapshot before = snapshot_dir(model_dir);
    test_real_model(exe, model_dir, ref_dir, temp_root, before);
  }
  remove_tree(temp_root);
  std::printf("\n%d checks, %d failures, %d skipped groups\n", g_checks, g_failures, g_skips);
  return g_failures == 0 ? 0 : 1;
}
