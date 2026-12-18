// Black-box acceptance tests for T21: WeMM chunked long-sequence state continuity.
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
#include <iterator>
#include <string>
#include <vector>
#include "json_dom.h"
#include "wemm_npz.h"
#include <map>
namespace fs = std::filesystem;
namespace {
int g_checks = 0, g_failures = 0;
void check(bool condition, const std::string &what) { ++g_checks; if (condition) std::printf("ok   %s\n", what.c_str()); else { ++g_failures; std::printf("FAIL %s\n", what.c_str()); } }
std::string make_temp_dir() { const char *t = std::getenv("TMPDIR"); std::string p = std::string(t ? t : "/tmp") + "/ghostane-t21-XXXXXX"; std::vector<char> b(p.begin(), p.end()); b.push_back(0); char *d = ::mkdtemp(b.data()); if (!d) { std::perror("mkdtemp"); std::exit(2); } return d; }
std::string read_file(const std::string &p) { std::ifstream in(p, std::ios::binary); return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()); }
void write_file(const std::string &p, const std::string &s) { std::ofstream out(p, std::ios::binary | std::ios::trunc); out.write(s.data(), static_cast<std::streamsize>(s.size())); }
struct Run { int code = -1; bool timed_out = false; std::string out, err; };
Run run_process(const std::string &exe, const std::vector<std::string> &args, int timeout_ms) {
  Run r; std::string dir = make_temp_dir(); std::string op = dir + "/out", ep = dir + "/err"; pid_t pid = ::fork();
  if (pid == 0) { int of = ::open(op.c_str(), O_WRONLY|O_CREAT|O_TRUNC, 0600), ef = ::open(ep.c_str(), O_WRONLY|O_CREAT|O_TRUNC, 0600); if (of < 0 || ef < 0) ::_exit(126); ::dup2(of,1); ::dup2(ef,2); ::close(of); ::close(ef); std::vector<std::string> s; s.push_back(exe); s.insert(s.end(), args.begin(), args.end()); std::vector<char*> av; for (auto &v : s) av.push_back(v.data()); av.push_back(nullptr); ::execv(exe.c_str(), av.data()); ::_exit(127); }
  int waited = 0, status = 0; for (;;) { pid_t w = ::waitpid(pid, &status, WNOHANG); if (w == pid) break; if (waited >= timeout_ms) { ::kill(pid, SIGKILL); ::waitpid(pid, &status, 0); r.timed_out = true; break; } ::usleep(20000); waited += 20; }
  if (!r.timed_out && WIFEXITED(status)) r.code = WEXITSTATUS(status); else if (!r.timed_out && WIFSIGNALED(status)) r.code = 128 + WTERMSIG(status);
  r.out = read_file(op); r.err = read_file(ep); std::error_code ec; fs::remove_all(dir, ec); return r; }
void test_help_and_rejections(const std::string &exe, const std::string &tmp) {
  std::printf("\n[chunk CLI help and rejections]\n");
  const Run help = run_process(exe, {"--help"}, 10000);
  check(help.code == 0, "--help exits 0");
  for (const char *n : {"--chunk-size", "--chunk-state-check", "--chunk-sizes", "--chunk-reference-dir"}) check(help.out.find(n) != std::string::npos, std::string("--help mentions ") + n);
  const std::string fake_model = tmp + "/not-a-model";
  for (const char *bad : {"0", "-1", "abc"}) { const Run r = run_process(exe, {"-m", fake_model, "--self-check", "--chunk-size", bad}, 10000); check(r.code == 2 && r.err.find("chunk-size") != std::string::npos, std::string("invalid --chunk-size ") + bad + " is rejected with diagnostic"); }
  { const Run r = run_process(exe, {"-m", fake_model, "--chunk-size", "4"}, 10000); check(r.code == 2 && r.err.find("--self-check") != std::string::npos, "--chunk-size without --self-check is rejected"); }
  { const Run r = run_process(exe, {"--chunk-state-check", tmp + "/cases.json"}, 10000); check(r.code == 2 && r.err.find("model") != std::string::npos, "--chunk-state-check without -m is rejected"); }
  { const Run r = run_process(exe, {"-m", fake_model, "--chunk-state-check", tmp + "/cases.json"}, 10000); check(r.code == 2 && r.err.find("--chunk-sizes") != std::string::npos, "--chunk-state-check without --chunk-sizes is rejected"); }
  { const Run r = run_process(exe, {"-m", fake_model, "--self-check", "--chunk-state-check", tmp + "/cases.json", "--chunk-sizes", "3"}, 10000); check(r.code == 2 && r.err.find("mutually exclusive") != std::string::npos, "--self-check and --chunk-state-check are mutually exclusive"); }
  for (const char *bad : {"0", "1,", "abc", "1,-2"}) { const Run r = run_process(exe, {"-m", fake_model, "--chunk-state-check", tmp + "/cases.json", "--chunk-sizes", bad}, 10000); check(r.code == 2 && r.err.find("chunk-sizes") != std::string::npos, std::string("invalid --chunk-sizes ") + bad + " is rejected"); }
  { const Run r = run_process(exe, {"-m", fake_model, "--chunk-sizes", "3"}, 10000); check(r.code == 2 && r.err.find("--chunk-state-check") != std::string::npos, "--chunk-sizes without --chunk-state-check is rejected"); }
}
void test_chunked_self_check(const std::string &exe, const std::string &model, const std::string &ref, const std::string &tmp) {
  std::printf("\n[chunked golden self-check]\n");
  const Run whole_run = run_process(exe, {"-m", model, "--self-check", "--reference-dir", ref, "--self-check-output", tmp + "/whole.json"}, 60000);
  check(whole_run.code == 0 && whole_run.out.find("self-check PASSED") != std::string::npos, "whole-sequence golden self-check passes");
  ghostane::Json whole = ghostane::Json::object(); try { whole = ghostane::Json::parse(read_file(tmp + "/whole.json")); } catch (...) {}
  const std::vector<int> chunk_sizes = {1, 3, 5, 7, 24};
  for (const int cs : chunk_sizes) {
    const std::string out_path = tmp + "/chunk-" + std::to_string(cs) + ".json";
    const Run r = run_process(exe, {"-m", model, "--self-check", "--reference-dir", ref, "--chunk-size", std::to_string(cs), "--self-check-output", out_path}, 120000);
    check(r.code == 0 && r.out.find("self-check PASSED") != std::string::npos, "golden self-check passes with --chunk-size " + std::to_string(cs));
    ghostane::Json rep = ghostane::Json::object(); try { rep = ghostane::Json::parse(read_file(out_path)); } catch (...) {}
    check(rep.at("status").as_string() == "passed", "chunk-" + std::to_string(cs) + " report status passed");
    check(rep.at("execution").at("execution_mode").as_string() == "chunked-recurrent-state", "chunk-" + std::to_string(cs) + " reports chunked-recurrent-state mode");
    check(rep.at("execution").at("chunk_size").as_int() == cs, "chunk-" + std::to_string(cs) + " reports chunk size");
    check(rep.at("summary").at("checks_failed").as_int() == 0, "chunk-" + std::to_string(cs) + " has zero failed checks");
    for (const auto &c : rep.at("cases").as_array()) {
      const int L = c.at("token_count").as_int();
      check(c.at("chunk_size").as_int() == cs && c.at("chunk_count").as_int() == (L + cs - 1) / cs, "case " + c.at("case").as_string() + " records chunk_count for cs=" + std::to_string(cs));
      check(c.at("chunk_boundaries").as_array().size() == static_cast<std::size_t>((L + cs - 1) / cs) && c.at("chunk_boundaries").as_array().back().as_int() == L, "case chunk boundaries end at sequence length");
    }
    for (const auto &row : rep.at("results").as_array()) {
      bool found = false; for (const auto &wrow : whole.at("results").as_array()) if (wrow.at("case").as_string() == row.at("case").as_string() && wrow.at("dimension").as_int() == row.at("dimension").as_int()) { found = true; const auto &a = row.at("embedding").as_array(); const auto &b = wrow.at("embedding").as_array(); double dot=0,na=0,nb=0; for (size_t i=0;i<a.size();++i){double x=a[i].as_number(),y=b[i].as_number();dot+=x*y;na+=x*x;nb+=y*y;} check(std::sqrt(na)>0 && dot/std::sqrt(na*nb) >= 0.9999, "chunked embedding matches whole-sequence embedding for " + row.at("case").as_string() + " dim " + std::to_string(row.at("dimension").as_int())); } check(found, "whole-sequence result exists"); }
  }
}
void test_chunk_state_check(const std::string &exe, const std::string &model, const std::string &tmp) {
  std::printf("\n[long chunk-state check CLI]\n");
  const std::string cases = R"({"cases":[{"id":"iso-en","input_ids":[248045,846,198,14556,1814,248046,248077]},{"id":"iso-zh","input_ids":[248045,846,198,97798,95869,96524,96526,105264,103725,248046,248077]}]})";
  const std::string cases_path = tmp + "/chunk-cases.json"; write_file(cases_path, cases);
  const std::string out_path = tmp + "/chunk-state-report.json";
  const Run r = run_process(exe, {"-m", model, "--chunk-state-check", cases_path, "--chunk-sizes", "1,3,4,7,11,20", "--self-check-output", out_path}, 120000);
  check(r.code == 0 && r.out.find("chunk-state check PASSED") != std::string::npos, "chunk-state-check exits 0 with PASSED summary (code " + std::to_string(r.code) + ")");
  ghostane::Json rep = ghostane::Json::object(); try { rep = ghostane::Json::parse(read_file(out_path)); } catch (...) {}
  check(rep.at("status").as_string() == "passed", "chunk-state report status passed");
  check(rep.at("mode").as_string() == "chunk-state-check", "report mode is chunk-state-check");
  check(rep.at("device").as_string() == "cpu" && rep.at("profile").as_string() == "cpu-fp32-reference", "report declares cpu/cpu-fp32-reference");
  check(rep.at("execution").at("gdn_state_dtype").as_string() == "fp32", "report states GDN state fp32");
  check(rep.at("summary").at("checks_failed").as_int() == 0, "chunk-state report has zero failed checks");
  check(rep.at("failures").as_array().empty(), "chunk-state failures list is empty");
  check(rep.at("cases").as_array().size() == 2, "report lists both cases");
  for (const auto &c : rep.at("cases").as_array()) {
    const int L = c.at("token_count").as_int();
    check(c.at("baseline").at("chunk_count").as_int() == 1 && c.at("baseline").at("chunk_size").as_int() == L, "baseline is single whole-sequence pass for " + c.at("case").as_string());
    check(c.at("schedules").as_array().size() == 6, "six chunk schedules recorded for " + c.at("case").as_string());
    for (const auto &s : c.at("schedules").as_array()) {
      const int cs = s.at("chunk_size").as_int(); const int count = (L + cs - 1) / cs;
      check(s.at("chunk_count").as_int() == count && static_cast<int>(s.at("chunk_boundaries").as_array().size()) == count && s.at("chunk_boundaries").as_array().back().as_int() == L, "schedule boundaries match cs=" + std::to_string(cs));
      check(s.at("passed").as_bool(), "schedule cs=" + std::to_string(cs) + " passed for " + c.at("case").as_string());
    }
  }
  check(rep.at("request_isolation").at("passed").as_bool(), "request isolation probe passed");
  check(rep.at("request_isolation").at("baseline_replay_identical").as_bool() && rep.at("request_isolation").at("chunked_replay_identical").as_bool(), "replayed requests are bit-identical after all other cases");
  { const Run x = run_process(exe, {"-m", model, "--chunk-state-check", tmp + "/no-such.json", "--chunk-sizes", "3"}, 20000); check(x.code == 2 && x.err.find("no-such.json") != std::string::npos, "missing chunk cases file exits 2 and names path"); }
  // Reject malformed long-case inputs with exit 2 and a useful diagnostic.
  const std::string bad_last = tmp + "/bad-last.json"; write_file(bad_last, R"({"cases":[{"id":"bad","input_ids":[248045,10]}]})");
  { const Run x = run_process(exe, {"-m", model, "--chunk-state-check", bad_last, "--chunk-sizes", "2"}, 20000); check(x.code == 2 && x.err.find("embedding") != std::string::npos, "long case not ending in <embedding> is rejected"); }
  const std::string bad_vocab = tmp + "/bad-vocab.json"; write_file(bad_vocab, R"({"cases":[{"id":"bad","input_ids":[999999999,248077]}]})");
  { const Run x = run_process(exe, {"-m", model, "--chunk-state-check", bad_vocab, "--chunk-sizes", "2"}, 20000); check(x.code == 2 && x.err.find("vocab") != std::string::npos, "long case token out of vocabulary range is rejected"); }
  const std::string empty = tmp + "/empty.json"; write_file(empty, R"({"cases":[]})");
  { const Run x = run_process(exe, {"-m", model, "--chunk-state-check", empty, "--chunk-sizes", "2"}, 20000); check(x.code == 2, "empty long-case list is rejected"); }
  const std::string dup = tmp + "/dup.json"; write_file(dup, R"({"cases":[{"id":"a","input_ids":[248077]},{"id":"a","input_ids":[248077]}]})");
  { const Run x = run_process(exe, {"-m", model, "--chunk-state-check", dup, "--chunk-sizes", "2"}, 20000); check(x.code == 2 && x.err.find("duplicate") != std::string::npos, "duplicate case id is rejected"); }
  // In-engine official reference comparison: synthetic reference built from the
  // engine's own whole-sequence vectors passes, then a tampered vector must fail.
  std::map<std::string, ghostane::NpyArray> arrays; std::map<std::string, std::map<std::string, std::string>> index_map;
  for (const auto &row : rep.at("results").as_array()) {
    if (row.at("schedule").as_string() != "whole") continue;
    const std::string cid = row.at("case").as_string(); const std::string dim = std::to_string(row.at("dimension").as_int());
    const std::string key = cid + "__" + dim; ghostane::NpyArray arr; arr.dtype = "<f4"; arr.shape = {static_cast<std::size_t>(row.at("dimension").as_int())};
    for (const auto &x : row.at("embedding").as_array()) arr.values.push_back(static_cast<float>(x.as_number()));
    arrays[key] = std::move(arr);
    index_map[cid][dim] = key;
  }
  ghostane::Json index = ghostane::Json::object();
  for (const auto &case_kv : index_map) {
    ghostane::Json entry = ghostane::Json::object();
    for (const auto &dim_kv : case_kv.second) entry.set(dim_kv.first, ghostane::Json(dim_kv.second));
    index.set(case_kv.first, std::move(entry));
  }
  const std::string fake_dir = tmp + "/fake-ref"; fs::create_directories(fake_dir);
  ghostane::write_npz(fake_dir + "/vectors.npz", arrays);
  write_file(fake_dir + "/vectors.json", index.dump(2));
  write_file(fake_dir + "/manifest.json", R"({"model":{"id":"tencent/WeMM-Embedding-Omni-0.9B","revision":"synthetic-test"}})"); 
  const std::string ref_out = tmp + "/chunk-ref-pass.json";
  { const Run x = run_process(exe, {"-m", model, "--chunk-state-check", cases_path, "--chunk-sizes", "1,3", "--chunk-reference-dir", fake_dir, "--self-check-output", ref_out}, 60000); check(x.code == 0, "chunk-state-check passes against matching saved official reference vectors"); }
  ghostane::Json ref_ok = ghostane::Json::object(); try { ref_ok = ghostane::Json::parse(read_file(ref_out)); } catch (...) {}
  check(ref_ok.at("reference").at("provided").as_bool() && ref_ok.at("summary").at("all_passed").as_bool(), "official reference checks are recorded and pass");
  arrays.begin()->second.values[0] += 0.5f; ghostane::write_npz(fake_dir + "/vectors.npz", arrays);
  const std::string bad_out = tmp + "/chunk-ref-tampered.json";
  { const Run x = run_process(exe, {"-m", model, "--chunk-state-check", cases_path, "--chunk-sizes", "1,3", "--chunk-reference-dir", fake_dir, "--self-check-output", bad_out}, 60000); check(x.code == 1 && x.out.find("chunk-state check FAILED") != std::string::npos, "tampered official chunk reference fails with exit 1 and FAILED summary"); }
  ghostane::Json bad = ghostane::Json::object(); try { bad = ghostane::Json::parse(read_file(bad_out)); } catch (...) {}
  check(bad.at("status").as_string() == "failed" && !bad.at("failures").as_array().empty(), "tampered reference report fails with listed failures");
  bool named = false, gap = false;
  for (const auto &fail : bad.at("failures").as_array()) { if (fail.at("bucket").as_string().find("cosine_vs_official") != std::string::npos) { named = true; const auto &d = fail.at("deviation"); if (d.at("cosine_gap").as_number() > 0.0001) gap = true; } }
  check(named && gap, "tampered reference failure names cosine_vs_official bucket with cosine_gap");
  { const Run x = run_process(exe, {"-m", model, "--chunk-state-check", cases_path, "--chunk-sizes", "1", "--chunk-reference-dir", tmp + "/no-such-ref", "--self-check-output", tmp + "/no-ref.json"}, 30000); check(x.code == 2 && x.err.find("no-such-ref") != std::string::npos, "missing chunk reference directory exits 2 and names path"); }
}
}  // namespace
int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 4) { std::fprintf(stderr, "usage: wemm_chunk_state_tests <exe> <model-dir> <reference-dir>\n"); return 2; }
  const std::string exe = argv[1], model = argv[2], ref = argv[3];
  const std::string tmp = make_temp_dir();
  test_help_and_rejections(exe, tmp);
  const bool have = fs::exists(model + "/config.json") && fs::exists(model + "/model.safetensors") && fs::exists(ref + "/manifest.json");
  if (!have) { std::printf("\nSKIP real-model T21 checks: model/reference not found at %s / %s\n", model.c_str(), ref.c_str()); }
  else { test_chunked_self_check(exe, model, ref, tmp); test_chunk_state_check(exe, model, tmp); }
  std::error_code ec; fs::remove_all(tmp, ec);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures); return g_failures == 0 ? 0 : 1;
}