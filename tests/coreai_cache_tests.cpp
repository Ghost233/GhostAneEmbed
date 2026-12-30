#include "cli.h"
#include "coreai_cache.h"
#include "json_dom.h"
#include "wemm_weights.h"

#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

extern char **environ;

namespace {
namespace fs = std::filesystem;

int failures = 0;

void check(bool cond, const std::string &msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    ++failures;
  }
}

void write_file(const fs::path &p, const std::string &content, bool exec = false) {
  fs::create_directories(p.parent_path());
  std::ofstream out(p, std::ios::binary | std::ios::trunc);
  out << content;
  out.close();
  if (exec) ::chmod(p.c_str(), 0755);
}

std::string make_temp_dir(const char *tag) {
  std::string tmpl = std::string("/tmp/ghostane-coreai-test-") + tag + "-XXXXXX";
  char *res = ::mkdtemp(tmpl.data());
  if (res == nullptr) { std::abort(); }
  return std::string(res);
}

int run_binary(const std::string &bin, const std::vector<std::string> &args, std::string *stdout_out) {
  int pipefd[2] = {-1, -1};
  if (::pipe(pipefd) != 0) return -1;
  posix_spawn_file_actions_t fa;
  posix_spawn_file_actions_init(&fa);
  posix_spawn_file_actions_adddup2(&fa, pipefd[1], STDOUT_FILENO);
  posix_spawn_file_actions_addclose(&fa, pipefd[0]);
  posix_spawn_file_actions_addclose(&fa, pipefd[1]);
  std::vector<char *> argv;
  argv.push_back(const_cast<char *>(bin.c_str()));
  for (const auto &a : args) argv.push_back(const_cast<char *>(a.c_str()));
  argv.push_back(nullptr);
  pid_t pid = -1;
  const int rc = ::posix_spawn(&pid, bin.c_str(), &fa, nullptr, argv.data(), environ);
  posix_spawn_file_actions_destroy(&fa);
  ::close(pipefd[1]);
  if (rc != 0) { ::close(pipefd[0]); return -1; }
  std::string buf;
  char tmp[1024];
  ssize_t n = 0;
  while ((n = ::read(pipefd[0], tmp, sizeof(tmp))) > 0) buf.append(tmp, static_cast<std::size_t>(n));
  ::close(pipefd[0]);
  int status = 0;
  ::waitpid(pid, &status, 0);
  if (stdout_out) *stdout_out = buf;
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

void test_cli_parsing() {
  using ghostane::parse_cli;
  {
    auto r = parse_cli({"--coreai-cache", "status", "--model", "/tmp/model.gguf", "--ctx-size", "8192"});
    check(r.ok() && r.options.coreai_cache && r.options.coreai_cache_action == "status" && r.options.ctx_size == 8192,
          "valid --coreai-cache status");
  }
  {
    auto r = parse_cli({"--coreai-cache=prepare", "-m", "/tmp/model.gguf"});
    check(r.ok() && r.options.coreai_cache && r.options.coreai_cache_action == "prepare" && r.options.ctx_size == 0,
          "valid --coreai-cache=prepare default ctx");
  }
  {
    auto r = parse_cli({"--coreai-cache", "rebuild", "--model", "/tmp/model.gguf"});
    check(r.ok() && r.options.coreai_cache_action == "rebuild", "valid rebuild");
  }
  {
    auto r = parse_cli({"--coreai-cache", "clear", "--model", "/tmp/model.gguf"});
    check(r.ok() && r.options.coreai_cache_action == "clear", "valid clear");
  }
  check(!parse_cli({"--coreai-cache", "bogus", "--model", "/tmp/model.gguf"}).ok(), "reject bogus action");
  check(!parse_cli({"--coreai-cache", "status", "--model", "relative.gguf"}).ok(), "reject relative model");
  check(!parse_cli({"--coreai-cache", "status"}).ok(), "reject missing model");
  check(!parse_cli({"--coreai-cache", "status", "--coreai-cache", "clear", "--model", "/tmp/m.gguf"}).ok(), "reject duplicate");
  check(!parse_cli({"--coreai-cache", "status", "--pack-only", "--model", "/tmp/m.gguf"}).ok(), "reject with --pack-only");
  check(!parse_cli({"--coreai-cache", "status", "--allow-truncate", "--model", "/tmp/m.gguf"}).ok(), "reject with --allow-truncate");
}

void test_buckets_and_contracts() {
  std::vector<ghostane::GemmaTextBucket> buckets;
  std::size_t limit = 0;
  std::string err;
  check(ghostane::select_coreai_buckets(0, &buckets, &limit, &err) && limit == 8192 && buckets.size() == 7,
        "ctx 0 selects all 7 buckets");
  const std::vector<std::size_t> expected = {64, 512, 768, 3072, 4096, 6144, 8192};
  for (std::size_t i = 0; i < expected.size() && i < buckets.size(); ++i) {
    check(buckets[i].tokens == expected[i], "bucket order mismatch");
    GhostaneCoreAiTensorSpec ins[4];
    GhostaneCoreAiTensorSpec out;
    check(ghostane::coreai_build_bucket_tensor_specs(buckets[i], ins, &out, &err), "tensor specs valid");
    check(std::string(ins[0].name) == "inputs_embeds" && ins[0].shape[1] == static_cast<int64_t>(expected[i]),
          "inputs_embeds shape matches bucket");
    check(std::string(out.name) == "embedding" && out.scalar_type == GHOSTANE_COREAI_FLOAT32 && out.shape[1] == 768,
          "embedding output contract");
  }
  check(ghostane::select_coreai_buckets(100, &buckets, &limit, &err) && buckets.size() == 2 && buckets.back().tokens == 512,
        "ctx 100 selects 64 and 512");
  check(!ghostane::select_coreai_buckets(8193, &buckets, &limit, &err), "ctx 8193 rejected");
}

void test_keys_paths_and_converter_hash() {
  const std::string tmp = make_temp_dir("conv");
  const fs::path exe_dir = fs::path(tmp) / "bin";
  const fs::path wrapper = exe_dir / "ghost-ane-coreai-convert";
  const fs::path py = exe_dir / "coreai-converter" / "convert.py";
  write_file(wrapper, "#!/bin/sh\nexit 0\n", true);
  write_file(py, "# v1\n", false);

  ghostane::CoreAiConverterResolution r1, r2, r3;
  std::string err;
  check(ghostane::resolve_coreai_converter("", exe_dir.string(), &r1, &err) && r1.available && !r1.explicit_env,
        "discover adjacent converter");
  write_file(py, "# v2 changed\n", false);
  check(ghostane::resolve_coreai_converter("", exe_dir.string(), &r2, &err) && r2.available && r2.sha256 != r1.sha256,
        "converter_sha256 tracks coreai-converter/convert.py changes");
  check(ghostane::resolve_coreai_converter("", (fs::path(tmp) / "empty").string(), &r3, &err) && !r3.available,
        "missing default converter is clean unavailable");
  check(!ghostane::resolve_coreai_converter("/nonexistent/converter-xyz", "", &r3, &err),
        "explicit missing env converter fails");

  ghostane::CoreMlSourceFingerprint fp1;
  fp1.sha256 = std::string(64, 'a');
  ghostane::CoreMlSourceFingerprint fp2;
  fp2.sha256 = std::string(64, 'b');
  const auto b64 = ghostane::gemma_gguf_text_buckets().front();
  const auto b512 = ghostane::gemma_gguf_text_buckets()[1];
  const std::string k1 = ghostane::compute_coreai_cache_key(fp1, b64, "f16-gguf");
  const std::string k2 = ghostane::compute_coreai_cache_key(fp2, b64, "f16-gguf");
  const std::string k3 = ghostane::compute_coreai_cache_key(fp1, b512, "f16-gguf");
  check(k1.size() == 64 && k1 != k2 && k1 != k3, "cache keys isolate source and bucket");
  const auto p64 = ghostane::coreai_cache_paths(tmp, k1, b64);
  check(fs::path(p64.aimodel_path).filename() == "EmbeddingGemma2Text64.aimodel", "fixed aimodel basename");
  check(fs::path(p64.lock_path).parent_path() == fs::path(p64.root_dir), "lock outside replaceable entry dir");
  check(p64.package_dir_name == "EmbeddingGemma2Text.mlpackage", "embed_64 package name matches coreml");
  const auto p512 = ghostane::coreai_cache_paths(tmp, k3, b512);
  check(p512.package_dir_name == "EmbeddingGemma2Text512.mlpackage", "embed_512 package name");
  fs::remove_all(tmp);
}

void test_manifest_json_and_clear_isolation() {
  const std::string tmp = make_temp_dir("clear");
  ghostane::CoreMlSourceFingerprint fp1;
  fp1.sha256 = std::string(64, '1');
  ghostane::CoreMlSourceFingerprint fp2;
  fp2.sha256 = std::string(64, '2');
  const auto b64 = ghostane::gemma_gguf_text_buckets().front();
  const std::string k1 = ghostane::compute_coreai_cache_key(fp1, b64, "f16-gguf");
  const std::string k2 = ghostane::compute_coreai_cache_key(fp2, b64, "f16-gguf");
  const auto p1 = ghostane::coreai_cache_paths(tmp, k1, b64);
  const auto p2 = ghostane::coreai_cache_paths(tmp, k2, b64);
  write_file(fs::path(p1.entry_dir) / "manifest.json", "{not json");
  write_file(fs::path(p2.entry_dir) / "marker.txt", "keep-sibling");
  ghostane::CoreAiConverterResolution no_conv;
  const auto missing_rep = ghostane::coreai_inspect_bucket(tmp, fp2, "f16-gguf", b64, no_conv, false);
  check(missing_rep.state == ghostane::CoreAiBucketState::kInvalid && !missing_rep.has_bytes,
        "partial entry without aimodel is invalid without fabricated bytes");
  const auto bad_rep = ghostane::coreai_inspect_bucket(tmp, fp1, "f16-gguf", b64, no_conv, false);
  check(bad_rep.state == ghostane::CoreAiBucketState::kInvalid && !bad_rep.has_compile_ms,
        "corrupt manifest is invalid and omits compile_ms");

  ghostane::CoreAiCacheCommandReport cmd_rep;
  cmd_rep.supported = true;
  ghostane::CoreAiBucketReport bm;
  bm.tokens = 64;
  bm.state = ghostane::CoreAiBucketState::kMissing;
  cmd_rep.buckets.push_back(bm);
  const std::string dumped = ghostane::coreai_cache_report_to_json(cmd_rep).dump(-1);
  check(dumped.find("\n") == std::string::npos &&
            dumped.find("\"bytes\"") == std::string::npos &&
            dumped.find("\"compiled_at\"") == std::string::npos &&
            dumped.find("\"compile_ms\"") == std::string::npos,
        "missing bucket omits unknown fields and stays single-line JSON");

  ghostane::CoreAiBucketReport clear_rep;
  std::string err;
  check(ghostane::coreai_clear_bucket(tmp, fp1, "f16-gguf", b64, &clear_rep, &err), "clear succeeds");
  check(!fs::exists(p1.entry_dir), "target model entry removed");
  check(fs::exists(fs::path(p2.entry_dir) / "marker.txt"), "sibling model entry preserved");

  ghostane::CoreAiCacheManifest m;
  m.cache_key = k1;
  m.source_sha256 = fp1.sha256;
  m.source_dtype = "f16-gguf";
  m.function_name = b64.function;
  m.bucket_tokens = b64.tokens;
  m.slots = b64.slots;
  m.graph_version = ghostane::coreai_bucket_graph_version(b64);
  m.os_version = "27.2.1";
  m.device_arch = "arm64";
  m.aimodel_filename = p1.aimodel_filename;
  m.aimodel_bytes = 123;
  m.aimodel_sha256 = std::string(64, 'c');
  m.compiled_at = "2026-12-30T14:45:00Z";
  m.compile_ms = 1200;
  ghostane::CoreAiCacheManifest parsed;
  check(ghostane::coreai_manifest_from_json(ghostane::coreai_manifest_to_json(m), &parsed, &err) &&
            parsed.aimodel_bytes == 123 && parsed.compiled_at == "2026-12-30T14:45:00Z" && parsed.compile_ms == 1200,
        "manifest round-trip");
  fs::remove_all(tmp);
}

void test_cli_binary(const std::string &bin) {
  std::string out;
  check(run_binary(bin, {"--coreai-cache", "invalid", "--model", "/tmp/x.gguf"}, &out) == 2,
        "binary rejects invalid action with exit 2");
  check(run_binary(bin, {"--coreai-cache", "status", "--model", "rel.gguf"}, &out) == 2,
        "binary rejects relative model with exit 2");
  const std::string tmp = make_temp_dir("bin");
  const fs::path fake = fs::path(tmp) / "not.gguf";
  write_file(fake, "not-a-gguf-file");
  check(run_binary(bin, {"--coreai-cache", "status", "--model", fake.string()}, &out) == 1,
        "binary rejects non-GGUF file with exit 1");
  fs::remove_all(tmp);
}

}  // namespace

int main(int argc, char **argv) {
  test_cli_parsing();
  test_buckets_and_contracts();
  test_keys_paths_and_converter_hash();
  test_manifest_json_and_clear_isolation();
  check(ghostane::coreai_runtime_supported(), "Core AI runtime reports supported on macOS 27+");
  check(!ghostane::coreai_device_architecture().empty(), "Core AI device architecture non-empty");
  if (argc >= 2) test_cli_binary(argv[1]);
  if (failures > 0) {
    std::cerr << failures << " test(s) failed\n";
    return 1;
  }
  std::cout << "coreai_cache_tests: PASS\n";
  return 0;
}
