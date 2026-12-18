// Fast unit tests for the shared offline self-check CLI contract (T12).
// Verifies --cache-dir is accepted with Gemma Core ML self-check while the
// existing WeMM / chunk-state / --ane-quant serving-mode restrictions stay intact,
// and that --help documents both the CPU reference and Core ML/ANE self-check paths.

#include <cstdio>
#include <string>

#include "cli.h"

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

bool has(const std::string &text, const std::string &needle) {
  return text.find(needle) != std::string::npos;
}

void test_cli_contract() {
  std::printf("\n[cli options]\n");
  {
    const auto parsed = ghostane::parse_cli({"-m", "/gemma-model", "--self-check", "--cache-dir", "/tmp/gemma-cache"});
    check(parsed.ok(), "--cache-dir is accepted with --self-check (Gemma Core ML cache root)");
    check(parsed.ok() && parsed.options.self_check && parsed.options.cache_dir == "/tmp/gemma-cache",
          "--self-check keeps the requested cache directory");
  }
  {
    const auto parsed = ghostane::parse_cli({"-m", "/gemma-model", "--self-check", "--reference-dir", "/ref",
                                             "--self-check-output", "/tmp/report.json", "--cache-dir", "/tmp/cache"});
    check(parsed.ok() && parsed.options.reference_dir == "/ref" && parsed.options.self_check_output == "/tmp/report.json" &&
              parsed.options.cache_dir == "/tmp/cache",
          "--self-check keeps reference-dir/self-check-output/cache-dir together");
  }
  {
    const auto parsed = ghostane::parse_cli({"-m", "/wemm", "--self-check", "--ane-segment", "--cache-dir", "/tmp/cache"});
    check(parsed.ok() && parsed.options.ane_segment && parsed.options.cache_dir == "/tmp/cache",
          "--ane-segment remains accepted with --self-check");
  }
  {
    const auto parsed = ghostane::parse_cli({"-m", "/wemm", "--chunk-state-check", "/cases.json", "--chunk-sizes", "3",
                                             "--cache-dir", "/tmp/cache"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "cache-dir") && has(parsed.error, "serving mode"),
          "--cache-dir stays rejected for --chunk-state-check");
  }
  {
    const auto parsed = ghostane::parse_cli({"-m", "/gemma", "--self-check", "--ane-quant", "fp16"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "ane-quant") && has(parsed.error, "serving mode"),
          "--ane-quant stays rejected for --self-check (serving-only)");
  }
  {
    const auto parsed = ghostane::parse_cli({"--self-check"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "-m"),
          "--self-check still requires -m");
  }
  {
    const auto parsed = ghostane::parse_cli({"-m", "/gemma", "--self-check", "--cache-dir"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "--cache-dir") && has(parsed.error, "value"),
          "--cache-dir without a value stays a usage error (exit 2)");
  }
}

void test_help() {
  std::printf("\n[help]\n");
  const std::string help = ghostane::help_text();
  for (const char *needle : {"--self-check", "--ane-segment", "--reference-dir", "--self-check-output", "--cache-dir",
                             "cpu-fp32-reference", "ane_used=false", "formal_ane_success=false", "reference path only",
                             "without listening", "EmbeddingGemma 2", "Core ML", "coreml", "fp16", "embed_64",
                             "cpuAndNeuralEngine", "0.999", "ane_used=true", "exit code 2", "exit code 1"}) {
    check(has(help, needle), std::string("--help mentions ") + needle);
  }
}

}  // namespace

int main() {
  test_cli_contract();
  test_help();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
