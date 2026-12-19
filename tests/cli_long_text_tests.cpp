// Unit tests for T07 serving CLI options: -c/--ctx-size and --allow-truncate.
#include <cstdio>
#include <string>
#include <vector>

#include "cli.h"

namespace {
int g_checks = 0;
int g_failures = 0;
void check(bool condition, const std::string &what) {
  ++g_checks;
  if (condition) std::printf("ok   %s\n", what.c_str());
  else { ++g_failures; std::printf("FAIL %s\n", what.c_str()); }
}

void test_defaults() {
  std::printf("\n[defaults]\n");
  const auto parsed = ghostane::parse_cli({});
  check(parsed.ok(), "empty CLI parses");
  check(parsed.options.ctx_size == 0, "-c defaults to 0 (model default)");
  check(!parsed.options.allow_truncate, "--allow-truncate defaults off (overlong rejected)");
}

void test_accepted_forms() {
  std::printf("\n[accepted -c/--ctx-size forms]\n");
for (const auto &args : std::vector<std::vector<std::string>>{{"-c", "0"}, {"-c", "64"}, {"-c", "8192"}, {"-c", "32768"},
                                                                {"--ctx-size", "128"}, {"--ctx-size=256"},
                                                                {"-c=512"}, {"-c768"}, {"-c", "8192", "-m", "model"}}) {
    const auto parsed = ghostane::parse_cli(args);
    check(parsed.ok(), "parses: " + [&] { std::string s; for (const auto &a : args) s += (s.empty() ? "" : " ") + a; return s; }());
  }
  check(ghostane::parse_cli({"-c", "8192"}).options.ctx_size == 8192, "-c 8192 records 8192");
  check(ghostane::parse_cli({"--ctx-size", "128"}).options.ctx_size == 128, "--ctx-size 128 records 128");
  check(ghostane::parse_cli({"--ctx-size=4096"}).options.ctx_size == 4096, "--ctx-size=4096 records 4096");
  check(ghostane::parse_cli({"-c=256"}).options.ctx_size == 256, "-c=256 records 256");
  check(ghostane::parse_cli({"-c1024"}).options.ctx_size == 1024, "-c1024 records 1024");
check(ghostane::parse_cli({"-c", "0"}).options.ctx_size_explicit, "-c 0 is remembered as explicit");
check(ghostane::parse_cli({"-c", "32768"}).options.ctx_size == 32768, "-c 32768 records the WeMM model maximum");
check(ghostane::parse_cli({"-c", "8193"}).options.ctx_size == 8193,
      "-c 8193 parses for the WeMM 32768 maximum (EmbeddingGemma 2 rejects above 8192 at load)");
}

void test_rejections() {
  std::printf("\n[rejected -c forms]\n");
  const std::vector<std::vector<std::string>> bad = {
      {"-c"}, {"--ctx-size"}, {"--ctx-size="}, {"-c="}, {"-c", "-1"}, {"-c", "1.5"}, {"-c", "64x"},
{"-c", "abc"}, {"-c", "32769"}, {"-c", "999999"}, {"--ctx-size", "18446744073709551616"},
      {"-c", "64", "-c", "128"}, {"-c", "64", "--ctx-size", "128"}, {"--ctx-size", "128", "--ctx-size=256"},
      {"-cfoo"}, {"--ctx-size", ""}};
  for (const auto &args : bad) {
    const auto parsed = ghostane::parse_cli(args);
    std::string label; for (const auto &a : args) label += (label.empty() ? "" : " ") + a;
    check(!parsed.ok() && parsed.error_exit_code == 2, "rejects: " + label + " -> " + parsed.error);
  }
}

void test_truncate_and_modes() {
  std::printf("\n[--allow-truncate and serving-mode gating]\n");
  const auto on = ghostane::parse_cli({"--allow-truncate", "-c", "64"});
  check(on.ok() && on.options.allow_truncate && on.options.ctx_size == 64,
        "--allow-truncate combines with -c in serving mode");
  const auto before = ghostane::parse_cli({"--allow-truncate"});
  check(before.ok() && before.options.allow_truncate, "--allow-truncate alone is accepted");
  const auto eq = ghostane::parse_cli({"--allow-truncate=true"});
  check(!eq.ok() && eq.error_exit_code == 2, "--allow-truncate=true is not a valid flag form");
  for (const std::vector<std::string> &args : std::vector<std::vector<std::string>>{
           {"--allow-truncate", "--self-check", "-m", "model"},
           {"-c", "64", "--self-check", "-m", "model"},
           {"--allow-truncate", "-m", "model", "--chunk-state-check", "cases.json", "--chunk-sizes", "64"},
           {"-c", "64", "-m", "model", "--chunk-state-check", "cases.json", "--chunk-sizes", "64"}}) {
    const auto parsed = ghostane::parse_cli(args);
    check(!parsed.ok() && parsed.error_exit_code == 2 && parsed.error.find("serving mode") != std::string::npos,
          "serving-only option rejected outside serving mode: " + args[0]);
  }
  const auto help = ghostane::help_text();
  check(help.find("-c, --ctx-size") != std::string::npos && help.find("--allow-truncate") != std::string::npos,
        "--help lists -c, --ctx-size and --allow-truncate");
check(help.find("8192") != std::string::npos && help.find("model default") != std::string::npos,
      "--help explains 0=model default and the 8192 EmbeddingGemma bound");
check(help.find("32768") != std::string::npos,
      "--help lists the WeMM 32768 maximum context and accepted range");
  check(help.find("truncat") != std::string::npos, "--help explains truncation policy");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_defaults();
  test_accepted_forms();
  test_rejections();
  test_truncate_and_modes();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
