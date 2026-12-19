// T54b: pure C++ tests for WeMM GGUF dual companion mounting (vision clip
// mmproj + audio GGUF projection resource on one WeMM GGUF language pack).
// No engine process and no private ANE work: CLI parsing rules here;
// companion validation real-file probes run only when the read-only inputs
// are provided via GHOSTANE_T54B_* environment variables.

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "cli.h"
#include "wemm_embedding.h"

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

std::string env_path(const char *name) {
  const char *value = std::getenv(name);
  return value == nullptr ? std::string() : std::string(value);
}

bool write_bytes(const std::string &path, const std::string &bytes) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  return static_cast<bool>(out);
}

void test_companion_resolver_real_files() {
  const std::string vision = env_path("GHOSTANE_T54B_VISION_GGUF");
  const std::string audio = env_path("GHOSTANE_T54B_AUDIO_GGUF");
  const std::string language = env_path("GHOSTANE_T54B_LANGUAGE_GGUF");
  namespace fs = std::filesystem;
  std::error_code ec;
  if (vision.empty() || audio.empty() || language.empty() ||
      !fs::is_regular_file(vision, ec) || !fs::is_regular_file(audio, ec) ||
      !fs::is_regular_file(language, ec)) {
    std::printf("\n[companion resolver read-only real-file probe skipped; set GHOSTANE_T54B_* paths to run]\n");
    return;
  }
  std::printf("\n[companion resolver: classification, pairing and mismatch diagnostics]\n");
  auto expect_ok = [&](const char *label, const std::string &mmproj, const std::string &audio_mmproj,
                       const std::string &want_vision, const std::string &want_audio) {
    ghostane::WemmGgufCompanions resolved;
    std::string error;
    const bool ok = ghostane::resolve_wemm_gguf_companions(mmproj, audio_mmproj, &resolved, &error);
    check(ok && resolved.vision_mmproj == want_vision && resolved.audio_mmproj == want_audio,
          std::string(label) + (ok ? "" : " error=" + error));
  };
  expect_ok("no companion paths -> no towers", "", "", "", "");
  expect_ok("vision only via -mm", vision, "", vision, "");
  expect_ok("audio only via -mm (legacy single-resource semantics)", audio, "", "", audio);
  expect_ok("audio only via --audio-mmproj", "", audio, "", audio);
  expect_ok("vision via -mm + audio via --audio-mmproj -> both towers", vision, audio, vision, audio);
  auto expect_reject = [&](const char *label, const std::string &mmproj, const std::string &audio_mmproj,
                           const std::vector<std::string> &needles) {
    ghostane::WemmGgufCompanions resolved;
    std::string error;
    const bool ok = ghostane::resolve_wemm_gguf_companions(mmproj, audio_mmproj, &resolved, &error);
    bool passed = !ok;
    for (const std::string &needle : needles) passed = passed && has(error, needle);
    check(passed, std::string(label) + " -> " + error.substr(0, 320));
  };
  expect_reject("audio.gguf passed to both -mm and --audio-mmproj rejected as duplicate audio", audio, audio,
                {"both -mm/--mmproj", "--audio-mmproj", "name WeMM audio GGUF projection resources",
                 "pass the vision clip mmproj"});
  expect_reject("vision mmproj passed to --audio-mmproj rejected as kind mismatch", vision, vision,
                {"WeMM GGUF audio mmproj", "expected a WeMM audio GGUF projection resource",
                 "vision clip mmproj", "pass vision resources via -mm/--mmproj"});
  expect_reject("vision via -mm + vision via --audio-mmproj rejected as kind mismatch", vision, vision,
                {"WeMM GGUF audio mmproj", "expected a WeMM audio GGUF projection resource"});
  expect_reject("vision via -mm + language GGUF as --audio-mmproj rejected", vision, language,
                {"WeMM GGUF audio mmproj", "general.architecture", "expected 'wemm_audio'"});
  expect_reject("language GGUF as -mm rejected even with valid --audio-mmproj", language, audio,
                {"WeMM GGUF mmproj", "general.architecture", "expected 'clip'"});
  const fs::path dir = fs::temp_directory_path() / ("ghostane-t54b-unit-" + std::to_string(::getpid()));
  fs::create_directories(dir, ec);
  const std::string bad_magic = (dir / "not-gguf.bin").string();
  write_bytes(bad_magic, "not a gguf resource\n");
  expect_reject("missing --audio-mmproj file rejected naming path", vision, dir.string() + "/missing-audio.gguf",
                {"WeMM GGUF audio mmproj", "missing-audio.gguf", "cannot open"});
  expect_reject("non-GGUF --audio-mmproj rejected", vision, bad_magic,
                {"WeMM GGUF audio mmproj", "not a GGUF", "bad magic"});
  const std::string truncated = (dir / "truncated-audio.gguf").string();
  write_bytes(truncated, std::string("GGUF\x03\x00\x00", 7));
  expect_reject("truncated --audio-mmproj rejected", vision, truncated,
                {"WeMM GGUF audio mmproj", "unexpected end of file", "GGUF"});
  fs::remove_all(dir, ec);
}

void test_cli_companion_rules() {
  std::printf("\n[CLI --mmproj + --audio-mmproj dual companion mounting]\n");
  {
    const auto parsed = ghostane::parse_cli({"-m", "/model.gguf", "-mm", "/vision.gguf",
                                             "--audio-mmproj", "/audio.gguf"});
    check(parsed.ok() && parsed.options.model == "/model.gguf" &&
              parsed.options.mmproj == "/vision.gguf" &&
              parsed.options.audio_mmproj == "/audio.gguf",
          "serving accepts -m text + -mm vision + --audio-mmproj audio");
  }
  {
    const auto parsed = ghostane::parse_cli({"--pack-only", "-m", "/model.gguf",
                                             "--mmproj", "/vision.gguf",
                                             "--audio-mmproj", "/audio.gguf"});
    check(parsed.ok() && parsed.options.mmproj == "/vision.gguf" &&
              parsed.options.audio_mmproj == "/audio.gguf",
          "--pack-only accepts both --mmproj vision and --audio-mmproj audio");
  }
  {
    const auto parsed = ghostane::parse_cli({"-m", "/model.gguf", "--audio-mmproj", "/audio.gguf"});
    check(parsed.ok() && parsed.options.mmproj.empty() &&
              parsed.options.audio_mmproj == "/audio.gguf",
          "serving accepts --audio-mmproj alone (audio-only companion)");
  }
  {
    const auto parsed = ghostane::parse_cli({"--audio-mmproj", "/audio.gguf"});
    check(!parsed.ok() && has(parsed.error, "--audio-mmproj") && has(parsed.error, "requires") &&
              has(parsed.error, "-m"),
          "--audio-mmproj without -m rejected as usage error: " + parsed.error);
  }
  {
    const auto parsed = ghostane::parse_cli({"-m", "/model.gguf", "--audio-mmproj"});
    check(!parsed.ok() && has(parsed.error, "--audio-mmproj") && has(parsed.error, "requires a value"),
          "--audio-mmproj without value rejected: " + parsed.error);
  }
  {
    const auto parsed = ghostane::parse_cli({"-m", "/model.gguf", "--audio-mmproj", "/a.gguf",
                                             "--audio-mmproj", "/b.gguf"});
    check(!parsed.ok() && has(parsed.error, "--audio-mmproj") &&
              has(parsed.error, "cannot be given more than once"),
          "duplicate --audio-mmproj rejected as usage error: " + parsed.error);
  }
  {
    const auto parsed = ghostane::parse_cli({"--pack-only", "-m", "/model.gguf",
                                             "--mmproj", "/a.gguf", "--mmproj", "/b.gguf"});
    check(!parsed.ok() && has(parsed.error, "--mmproj") &&
              has(parsed.error, "cannot be given more than once"),
          "existing duplicate --mmproj rejection unchanged: " + parsed.error);
  }
  {
    const auto parsed = ghostane::parse_cli({"--self-check", "-m", "/model", "--audio-mmproj", "/audio.gguf"});
    check(!parsed.ok() && has(parsed.error, "--audio-mmproj") && has(parsed.error, "serving mode"),
          "--audio-mmproj rejected outside serving/pack-only mode: " + parsed.error);
  }
  {
    const auto parsed = ghostane::parse_cli({"--chunk-state-check", "/cases.json", "-m", "/model",
                                             "--chunk-sizes", "64", "--audio-mmproj", "/audio.gguf"});
    check(!parsed.ok() && has(parsed.error, "--audio-mmproj") && has(parsed.error, "serving mode"),
          "--audio-mmproj rejected in chunk-state mode: " + parsed.error);
  }
  const std::string help = ghostane::help_text();
  check(has(help, "--audio-mmproj") && has(help, "wemm_audio") &&
            has(help, "dual companion") && has(help, "modalities\n                             [text,image,video]") &&
            has(help, "modalities=[text,image,video,audio]") && has(help, "audio is never claimed"),
        "--help documents --audio-mmproj, dual vision+audio mounting and preserves existing vision/audio honesty");
}

}  // namespace

int main() {
  test_cli_companion_rules();
  test_companion_resolver_real_files();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
