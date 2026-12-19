// Unit tests for T13b independent offline pre-packaging (--pack-only).
// Pure CLI parsing and cache invalidation helpers; no Core ML or real model.

#include <cstdlib>
#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include "cli.h"
#include "coreml_cache.h"
#include "wemm_weights.h"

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

bool contains(const std::string &text, const std::string &needle) {
  return text.find(needle) != std::string::npos;
}

fs::path make_temp_dir(const std::string &prefix) {
  const char *tmpdir = std::getenv("TMPDIR");
  std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/" + prefix + "-XXXXXX";
  std::vector<char> buffer(pattern.begin(), pattern.end());
  buffer.push_back('\0');
  char *created = ::mkdtemp(buffer.data());
  if (created == nullptr) {
    std::perror("mkdtemp");
    std::exit(2);
  }
  return fs::path(created);
}

void write_text(const fs::path &path, const std::string &text) {
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << text;
  if (!out) {
    std::fprintf(stderr, "cannot write %s\n", path.c_str());
    std::exit(2);
  }
}

ghostane::CoreMlCacheConfig config_for_test() {
  ghostane::CoreMlCacheConfig config;
  config.model_name = "embeddinggemma-2";
  config.function_name = "embed_64";
  config.bucket_tokens = 64;
  config.compute_units = "cpuAndNeuralEngine";
  config.profile = "fp16";
  config.os_version = "TestOS 1.0 (Build TEST)";
  return config;
}

void test_cli_pack_only() {
  std::printf("\n[CLI --pack-only]\n");
  {
    const auto parsed = ghostane::parse_cli({"--pack-only", "-m", "/model", "--cache-dir", "/cache"});
    check(parsed.ok(), "--pack-only with model and cache dir parses");
    check(parsed.ok() && parsed.options.pack_only, "--pack-only sets pack_only");
    check(parsed.ok() && parsed.options.model == "/model" && parsed.options.cache_dir == "/cache",
          "--pack-only preserves model and cache dir options");
  }
  {
    const auto parsed = ghostane::parse_cli({"--pack-only"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && contains(parsed.error, "--pack-only") &&
              contains(parsed.error, "--model"),
          "--pack-only without -m/--model is a usage error (exit 2)");
  }
  {
    const auto parsed = ghostane::parse_cli({"--pack-only", "-m", "/model", "--ane-quant", "fp16"});
    check(parsed.ok() && parsed.options.ane_quant_explicit &&
              parsed.options.ane_quant == ghostane::AneQuantMode::kFp16,
          "--ane-quant fp16 is accepted in --pack-only mode and bound to the cache key");
  }
  {
    const auto parsed = ghostane::parse_cli({"--pack-only", "-m", "/model", "--ane-quant", "w8a16"});
    check(parsed.ok() && parsed.options.ane_quant_explicit &&
              parsed.options.ane_quant == ghostane::AneQuantMode::kW8A16,
          "--ane-quant w8a16 is accepted in --pack-only mode and bound to the isolated cache key");
  }
  {
    const auto parsed = ghostane::parse_cli({"--pack-only", "-m", "/model", "--ane-quant", "w4a16"});
    check(parsed.ok() && parsed.options.ane_quant_explicit &&
              parsed.options.ane_quant == ghostane::AneQuantMode::kW4A16,
          "--ane-quant w4a16 is accepted in --pack-only mode and bound to the isolated cache key");
  }
  {
    const auto parsed = ghostane::parse_cli({"--pack-only", "-m", "/model", "--ane-quant", "w8a8"});
    check(parsed.ok() && parsed.options.ane_quant_explicit && parsed.options.ane_quant == ghostane::AneQuantMode::kW8A8,
          "--ane-quant w8a8 is accepted in --pack-only mode and bound to the cache key");
  }
  {
    const auto parsed = ghostane::parse_cli({"--pack-only", "-m", "/model", "--ane-quant", "w4a16"});
    check(!parsed.ok() && parsed.error_exit_code == 1,
          "unimplemented --ane-quant w4a16 remains an explicit non-zero rejection in --pack-only");
  }
  {
    const auto parsed = ghostane::parse_cli({"--pack-only", "-m", "/model", "--self-check"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && contains(parsed.error, "mutually exclusive"),
          "--pack-only and --self-check are mutually exclusive");
  }
  {
    const auto parsed = ghostane::parse_cli(
        {"--pack-only", "-m", "/model", "--chunk-state-check", "/cases.json"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && contains(parsed.error, "mutually exclusive"),
          "--pack-only and --chunk-state-check are mutually exclusive");
  }
  const std::vector<std::string> serving_only = {
      "--embedding", "--embeddings", "--metrics", "--alias", "--api-key"};
  for (const std::string &flag : serving_only) {
    std::vector<std::string> args = {"--pack-only", "-m", "/model", flag};
    if (flag == "--alias" || flag == "--api-key") args.push_back("value");
    const auto parsed = ghostane::parse_cli(args);
    check(!parsed.ok() && parsed.error_exit_code == 2 && contains(parsed.error, "only valid in serving mode"),
          flag + " is rejected with --pack-only as serving-only");
  }
  {
    const auto parsed = ghostane::parse_cli({"--pack-only", "-m", "/model", "--mmproj", "/vision.mlpackage"});
    check(parsed.ok() && parsed.options.mmproj == "/vision.mlpackage",
          "--mmproj is accepted with --pack-only so explicit media packs are validated");
  }
  {
    const auto parsed = ghostane::parse_cli({"--pack-only", "-m", "/model", "--port", "18080"});
    check(parsed.ok() && parsed.options.port == 18080,
          "--port is parsed but ignored by --pack-only (no listener is created)");
  }
  const std::string help = ghostane::help_text();
  check(contains(help, "--pack-only") && contains(help, "without binding or listening") &&
            contains(help, "JSON") && contains(help, "compile_calls=0"),
        "--help documents --pack-only offline preparation, JSON output, no listening and warm reuse");
}

void test_invalidate_cache_entry(const fs::path &temp) {
  std::printf("\n[cache entry invalidation for incomplete packs]\n");
  const fs::path model = temp / "invalidate-model";
  write_text(model / "EmbeddingGemma2Text.mlpackage/Manifest.json", "{\"rootModelIdentifier\":\"synthetic\"}\n");
  write_text(model / "EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel", "synthetic-model");
  write_text(model / "EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/weights/weight.bin", "synthetic-weight");
  write_text(model / "embeddings.bf16", "synthetic-table");
  write_text(model / "tokenizer.json", "{\"synthetic\":true}\n");
  ghostane::CoreMlSourceFingerprint source;
  std::string error;
  check(ghostane::compute_coreml_source_fingerprint(model.string(), &source, &error), "synthetic fingerprint");
  const ghostane::CoreMlCacheConfig config = config_for_test();
  const std::string key = ghostane::compute_coreml_cache_key(source, config);
  const ghostane::CoreMlCachePaths paths = ghostane::coreml_cache_paths((temp / "invalidate-cache").string(), key);
  const ghostane::CoreMlCachePaths other = ghostane::coreml_cache_paths((temp / "invalidate-cache").string(),
                                                                         std::string(64, 'a'));
  std::string staging;
  check(ghostane::prepare_coreml_staging_path(other, &staging, &error), "sibling entry staging prepared");
  write_text(fs::path(staging) / "model.mil", "sibling-artifact");
  ghostane::CoreMlCacheManifest sibling_manifest;
  sibling_manifest.cache_key = other.entry_dir;
  sibling_manifest.artifact_files = {{"model.mil", 14, ghostane::sha256_bytes("sibling-artifact")}};
  sibling_manifest.artifact_bytes = 14;
  check(ghostane::publish_coreml_cache_entry(other, staging, sibling_manifest, &error), "sibling entry published");
  check(ghostane::prepare_coreml_staging_path(paths, &staging, &error), "target entry staging prepared");
  write_text(fs::path(staging) / "model.mil", "compiled-v1");
  write_text(fs::path(staging) / "weights/weight.bin", "weights-v1");
  ghostane::CoreMlCacheManifest manifest;
  check(ghostane::build_coreml_cache_manifest(source, config, staging, &manifest, &error),
        "manifest built before invalidation");
  check(ghostane::publish_coreml_cache_entry(paths, staging, manifest, &error), "target entry published");
  std::string reason;
  check(ghostane::validate_coreml_cache_entry(paths, source, config, &reason) == ghostane::CoreMlCacheValidation::kHit,
        "published target entry validates as hit before invalidation");
  check(ghostane::invalidate_coreml_cache_entry(paths, &error), "invalidate_coreml_cache_entry succeeds");
  check(!fs::exists(paths.manifest_path), "invalidation removes manifest.json so the pack is no longer marked valid");
  check(!fs::exists(paths.artifact_dir), "invalidation removes the cached artifact directory");
  check(ghostane::validate_coreml_cache_entry(paths, source, config, &reason) == ghostane::CoreMlCacheValidation::kMiss,
        "invalidated entry is a miss, never a hit");
  check(fs::is_regular_file(other.manifest_path) && fs::is_directory(other.artifact_dir),
        "invalidation leaves sibling cache entries untouched");
  error.clear();
  check(ghostane::invalidate_coreml_cache_entry(paths, &error), "invalidation is idempotent on an absent entry");
  error.clear();
  check(ghostane::invalidate_coreml_cache_entry(ghostane::coreml_cache_paths("/nonexistent/cache", key), &error),
        "invalidation is a no-op for an absent cache root");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const fs::path temp = make_temp_dir("ghostane-pack-only-tests");
  test_cli_pack_only();
  test_invalidate_cache_entry(temp);
  std::error_code ec;
  fs::remove_all(temp, ec);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
