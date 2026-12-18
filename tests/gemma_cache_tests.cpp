// Unit tests for the content-addressed compiled Core ML cache helpers (T13a).
// These tests use synthetic directories only and never touch a real model or
// Core ML framework.

#include <cstdlib>
#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include "coreml_cache.h"
#include "json_dom.h"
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

std::string read_text(const fs::path &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

void populate_synthetic_model(const fs::path &root) {
  write_text(root / "EmbeddingGemma2Text.mlpackage/Manifest.json", "{\"rootModelIdentifier\":\"synthetic\"}\n");
  write_text(root / "EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel", "synthetic-model-v1");
  write_text(root / "EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/weights/weight.bin", "synthetic-weight-v1");
  write_text(root / "embeddings.bf16", "synthetic-embedding-table-v1");
  write_text(root / "tokenizer.json", "{\"synthetic\":\"tokenizer\"}\n");
}

ghostane::CoreMlCacheConfig config_for_test(const std::string &os = "TestOS 1.0 (Build TEST)") {
  ghostane::CoreMlCacheConfig config;
  config.model_name = "embeddinggemma-2";
  config.function_name = "embed_64";
  config.bucket_tokens = 64;
  config.compute_units = "cpuAndNeuralEngine";
  config.profile = "fp16";
  config.os_version = os;
  return config;
}

void test_cache_directory_resolution() {
  std::printf("\n[cache directory precedence]\n");
  ghostane::CacheDirInputs inputs;
  inputs.cli_cache_dir = "/cli/cache";
  inputs.env_cache_dir = "/env/cache";
  inputs.home = "/home/user";
  inputs.passwd_home = "/passwd/user";
  auto resolved = ghostane::resolve_cache_directory(inputs);
  check(resolved.path == "/cli/cache", "--cache-dir overrides env and default");
  check(resolved.source == "cli:--cache-dir", "resolution reports the cli source");

  inputs.cli_cache_dir.clear();
  resolved = ghostane::resolve_cache_directory(inputs);
  check(resolved.path == "/env/cache", "GHOST_ANE_EMBED_CACHE_DIR overrides default when --cache-dir is absent");
  check(contains(resolved.source, "GHOST_ANE_EMBED_CACHE_DIR"), "resolution reports the env source");

  inputs.env_cache_dir.clear();
  resolved = ghostane::resolve_cache_directory(inputs);
  check(resolved.path == "/home/user/Library/Caches/GhostAneEmbed", "default is the independent user cache under HOME");
  check(contains(resolved.source, "default"), "resolution reports the default source");

  inputs.home = "/home/user/";
  resolved = ghostane::resolve_cache_directory(inputs);
  check(resolved.path == "/home/user/Library/Caches/GhostAneEmbed", "HOME with trailing slash still resolves cleanly");

  inputs.home.clear();
  resolved = ghostane::resolve_cache_directory(inputs);
  check(resolved.path == "/passwd/user/Library/Caches/GhostAneEmbed", "passwd home is the fallback when HOME is unset");

  inputs.passwd_home.clear();
  resolved = ghostane::resolve_cache_directory(inputs);
  check(resolved.path == "/tmp/GhostAneEmbed", "last-resort default is /tmp/GhostAneEmbed");
}

void test_source_fingerprint_and_key(const fs::path &temp) {
  std::printf("\n[source fingerprint and cache key]\n");
  const fs::path model = temp / "synthetic-model";
  const fs::path copy = temp / "synthetic-model-copy";
  populate_synthetic_model(model);
  write_text(model / "manifest.json", "{\"name\":\"synthetic-config\"}\n");
  fs::copy(model, copy, fs::copy_options::recursive);

  ghostane::CoreMlSourceFingerprint first;
  std::string error;
  check(ghostane::compute_coreml_source_fingerprint(model.string(), &first, &error),
        "fingerprint succeeds for a source directory");
  check(first.files.size() == 6, "fingerprint covers every regular source file (package + runtime + config)");
  check(first.sha256.size() == 64, "aggregate source fingerprint is a SHA-256 hex digest");
  bool files_match = true;
  for (const auto &file : first.files) {
    const fs::path path = model / file.path;
    if (!fs::is_regular_file(path) || file.bytes != fs::file_size(path) ||
        file.sha256 != ghostane::sha256_bytes(read_text(path))) {
      files_match = false;
    }
  }
  check(files_match, "every source file records its relative path, byte size and content SHA-256");

  ghostane::CoreMlSourceFingerprint second;
  error.clear();
  check(ghostane::compute_coreml_source_fingerprint(model.string(), &second, &error) &&
            second.sha256 == first.sha256 && second.files == first.files,
        "fingerprint is deterministic across repeated reads");
  ghostane::CoreMlSourceFingerprint copied;
  error.clear();
  check(ghostane::compute_coreml_source_fingerprint(copy.string(), &copied, &error) &&
            copied.sha256 == first.sha256,
        "fingerprint is path independent (same content in a temporary copy matches)");

  const ghostane::CoreMlCacheConfig config = config_for_test();
  const std::string base_key = ghostane::compute_coreml_cache_key(first, config);
  check(base_key.size() == 64, "cache key is a SHA-256 hex digest");
  check(ghostane::compute_coreml_cache_key(first, config) == base_key, "cache key is deterministic");
  check(ghostane::compute_coreml_cache_key(copied, config) == base_key, "same content yields the same key");

  const std::vector<std::string> source_paths = {
      "EmbeddingGemma2Text.mlpackage/Manifest.json",
      "EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel",
      "EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/weights/weight.bin",
      "embeddings.bf16", "tokenizer.json", "manifest.json"};
  for (const std::string &relative : source_paths) {
    const fs::path path = model / relative;
    const std::string original = read_text(path);
    write_text(path, original + "changed");
    ghostane::CoreMlSourceFingerprint changed;
    error.clear();
    const bool ok = ghostane::compute_coreml_source_fingerprint(model.string(), &changed, &error);
    check(ok && changed.sha256 != first.sha256 &&
              ghostane::compute_coreml_cache_key(changed, config) != base_key,
          "changing source file " + relative + " changes the fingerprint and cache key");
    write_text(path, original);
  }

  ghostane::CoreMlSourceFingerprint restored;
  error.clear();
  check(ghostane::compute_coreml_source_fingerprint(model.string(), &restored, &error) &&
            restored.sha256 == first.sha256,
        "restoring the source restores the original fingerprint");

  const std::vector<std::pair<std::string, ghostane::CoreMlCacheConfig>> variants = {
      {"model_name", [&] { auto c = config; c.model_name = "other-model"; return c; }()},
      {"function_name", [&] { auto c = config; c.function_name = "embed_128"; return c; }()},
      {"bucket_tokens", [&] { auto c = config; c.bucket_tokens = 128; return c; }()},
      {"compute_units", [&] { auto c = config; c.compute_units = "cpuOnly"; return c; }()},
      {"profile", [&] { auto c = config; c.profile = "w8a16"; return c; }()},
      {"os_version", [&] { auto c = config; c.os_version = "TestOS 2.0 (Build NEXT)"; return c; }()},
  };
  for (const auto &[name, variant] : variants) {
    check(ghostane::compute_coreml_cache_key(first, variant) != base_key,
          "cache key binds config field " + name);
  }

  fs::remove(model / "tokenizer.json");
  ghostane::CoreMlSourceFingerprint missing;
  error.clear();
  check(!ghostane::compute_coreml_source_fingerprint(model.string(), &missing, &error) && !error.empty(),
        "fingerprint fails cleanly when a source file is missing");
  ghostane::CoreMlSourceFingerprint absent;
  error.clear();
  check(!ghostane::compute_coreml_source_fingerprint((temp / "does-not-exist").string(), &absent, &error) &&
            !error.empty(),
        "fingerprint fails cleanly when the source directory is missing");
}

void test_manifest_scan_and_roundtrip(const fs::path &temp) {
  std::printf("\n[manifest and artifact inventory]\n");
  const ghostane::CoreMlCachePaths paths = ghostane::coreml_cache_paths("/cache/root", "abc123");
  check(paths.cache_dir == "/cache/root", "paths preserve cache dir");
  check(paths.root_dir == "/cache/root/coreml", "paths place entries under coreml/");
  check(paths.entry_dir == "/cache/root/coreml/abc123", "entry dir is content-addressed by cache key");
  check(paths.manifest_path == paths.entry_dir + "/manifest.json", "manifest path lives in the entry");
  check(paths.artifact_dir == paths.entry_dir + "/EmbeddingGemma2Text.mlmodelc",
        "compiled artifact path lives in the entry");

  const fs::path artifact = temp / "artifact";
  write_text(artifact / "model.mil", "mil-v1");
  write_text(artifact / "coremldata.bin", "coremldata-v1");
  write_text(artifact / "weights/weight.bin", "compiled-weights");
  write_text(artifact / "analytics/coremldata.bin", "analytics");
  std::vector<ghostane::CoreMlFileDigest> files;
  std::uint64_t total = 0;
  std::string error;
  check(ghostane::scan_coreml_artifact(artifact.string(), &files, &total, &error),
        "scan_coreml_artifact succeeds for a compiled directory");
  check(files.size() == 4, "scan lists all nested compiled files");
  bool sorted = true;
  for (std::size_t i = 1; i < files.size(); ++i) {
    if (!(files[i - 1].path < files[i].path)) sorted = false;
  }
  check(sorted, "artifact inventory is sorted by relative path");
  std::uint64_t sum = 0;
  for (const auto &file : files) sum += file.bytes;
  check(total == sum, "artifact byte total matches file inventory");
  check(!ghostane::scan_coreml_artifact((temp / "missing-artifact").string(), &files, &total, &error),
        "scan fails for a missing artifact directory");

  const fs::path model = temp / "model-for-manifest";
  populate_synthetic_model(model);
  ghostane::CoreMlSourceFingerprint source;
  check(ghostane::compute_coreml_source_fingerprint(model.string(), &source, &error),
        "source fingerprint for manifest fixture");
  const ghostane::CoreMlCacheConfig config = config_for_test();
  ghostane::CoreMlCacheManifest manifest;
  check(ghostane::build_coreml_cache_manifest(source, config, artifact.string(), &manifest, &error),
        "build_coreml_cache_manifest succeeds");
  check(manifest.format == ghostane::kCoreMlCacheFormat, "manifest records its format version");
  check(manifest.cache_key == ghostane::compute_coreml_cache_key(source, config),
        "manifest records the content-addressed cache key");
  check(!manifest.created_at.empty(), "manifest records creation time");
  check(manifest.artifact_files == files && manifest.artifact_bytes == total,
        "manifest records the compiled artifact inventory");
  check(manifest.config.profile == "fp16" && manifest.config.compute_units == "cpuAndNeuralEngine" &&
            manifest.config.bucket_tokens == 64,
        "manifest records profile, compute units and bucket");
  check(manifest.source.files == source.files && manifest.source.sha256 == source.sha256,
        "manifest records every source file hash");

  const std::string json_text = ghostane::coreml_manifest_to_json(manifest).dump(2);
  ghostane::CoreMlCacheManifest roundtrip;
  error.clear();
  bool parsed = false;
  try {
    parsed = ghostane::coreml_manifest_from_json(ghostane::Json::parse(json_text), &roundtrip, &error);
  } catch (const ghostane::JsonError &exception) {
    error = exception.what();
  }
  check(parsed, "manifest JSON parses back");
  check(parsed && roundtrip.format == manifest.format && roundtrip.cache_key == manifest.cache_key &&
            roundtrip.created_at == manifest.created_at && roundtrip.source.sha256 == manifest.source.sha256 &&
            roundtrip.source.files == manifest.source.files && roundtrip.config.model_name == config.model_name &&
            roundtrip.config.function_name == config.function_name &&
            roundtrip.config.bucket_tokens == config.bucket_tokens &&
            roundtrip.config.compute_units == config.compute_units && roundtrip.config.profile == config.profile &&
            roundtrip.config.os_version == config.os_version &&
            roundtrip.artifact_directory == manifest.artifact_directory &&
            roundtrip.artifact_files == manifest.artifact_files &&
            roundtrip.artifact_bytes == manifest.artifact_bytes,
        "manifest roundtrip preserves all metadata");

  error.clear();
  check(!ghostane::coreml_manifest_from_json(ghostane::Json("not-an-object"), &roundtrip, &error) && !error.empty(),
        "manifest parser rejects non-object documents");
  ghostane::Json malformed = ghostane::Json::parse(json_text);
  malformed.set("format", ghostane::Json(7));
  error.clear();
  check(!ghostane::coreml_manifest_from_json(malformed, &roundtrip, &error) && !error.empty(),
        "manifest parser rejects a wrong-typed field");
}

bool validate_is(const ghostane::CoreMlCachePaths &paths, const ghostane::CoreMlSourceFingerprint &source,
                 const ghostane::CoreMlCacheConfig &config, ghostane::CoreMlCacheValidation expected,
                 const std::string &reason_needle, const std::string &what) {
  std::string reason;
  const ghostane::CoreMlCacheValidation actual = ghostane::validate_coreml_cache_entry(paths, source, config, &reason);
  const bool ok = actual == expected && (reason_needle.empty() || contains(reason, reason_needle));
  check(ok, what + (ok ? "" : " (reason: " + reason + ")"));
  return ok;
}

void test_validation_publish_and_rebuild(const fs::path &temp) {
  std::printf("\n[validation, atomic publish and corruption handling]\n");
  const fs::path model = temp / "validation-model";
  populate_synthetic_model(model);
  ghostane::CoreMlSourceFingerprint source;
  std::string error;
  check(ghostane::compute_coreml_source_fingerprint(model.string(), &source, &error), "fixture fingerprint");
  const ghostane::CoreMlCacheConfig config = config_for_test();
  const std::string key = ghostane::compute_coreml_cache_key(source, config);
  const ghostane::CoreMlCachePaths paths = ghostane::coreml_cache_paths((temp / "cache-root").string(), key);

  validate_is(paths, source, config, ghostane::CoreMlCacheValidation::kMiss, "manifest", "cold entry is a miss");

  std::string staging;
  check(ghostane::prepare_coreml_staging_path(paths, &staging, &error),
        "prepare_coreml_staging_path creates the entry directory");
  check(staging.find(paths.entry_dir) == 0 && fs::is_directory(paths.entry_dir),
        "staging path is isolated inside the content-addressed entry");
  write_text(fs::path(staging) / "model.mil", "compiled-old-v1");
  write_text(fs::path(staging) / "coremldata.bin", "cdata-old-v1");
  write_text(fs::path(staging) / "weights/weight.bin", "weights-old-v1");
  ghostane::CoreMlCacheManifest manifest;
  error.clear();
  check(ghostane::build_coreml_cache_manifest(source, config, staging, &manifest, &error),
        "manifest built for staged artifact");
  check(ghostane::publish_coreml_cache_entry(paths, staging, manifest, &error),
        "publish_coreml_cache_entry atomically installs artifact and manifest");
  check(fs::is_directory(paths.artifact_dir) && fs::is_regular_file(paths.manifest_path),
        "published entry contains artifact and manifest");
  bool leftover = false;
  for (const auto &entry : fs::directory_iterator(paths.entry_dir)) {
    const std::string name = entry.path().filename().string();
    if (name.rfind(".", 0) == 0) leftover = true;
  }
  check(!leftover, "no staging or backup directories remain after publish");
  validate_is(paths, source, config, ghostane::CoreMlCacheValidation::kHit, "", "valid entry is a cache hit");

  const std::string valid_manifest = read_text(paths.manifest_path);

  // Missing manifest: partial/cold entry is a miss.
  fs::remove(paths.manifest_path);
  validate_is(paths, source, config, ghostane::CoreMlCacheValidation::kMiss, "manifest", "missing manifest is a miss");
  write_text(paths.manifest_path, valid_manifest);

  // Malformed manifest JSON is invalid, not a hit.
  write_text(paths.manifest_path, "{\"format\": ");
  validate_is(paths, source, config, ghostane::CoreMlCacheValidation::kInvalid, "manifest",
              "truncated manifest JSON is invalid");
  write_text(paths.manifest_path, valid_manifest);

  // Metadata mismatches must never reuse the artifact.
  const std::vector<std::pair<std::string, std::string>> metadata_edits = {
      {"\"profile\": \"fp16\"", "\"profile\": \"w8a16\""},
      {"\"compute_units\": \"cpuAndNeuralEngine\"", "\"compute_units\": \"cpuOnly\""},
      {"\"bucket_tokens\": 64", "\"bucket_tokens\": 128"},
      {"\"function_name\": \"embed_64\"", "\"function_name\": \"embed_128\""},
      {"\"model_name\": \"embeddinggemma-2\"", "\"model_name\": \"other\""},
      {"\"os_version\": \"TestOS 1.0 (Build TEST)\"", "\"os_version\": \"TestOS 2.0\""},
  };
  for (const auto &[from, to] : metadata_edits) {
    std::string edited = valid_manifest;
    const std::size_t position = edited.find(from);
    bool edited_ok = position != std::string::npos;
    if (edited_ok) edited.replace(position, from.size(), to);
    write_text(paths.manifest_path, edited);
    validate_is(paths, source, config, ghostane::CoreMlCacheValidation::kInvalid, "manifest",
                "manifest config mismatch is invalid: " + to);
  }
  // Tampered cache key or source fingerprint.
  {
    std::string edited = valid_manifest;
    const std::string original_key = key;
    const std::size_t position = edited.find(original_key);
    bool edited_ok = position != std::string::npos;
    if (edited_ok) edited.replace(position, original_key.size(), std::string(64, '0'));
    write_text(paths.manifest_path, edited);
    validate_is(paths, source, config, ghostane::CoreMlCacheValidation::kInvalid, "manifest",
                "tampered cache key is invalid");
  }
  write_text(paths.manifest_path, valid_manifest);
  validate_is(paths, source, config, ghostane::CoreMlCacheValidation::kHit, "", "restored manifest is a hit again");

  // Corrupt artifact content, same-size overwrite.
  const fs::path model_mil = fs::path(paths.artifact_dir) / "model.mil";
  const std::string original_mil = read_text(model_mil);
  write_text(model_mil, "compiled-old-v2");
  validate_is(paths, source, config, ghostane::CoreMlCacheValidation::kInvalid, "manifest",
              "artifact content corruption is invalid");
  write_text(model_mil, original_mil);
  validate_is(paths, source, config, ghostane::CoreMlCacheValidation::kHit, "", "artifact restored is a hit");

  // Missing recorded artifact file.
  const fs::path weights = fs::path(paths.artifact_dir) / "weights/weight.bin";
  const std::string original_weights = read_text(weights);
  fs::remove(weights);
  validate_is(paths, source, config, ghostane::CoreMlCacheValidation::kInvalid, "manifest",
              "missing recorded artifact file is invalid");
  write_text(weights, original_weights);

  // Rebuild with a new artifact replaces the old entry safely and atomically.
  check(ghostane::prepare_coreml_staging_path(paths, &staging, &error), "second staging prepared");
  write_text(fs::path(staging) / "model.mil", "compiled-new-v1");
  write_text(fs::path(staging) / "coremldata.bin", "cdata-new-v1");
  write_text(fs::path(staging) / "weights/weight.bin", "weights-new-v1");
  ghostane::CoreMlCacheManifest new_manifest;
  error.clear();
  check(ghostane::build_coreml_cache_manifest(source, config, staging, &new_manifest, &error),
        "manifest built for replacement artifact");
  check(ghostane::publish_coreml_cache_entry(paths, staging, new_manifest, &error),
        "replacement publish succeeds");
  validate_is(paths, source, config, ghostane::CoreMlCacheValidation::kHit, "", "replaced entry validates");
  check(read_text(model_mil) == "compiled-new-v1" &&
            read_text(fs::path(paths.artifact_dir) / "weights/weight.bin") == "weights-new-v1",
        "replacement artifact is installed");
  bool old_gone = true;
  for (const auto &entry : fs::directory_iterator(paths.entry_dir)) {
    const std::string name = entry.path().filename().string();
    if (name.rfind(".", 0) == 0) old_gone = false;
  }
  check(old_gone, "replacement leaves no backup directories behind");

  // Unwritable/blocked cache path returns a clear diagnostic instead of crashing.
  const fs::path blocking_file = temp / "cache-path-is-a-file";
  write_text(blocking_file, "not a directory");
  const ghostane::CoreMlCachePaths blocked = ghostane::coreml_cache_paths(blocking_file.string(), key);
  std::string blocked_staging;
  error.clear();
  check(!ghostane::prepare_coreml_staging_path(blocked, &blocked_staging, &error) && !error.empty() &&
            contains(error, "cache") && contains(error, blocking_file.filename().string()),
        "cache path under a regular file fails with a clear cache diagnostic");
  const fs::path read_only = temp / "read-only-cache";
  fs::create_directories(read_only);
  fs::permissions(read_only, fs::perms::owner_read | fs::perms::owner_exec, fs::perm_options::replace);
  const ghostane::CoreMlCachePaths ro_paths = ghostane::coreml_cache_paths(read_only.string(), key);
  error.clear();
  const bool ro_prepared = ghostane::prepare_coreml_staging_path(ro_paths, &blocked_staging, &error);
  fs::permissions(read_only, fs::perms::owner_all, fs::perm_options::replace);
  check(!ro_prepared && !error.empty() && contains(error, "cache"),
        "unwritable cache directory fails with a clear cache diagnostic");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const fs::path temp = make_temp_dir("ghostane-gemma-cache-tests");
  test_cache_directory_resolution();
  test_source_fingerprint_and_key(temp);
  test_manifest_scan_and_roundtrip(temp);
  test_validation_publish_and_rebuild(temp);
  std::error_code ec;
  fs::remove_all(temp, ec);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
