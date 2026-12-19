// Pure unit tests for T54c1 EmbeddingGemma 2 GGUF paired media import:
// companion vision/audio package resolution (explicit media dir, single tower,
// both towers, auto-discovery beside a GGUF file), package identity validation
// and mismatch/corruption rejection. No Core ML compile or model inference.

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <unistd.h>

#include "gemma_audio.h"
#include "gemma_gguf_converter.h"
#include "gemma_gguf_media.h"
#include "gemma_vision.h"
#include "json_dom.h"
#include "model_metadata.h"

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

void write_bytes(const fs::path &path, const std::string &bytes) {
  std::error_code ec;
  fs::create_directories(path.parent_path(), ec);
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  if (!out) {
    std::fprintf(stderr, "cannot write %s\n", path.c_str());
    std::exit(2);
  }
}

const char *kManifest = "{\"fileFormatVersion\":\"1.0.0\",\"rootModelIdentifier\":\"fixture\"}\n";

void make_vision_package(const fs::path &package, const std::string &markers = "vision_140 vision_280") {
  write_bytes(package / "Manifest.json", kManifest);
  write_bytes(package / "Data/com.apple.CoreML/model.mlmodel", "fake-mlprogram " + markers + "\n");
  write_bytes(package / "Data/com.apple.CoreML/weights/weight.bin", "vision-weight-bytes\n");
}

void make_audio_package(const fs::path &package, const std::string &markers = "audio_512 audio_tokens") {
  write_bytes(package / "Manifest.json", kManifest);
  write_bytes(package / "Data/com.apple.CoreML/model.mlmodel", "fake-mlprogram " + markers + "\n");
  write_bytes(package / "Data/com.apple.CoreML/weights/weight.bin", "audio-weight-bytes\n");
}

void make_position_table(const fs::path &path) {
  std::error_code ec;
  fs::create_directories(path.parent_path(), ec);
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.seekp(static_cast<std::streamoff>(ghostane::kGemmaVisionPositionTableBytes - 1));
  out.put('\0');
}

void make_gguf_file(const fs::path &path) {
  write_bytes(path, "GGUF fixture placeholder: resolver only checks regular-file model source\n");
}

void test_gguf_explicit_media_directory(const fs::path &temp) {
  std::printf("\n[GGUF paired media explicit --mmproj directory]\n");
  const fs::path media = temp / "media-both";
  make_vision_package(media / "EmbeddingGemma2Vision.mlpackage");
  make_position_table(media / "position_embeddings.f16");
  make_audio_package(media / "EmbeddingGemma2Audio.mlpackage");
  const fs::path gguf = temp / "text" / "model-BF16.gguf";
  make_gguf_file(gguf);

  ghostane::GemmaVisionOptions vision_options;
  vision_options.model_dir = gguf.string();
  vision_options.mmproj = media.string();
  vision_options.cache_dir = (temp / "cache").string();
  ghostane::GemmaVisionResources vision;
  std::string error;
  check(ghostane::resolve_gemma_vision_resources(vision_options, &vision, &error) && vision.available &&
            vision.source == "explicit" &&
            vision.package_path == (media / "EmbeddingGemma2Vision.mlpackage").string() &&
            vision.position_embeddings_path == (media / "position_embeddings.f16").string(),
        "GGUF text pack + media dir resolves explicit vision tower with package and position table: " + error);

  ghostane::GemmaAudioOptions audio_options;
  audio_options.model_dir = gguf.string();
  audio_options.mmproj = media.string();
  audio_options.cache_dir = (temp / "cache").string();
  ghostane::GemmaAudioResources audio;
  error.clear();
  check(ghostane::resolve_gemma_audio_resources(audio_options, &audio, &error) && audio.available &&
            audio.source == "explicit" &&
            audio.package_path == (media / "EmbeddingGemma2Audio.mlpackage").string(),
        "GGUF text pack + same media dir resolves explicit audio tower alongside vision: " + error);
}

void test_gguf_single_tower_mmproj(const fs::path &temp) {
  std::printf("\n[GGUF single-tower --mmproj]\n");
  const fs::path gguf = temp / "single" / "model-Q8_0.gguf";
  make_gguf_file(gguf);

  const fs::path vision_only = temp / "media-vision-only";
  make_vision_package(vision_only / "EmbeddingGemma2Vision.mlpackage");
  make_position_table(vision_only / "position_embeddings.f16");
  ghostane::GemmaVisionOptions vision_options;
  vision_options.model_dir = gguf.string();
  vision_options.mmproj = vision_only.string();
  vision_options.cache_dir = (temp / "cache").string();
  ghostane::GemmaVisionResources vision;
  std::string error;
  check(ghostane::resolve_gemma_vision_resources(vision_options, &vision, &error) && vision.available &&
            vision.source == "explicit",
        "vision-only --mmproj resolves vision explicitly");
  ghostane::GemmaAudioOptions audio_options;
  audio_options.model_dir = gguf.string();
  audio_options.mmproj = vision_only.string();
  audio_options.cache_dir = (temp / "cache").string();
  ghostane::GemmaAudioResources audio;
  error.clear();
  check(ghostane::resolve_gemma_audio_resources(audio_options, &audio, &error) && !audio.available &&
            !audio.needs_conversion,
        "vision-only --mmproj leaves audio honestly unavailable (no false audio modality)");

  const fs::path audio_only = temp / "media-audio-only";
  make_audio_package(audio_only / "EmbeddingGemma2Audio.mlpackage");
  audio_options.mmproj = audio_only.string();
  error.clear();
  check(ghostane::resolve_gemma_audio_resources(audio_options, &audio, &error) && audio.available &&
            audio.source == "explicit",
        "audio-only --mmproj resolves audio explicitly");
  vision_options.mmproj = audio_only.string();
  error.clear();
  ghostane::GemmaVisionResources no_vision;
  check(ghostane::resolve_gemma_vision_resources(vision_options, &no_vision, &error) && !no_vision.available &&
            no_vision.source == "unavailable",
        "audio-only --mmproj is not misread as a vision package error; vision stays unavailable: " + error);
}

void test_gguf_auto_discovery_beside_file(const fs::path &temp) {
  std::printf("\n[GGUF companion media auto-discovery beside the GGUF file]\n");
  const fs::path dir = temp / "pack";
  const fs::path gguf = dir / "embeddinggemma-2-BF16.gguf";
  make_gguf_file(gguf);
  make_vision_package(dir / "EmbeddingGemma2Vision.mlpackage");
  make_position_table(dir / "position_embeddings.f16");
  make_audio_package(dir / "EmbeddingGemma2Audio.mlpackage");

  ghostane::GemmaVisionOptions vision_options;
  vision_options.model_dir = gguf.string();
  vision_options.cache_dir = (temp / "cache").string();
  ghostane::GemmaVisionResources vision;
  std::string error;
  check(ghostane::resolve_gemma_vision_resources(vision_options, &vision, &error) && vision.available &&
            vision.source == "auto" &&
            vision.package_path == (dir / "EmbeddingGemma2Vision.mlpackage").string() &&
            vision.position_embeddings_path == (dir / "position_embeddings.f16").string(),
        "GGUF file auto-discovers sibling vision package and position table: " + error);
  ghostane::GemmaAudioOptions audio_options;
  audio_options.model_dir = gguf.string();
  audio_options.cache_dir = (temp / "cache").string();
  ghostane::GemmaAudioResources audio;
  error.clear();
  check(ghostane::resolve_gemma_audio_resources(audio_options, &audio, &error) && audio.available &&
            audio.source == "auto" && audio.package_path == (dir / "EmbeddingGemma2Audio.mlpackage").string(),
        "GGUF file auto-discovers sibling audio package: " + error);

  const fs::path bare = temp / "bare" / "embeddinggemma-2-Q8_0.gguf";
  make_gguf_file(bare);
  vision_options.model_dir = bare.string();
  audio_options.model_dir = bare.string();
  error.clear();
  ghostane::GemmaVisionResources no_vision;
  ghostane::GemmaAudioResources no_audio;
  check(ghostane::resolve_gemma_vision_resources(vision_options, &no_vision, &error) && !no_vision.available &&
            no_vision.source == "unavailable",
        "GGUF pack without companion vision resources resolves unavailable without error: " + error);
  error.clear();
  check(ghostane::resolve_gemma_audio_resources(audio_options, &no_audio, &error) && !no_audio.available &&
            no_audio.source == "unavailable",
        "GGUF pack without companion audio resources resolves unavailable without error: " + error);
}

void test_mismatched_and_corrupt_packages(const fs::path &temp) {
  std::printf("\n[companion media mismatch and corruption diagnostics]\n");
  const fs::path gguf = temp / "bad" / "model.gguf";
  make_gguf_file(gguf);

  // A directory named as the vision package that actually carries audio
  // functions (wrong tower) must be rejected explicitly.
  const fs::path swapped = temp / "swapped-vision";
  make_vision_package(swapped / "EmbeddingGemma2Vision.mlpackage", "audio_512 audio_tokens");
  make_position_table(swapped / "position_embeddings.f16");
  ghostane::GemmaVisionOptions vision_options;
  vision_options.model_dir = gguf.string();
  vision_options.mmproj = swapped.string();
  vision_options.cache_dir = (temp / "cache").string();
  ghostane::GemmaVisionResources vision;
  std::string error;
  check(!ghostane::resolve_gemma_vision_resources(vision_options, &vision, &error) &&
            (contains(error, "vision_140") || contains(error, "vision_280") || contains(error, "vision")),
        "explicit vision package without vision_140/vision_280 function markers is rejected: " + error);

  const fs::path swapped_audio = temp / "swapped-audio";
  make_audio_package(swapped_audio / "EmbeddingGemma2Audio.mlpackage", "vision_140 vision_280");
  ghostane::GemmaAudioOptions audio_options;
  audio_options.model_dir = gguf.string();
  audio_options.mmproj = swapped_audio.string();
  audio_options.cache_dir = (temp / "cache").string();
  ghostane::GemmaAudioResources audio;
  error.clear();
  check(!ghostane::resolve_gemma_audio_resources(audio_options, &audio, &error) && contains(error, "audio_512"),
        "explicit audio package without audio_512 function marker is rejected naming audio_512: " + error);

  const fs::path corrupt = temp / "corrupt-vision";
  make_vision_package(corrupt / "EmbeddingGemma2Vision.mlpackage");
  write_bytes(corrupt / "EmbeddingGemma2Vision.mlpackage/Manifest.json", "not-json");
  make_position_table(corrupt / "position_embeddings.f16");
  vision_options.mmproj = corrupt.string();
  error.clear();
  check(!ghostane::resolve_gemma_vision_resources(vision_options, &vision, &error) && contains(error, "Manifest"),
        "explicit vision package with corrupt Manifest.json is rejected with a Manifest diagnostic: " + error);

  const fs::path missing_position = temp / "missing-position";
  make_vision_package(missing_position / "EmbeddingGemma2Vision.mlpackage");
  vision_options.mmproj = missing_position.string();
  error.clear();
  check(!ghostane::resolve_gemma_vision_resources(vision_options, &vision, &error) &&
            contains(error, "position_embeddings.f16"),
        "explicit vision package missing position_embeddings.f16 is rejected explicitly: " + error);

  const fs::path missing_path = temp / "does-not-exist";
  vision_options.mmproj = missing_path.string();
  error.clear();
  check(!ghostane::resolve_gemma_vision_resources(vision_options, &vision, &error) && contains(error, "mmproj"),
        "explicit non-existent --mmproj is rejected naming --mmproj: " + error);

  // Auto-discovered corrupt companion packages must not be advertised as
  // available; they stay honestly unavailable with the reason in detail.
  const fs::path autobad = temp / "autobad";
  const fs::path autogguf = autobad / "model.gguf";
  make_gguf_file(autogguf);
  make_vision_package(autobad / "EmbeddingGemma2Vision.mlpackage", "audio_512");
  make_position_table(autobad / "position_embeddings.f16");
  make_audio_package(autobad / "EmbeddingGemma2Audio.mlpackage", "vision_280");
  vision_options.model_dir = autogguf.string();
  vision_options.mmproj.clear();
  audio_options.model_dir = autogguf.string();
  audio_options.mmproj.clear();
  error.clear();
  ghostane::GemmaVisionResources auto_vision;
  ghostane::GemmaAudioResources auto_audio;
  check(ghostane::resolve_gemma_vision_resources(vision_options, &auto_vision, &error) && !auto_vision.available &&
            contains(auto_vision.detail, "vision"),
        "auto-discovered mismatched vision package is honestly unavailable with diagnostic: " + auto_vision.detail);
  error.clear();
  check(ghostane::resolve_gemma_audio_resources(audio_options, &auto_audio, &error) && !auto_audio.available &&
            contains(auto_audio.detail, "audio_512"),
        "auto-discovered mismatched audio package is honestly unavailable naming audio_512: " + auto_audio.detail);
}


void test_companion_weight_sources_and_signature_isolation(const fs::path &temp) {
  std::printf("\n[companion media weight source inventory and signature isolation]\n");
  const fs::path media = temp / "weight-sources";
  const fs::path vision_pkg = media / "EmbeddingGemma2Vision.mlpackage";
  const fs::path audio_pkg = media / "EmbeddingGemma2Audio.mlpackage";
  make_vision_package(vision_pkg);
  make_position_table(media / "position_embeddings.f16");
  make_audio_package(audio_pkg);

  ghostane::GemmaVisionOptions vision_options;
  vision_options.model_dir = (media / "model.gguf").string();
  make_gguf_file(media / "model.gguf");
  vision_options.mmproj = media.string();
  vision_options.cache_dir = (temp / "cache").string();
  ghostane::GemmaAudioOptions audio_options;
  audio_options.model_dir = vision_options.model_dir;
  audio_options.mmproj = media.string();
  audio_options.cache_dir = (temp / "cache").string();
  ghostane::GemmaVisionResources vision;
  ghostane::GemmaAudioResources audio;
  std::string error;
  check(ghostane::resolve_gemma_vision_resources(vision_options, &vision, &error) && vision.available,
        "fixture vision resources available: " + error);
  check(ghostane::resolve_gemma_audio_resources(audio_options, &audio, &error) && audio.available,
        "fixture audio resources available: " + error);

  std::vector<std::pair<std::string, std::string>> components = {{"EmbeddingGemma2Text.mlpackage/Manifest.json", "text"}};
  check(ghostane::gemma_companion_media_weight_sources(vision, audio, &components, &error),
        "both-tower companion media weight sources computed: " + error);
  check(components.size() == 8, "text component + 4 vision files + 3 audio files = 8 weight source components");
  bool has_vision_manifest = false, has_vision_position = false, has_audio_weight = false;
  for (const auto &entry : components) {
    if (entry.first == "media/vision/EmbeddingGemma2Vision.mlpackage/Manifest.json") has_vision_manifest = true;
    if (entry.first == "media/vision/position_embeddings.f16") has_vision_position = true;
    if (entry.first == "media/audio/EmbeddingGemma2Audio.mlpackage/Data/com.apple.CoreML/weights/weight.bin") {
      has_audio_weight = true;
    }
  }
  check(has_vision_manifest && has_vision_position && has_audio_weight,
        "media components use canonical modality-prefixed relative labels (no absolute paths)");
  const std::string both_aggregate = ghostane::compute_weight_source_sha256(components);

  // Single-tower change: vision weight bytes change -> vision hashes change,
  // audio hashes stay identical, aggregate signature preimage changes.
  write_bytes(vision_pkg / "Data/com.apple.CoreML/weights/weight.bin", "vision-weight-bytes-CHANGED\n");
  std::vector<std::pair<std::string, std::string>> vision_changed = {{"EmbeddingGemma2Text.mlpackage/Manifest.json", "text"}};
  check(ghostane::gemma_companion_media_weight_sources(vision, audio, &vision_changed, &error),
        "vision-only change recomputes companion media weight sources: " + error);
  bool vision_changed_only = true, audio_unchanged = true;
  for (const auto &entry : components) {
    std::string other;
    for (const auto &candidate : vision_changed) {
      if (candidate.first == entry.first) { other = candidate.second; break; }
    }
    if (entry.first.rfind("media/vision/", 0) == 0) {
      const bool is_changed_weight =
          entry.first == "media/vision/EmbeddingGemma2Vision.mlpackage/Data/com.apple.CoreML/weights/weight.bin";
      if (is_changed_weight ? other == entry.second : other != entry.second) vision_changed_only = false;
    } else if (entry.first.rfind("media/audio/", 0) == 0) {
      if (other != entry.second) audio_unchanged = false;
    }
  }
  check(vision_changed_only && audio_unchanged, "changing vision tower bytes changes only vision source digests; audio digests unchanged");
  check(ghostane::compute_weight_source_sha256(vision_changed) != both_aggregate,
        "single-tower vision change changes the aggregate weight source signature");

  // Single-tower change: audio weight bytes change -> audio hashes change,
  // vision hashes stay identical, aggregate signature changes again.
  write_bytes(audio_pkg / "Data/com.apple.CoreML/weights/weight.bin", "audio-weight-bytes-CHANGED\n");
  std::vector<std::pair<std::string, std::string>> audio_changed = {{"EmbeddingGemma2Text.mlpackage/Manifest.json", "text"}};
  check(ghostane::gemma_companion_media_weight_sources(vision, audio, &audio_changed, &error),
        "audio-only change recomputes companion media weight sources: " + error);
  bool audio_changed_only = true, vision_unchanged = true;
  for (const auto &entry : vision_changed) {
    std::string other;
    for (const auto &candidate : audio_changed) {
      if (candidate.first == entry.first) { other = candidate.second; break; }
    }
    if (entry.first.rfind("media/audio/", 0) == 0) {
      const bool is_changed_weight =
          entry.first == "media/audio/EmbeddingGemma2Audio.mlpackage/Data/com.apple.CoreML/weights/weight.bin";
      if (is_changed_weight ? other == entry.second : other != entry.second) audio_changed_only = false;
    } else if (entry.first.rfind("media/vision/", 0) == 0) {
      if (other != entry.second) vision_unchanged = false;
    }
  }
  check(audio_changed_only && vision_unchanged, "changing audio tower bytes changes only audio source digests; vision digests unchanged");
  check(ghostane::compute_weight_source_sha256(audio_changed) != ghostane::compute_weight_source_sha256(vision_changed) &&
            ghostane::compute_weight_source_sha256(audio_changed) != both_aggregate,
        "audio-only change produces a distinct aggregate weight source signature");

  ghostane::ModelMetadata base;
  base.weight_source_files = components;
  base.weight_source_sha256 = ghostane::compute_weight_source_sha256(components);
  ghostane::ModelMetadata vision_sig = base;
  vision_sig.weight_source_files = vision_changed;
  vision_sig.weight_source_sha256 = ghostane::compute_weight_source_sha256(vision_changed);
  ghostane::ModelMetadata audio_sig = base;
  audio_sig.weight_source_files = audio_changed;
  audio_sig.weight_source_sha256 = ghostane::compute_weight_source_sha256(audio_changed);
  check(ghostane::compute_index_signature(base, 768) != ghostane::compute_index_signature(vision_sig, 768) &&
            ghostane::compute_index_signature(base, 768) != ghostane::compute_index_signature(audio_sig, 768) &&
            ghostane::compute_index_signature(vision_sig, 768) != ghostane::compute_index_signature(audio_sig, 768),
        "IndexSignature for the pair differs when either single tower changes (768d and every MRL dimension)");
  check(ghostane::compute_index_signature(vision_sig, 128) != ghostane::compute_index_signature(base, 128) &&
            ghostane::compute_index_signature(audio_sig, 256) != ghostane::compute_index_signature(base, 256),
        "MRL dimension signatures also change with a single tower change");

  // Vision-only pair (audio unavailable) carries only vision components.
  ghostane::GemmaAudioResources no_audio;
  std::vector<std::pair<std::string, std::string>> vision_only_components;
  check(ghostane::gemma_companion_media_weight_sources(vision, no_audio, &vision_only_components, &error) &&
            vision_only_components.size() == 4,
        "vision-only media pair records exactly the 4 vision source files");

  // Text-only (no media towers) adds nothing: existing GGUF text signatures stay unchanged.
  ghostane::GemmaVisionResources no_vision;
  std::vector<std::pair<std::string, std::string>> text_only_components;
  check(ghostane::gemma_companion_media_weight_sources(no_vision, no_audio, &text_only_components, &error) &&
            text_only_components.empty(),
        "text-only GGUF pair appends no media components (legacy signatures unchanged)");

  // Unreadable/missing tower path fails explicitly rather than silently dropping a component.
  ghostane::GemmaVisionResources broken_vision = vision;
  broken_vision.package_path = (temp / "missing-package").string();
  std::vector<std::pair<std::string, std::string>> ignored;
  error.clear();
  check(!ghostane::gemma_companion_media_weight_sources(broken_vision, no_audio, &ignored, &error) &&
            !error.empty(),
        "missing vision package path is an explicit error while collecting media weight sources: " + error);
}

void test_gguf_media_text_bucket_cache_keys(const fs::path &temp) {
  std::printf("\n[GGUF multimodal text bucket content-addressed key isolation]\n");
  ghostane::CoreMlSourceFingerprint source;
  source.sha256 = "fingerprint-bf16";
  source.files.push_back({"embeddinggemma-2-BF16.gguf", 111, "digest-bf16"});
  const std::string key = ghostane::gemma_gguf_media_text_bucket_cache_key(
      source, "bf16-gguf", ghostane::kGemmaGgufMediaTextBucketFunction,
      ghostane::kGemmaGgufMediaTextBucketTokens, ghostane::kGemmaGgufMediaTextBucketSlots);
  check(key.size() == 64, "GGUF media text bucket key is a 64-char SHA-256 hex");
  check(key == ghostane::gemma_gguf_media_text_bucket_cache_key(
                   source, "bf16-gguf", ghostane::kGemmaGgufMediaTextBucketFunction,
                   ghostane::kGemmaGgufMediaTextBucketTokens, ghostane::kGemmaGgufMediaTextBucketSlots),
        "GGUF media text bucket key is deterministic for identical inputs");
  check(ghostane::gemma_gguf_media_text_bucket_dir("/cache", key) == "/cache/gguf_text512/" + key,
        "GGUF media text bucket directory is isolated under gguf_text512/<key>");
  check(key != ghostane::gemma_gguf_media_text_bucket_cache_key(
                   source, "q8_0-gguf", ghostane::kGemmaGgufMediaTextBucketFunction,
                   ghostane::kGemmaGgufMediaTextBucketTokens, ghostane::kGemmaGgufMediaTextBucketSlots),
        "different GGUF source dtype selects a different media text bucket key");
  ghostane::CoreMlSourceFingerprint other_source = source;
  other_source.sha256 = "fingerprint-q4";
  check(key != ghostane::gemma_gguf_media_text_bucket_cache_key(
                   other_source, "bf16-gguf", ghostane::kGemmaGgufMediaTextBucketFunction,
                   ghostane::kGemmaGgufMediaTextBucketTokens, ghostane::kGemmaGgufMediaTextBucketSlots),
        "different GGUF content fingerprint selects a different media text bucket key");
  check(key != ghostane::gemma_gguf_media_text_bucket_cache_key(
                   source, "bf16-gguf", "embed_1024",
                   ghostane::kGemmaGgufMediaTextBucketTokens, ghostane::kGemmaGgufMediaTextBucketSlots),
        "different text bucket function selects a different media text bucket key");
  check(key != ghostane::gemma_gguf_media_text_bucket_cache_key(
                   source, "bf16-gguf", ghostane::kGemmaGgufMediaTextBucketFunction,
                   1024, ghostane::kGemmaGgufMediaTextBucketSlots),
        "different text bucket token capacity selects a different media text bucket key");
  check(key != ghostane::gemma_gguf_media_text_bucket_cache_key(
                   source, "bf16-gguf", ghostane::kGemmaGgufMediaTextBucketFunction,
                   ghostane::kGemmaGgufMediaTextBucketTokens, 8),
        "different multimodal slot layout selects a different media text bucket key");
}


void test_gguf_text_bucket_generation_contract(const fs::path &temp) {
  std::printf("\n[GGUF multimodal text bucket package generation contract]\n");
  std::string error;
  ghostane::GemmaPackageReport report;
  check(!ghostane::generate_gemma_gguf_text_bucket_package(
            (temp / "missing.gguf").string(), (temp / "out").string(), 512, 16, "embed_512",
            ghostane::kGemmaGgufMediaTextBucketPackageName, nullptr, &report, &error) &&
            (contains(error, "GGUF") || contains(error, "cannot open") || contains(error, "No such file")),
        "missing GGUF source is rejected explicitly by text bucket generator: " + error);
  error.clear();
  check(!ghostane::generate_gemma_gguf_text_bucket_package(
            (temp / "missing.gguf").string(), (temp / "out").string(), 0, 16, "embed_512",
            ghostane::kGemmaGgufMediaTextBucketPackageName, nullptr, &report, &error) &&
            contains(error, "invalid"),
        "invalid GGUF text bucket parameters are rejected: " + error);
}

}  // namespace

int main() {
  const fs::path temp = make_temp_dir("ghostane-t54c1-unit");
  test_gguf_explicit_media_directory(temp);
  test_gguf_single_tower_mmproj(temp);
  test_gguf_auto_discovery_beside_file(temp);
  test_mismatched_and_corrupt_packages(temp);
  test_companion_weight_sources_and_signature_isolation(temp);
  test_gguf_media_text_bucket_cache_keys(temp);
  test_gguf_text_bucket_generation_contract(temp);
  std::error_code ec;
  fs::remove_all(temp, ec);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
