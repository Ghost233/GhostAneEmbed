#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "audio_decode.h"
#include "gemma_audio_converter.h"

int main(int argc, char **argv) {
  if (argc >= 3 && std::string(argv[1]) == "convert") {
    if (argc < 5) {
      std::fprintf(stderr, "usage: gemma_audio_tests convert <official-model-dir> <out-parent-dir> <bucket-tokens>\n");
      return 2;
    }
    ghostane::GemmaAudioConversionReport report;
    std::string error;
    const bool ok = ghostane::generate_gemma_audio_coreml_package(argv[2], argv[3], std::atoi(argv[4]), &report, &error);
    if (!ok) {
      std::fprintf(stderr, "conversion failed: %s\n", error.c_str());
      return 1;
    }
    std::printf("converted bucket=%d model_bytes=%llu weight_bytes=%llu ops=%zu blobs=%zu report=%s\n", report.bucket_tokens,
                static_cast<unsigned long long>(report.model_bytes), static_cast<unsigned long long>(report.weight_bytes),
                report.operation_count, report.weight_blob_count, report.report_path.c_str());
    return 0;
  }
  if (argc >= 4 && std::string(argv[1]) == "mel") {
    ghostane::DecodedAudio decoded;
    std::string error;
    if (!ghostane::decode_audio_source(argv[2], &decoded, &error)) {
      std::fprintf(stderr, "decode failed: %s\n", error.c_str());
      return 1;
    }
    std::vector<float> mel;
    int frames = 0;
    if (!ghostane::compute_gemma_mel_spectrogram(decoded.samples, &mel, &frames, &error)) {
      std::fprintf(stderr, "mel failed: %s\n", error.c_str());
      return 1;
    }
    FILE *out = std::fopen(argv[3], "wb");
    if (out == nullptr) return 1;
    std::fwrite(mel.data(), sizeof(float), mel.size(), out);
    std::fclose(out);
    std::printf("mel frames=%d values=%zu\n", frames, mel.size());
    return 0;
  }
  int failures = 0;
  auto check = [&](bool condition, const char *message) {
    if (!condition) {
      std::fprintf(stderr, "FAIL: %s\n", message);
      ++failures;
    }
  };
  std::string error;
  check(!ghostane::validate_audio_source_reference("http://example.com/a.wav", &error),
        "remote http audio URL must be rejected");
  check(error.find("never downloads") != std::string::npos, "remote rejection diagnostic");
  check(!ghostane::validate_audio_source_reference("https://example.com/a.wav", &error),
        "remote https audio URL must be rejected");
  check(!ghostane::validate_audio_source_reference("file:///tmp/a.wav", &error), "file URI scheme must be rejected");
  check(ghostane::validate_audio_source_reference("data:audio/wav;base64,UklGRg==", &error),
        "data audio URI must be accepted");
  check(!ghostane::validate_audio_source_reference("data:image/png;base64,AAAA", &error),
        "non-audio data URI must be rejected");
  if (argc >= 2) {
    const std::string audio_dir = argv[1];
    for (const char *name : {"tone440_0.8s.wav", "chirp_0.5s.wav", "tone1k_1.6s.wav", "speech.wav"}) {
      ghostane::DecodedAudio decoded;
      const bool ok = ghostane::decode_audio_source(audio_dir + "/" + name, &decoded, &error);
      if (!ok) {
        std::fprintf(stderr, "FAIL: decode %s: %s\n", name, error.c_str());
        ++failures;
        continue;
      }
      ghostane::GemmaAudioFeatures features;
      if (!ghostane::compute_gemma_audio_features(decoded, 512, &features, &error)) {
        std::fprintf(stderr, "FAIL: features %s: %s\n", name, error.c_str());
        ++failures;
        continue;
      }
      bool finite = true;
      for (float v : features.input_features) finite = finite && std::isfinite(v);
      check(finite && features.real_frames > 0 && features.valid_tokens > 0 && features.valid_tokens <= 512,
            "audio features finite and bounded");
      std::printf("audio %s samples=%zu frames=%d valid_tokens=%d\n", name, decoded.samples.size(), features.real_frames,
                  features.valid_tokens);
    }
  }
  if (failures == 0) std::printf("gemma_audio_tests: PASS\n");
  return failures == 0 ? 0 : 1;
}
