#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "audio_decode.h"
#include "json_dom.h"

namespace {
std::string read_text(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return {};
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}
std::vector<float> read_f32(const std::string &path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) return {};
  const std::streamsize bytes = in.tellg();
  in.seekg(0);
  std::vector<float> out(static_cast<std::size_t>(bytes / 4));
  if (!out.empty()) in.read(reinterpret_cast<char *>(out.data()), bytes);
  return out;
}
}  // namespace

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: gemma_audio_blackbox_tests <audio-dir> <reference-dir>\n");
    return 2;
  }
  const std::string audio_dir = argv[1];
  const std::string ref_dir = argv[2];
  std::string error;
  const std::string text = read_text(ref_dir + "/audio_manifest.json");
  if (text.empty()) {
    std::fprintf(stderr, "SKIP: missing external audio reference manifest\n");
    return 77;
  }
  const ghostane::Json doc = ghostane::Json::parse(text);
  const ghostane::Json &cases = doc.at("cases");
  int failures = 0;
  int checks = 0;
  for (const ghostane::Json &c : cases.as_array()) {
    const std::string id = c.at("id").as_string();
    const std::string file = c.at("audio_file").as_string();
    const int frames = c.at("mel_frames").as_int();
    ghostane::DecodedAudio decoded;
    if (!ghostane::decode_audio_source(audio_dir + "/" + file, &decoded, &error)) {
      std::fprintf(stderr, "FAIL %s decode: %s\n", id.c_str(), error.c_str());
      ++failures;
      continue;
    }
    std::vector<float> mel;
    int native_frames = 0;
    if (!ghostane::compute_gemma_mel_spectrogram(decoded.samples, &mel, &native_frames, &error)) {
      std::fprintf(stderr, "FAIL %s mel: %s\n", id.c_str(), error.c_str());
      ++failures;
      continue;
    }
    const std::vector<float> reference = read_f32(ref_dir + "/" + id + ".mel.f32");
    if (native_frames != frames || mel.size() != reference.size() || reference.empty()) {
      std::fprintf(stderr, "FAIL %s shape native=%d ref=%d sizes=%zu/%zu\n", id.c_str(), native_frames, frames,
                   mel.size(), reference.size());
      ++failures;
      continue;
    }
    double max_abs = 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    bool finite = true;
    for (std::size_t i = 0; i < mel.size(); ++i) {
      if (!std::isfinite(mel[i])) finite = false;
      const double d = std::fabs(static_cast<double>(mel[i]) - reference[i]);
      if (d > max_abs) max_abs = d;
      dot += static_cast<double>(mel[i]) * reference[i];
      na += static_cast<double>(mel[i]) * mel[i];
      nb += reference[i] * reference[i];
    }
    const double cosine = dot / std::sqrt(na * nb);
    ghostane::GemmaAudioFeatures features;
    const bool features_ok = ghostane::compute_gemma_audio_features(decoded, 512, &features, &error);
    const bool tokens_ok = features_ok && features.valid_tokens == c.at("audio_soft_tokens").as_int() &&
                           features.bucket_tokens == 512 && features.bucket_frames == 2048;
    const bool ok = finite && max_abs < 0.01 && cosine > 0.9999 && tokens_ok;
    std::printf("%s frames=%d max_abs=%.6f cosine=%.9f valid_tokens=%d/%d %s\n", id.c_str(), native_frames, max_abs,
                cosine, features.valid_tokens, c.at("audio_soft_tokens").as_int(), ok ? "PASS" : "FAIL");
    ++checks;
    if (!ok) ++failures;
  }
  std::printf("gemma_audio_blackbox: %d checks, %d failures\n", checks, failures);
  return failures == 0 && checks == 6 ? 0 : 1;
}
