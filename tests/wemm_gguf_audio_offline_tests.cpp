// T44b offline C++ acceptance for the WeMM audio GGUF resource paired with a
// WeMM GGUF language pack: no real ghost-ane-embed process, no ANE, no Python.
// Loads the read-only audio.gguf through WemmAudioTower::load_gguf and the
// language pack tokenizer from its GGUF metadata, then replays the T41 official
// PyTorch FP32 reference cases (Whisper features/groups/template/positions/
// audio_embeds) and checks the audio tower output cosine against the official
// reference (high-precision F16 source gate >= 0.999).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "audio_decode.h"
#include "gguf.h"
#include "json_dom.h"
#include "wemm_audio.h"
#include "wemm_gguf_audio.h"
#include "wemm_npz.h"
#include "wemm_tokenizer.h"

namespace fs = std::filesystem;

namespace {
int g_checks = 0;
int g_failures = 0;
void check(bool condition, const std::string &what) {
  ++g_checks;
  if (condition) std::printf("ok   %s\n", what.c_str());
  else { ++g_failures; std::printf("FAIL %s\n", what.c_str()); }
}
bool contains(const std::string &text, const std::string &needle) {
  return text.find(needle) != std::string::npos;
}
std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}
double cosine_rows(const float *a, const float *b, int rows, int cols) {
  double dot = 0, na = 0, nb = 0;
  for (int i = 0; i < rows * cols; ++i) {
    dot += double(a[i]) * b[i];
    na += double(a[i]) * a[i];
    nb += double(b[i]) * b[i];
  }
  if (na <= 0 || nb <= 0) return -2.0;
  return dot / std::sqrt(na * nb);
}
}  // namespace

int main(int argc, char **argv) {
  if (argc < 5) {
    std::fprintf(stderr,
                 "usage: %s <audio.gguf> <language.gguf> <reference-dir> <audio-dir>\n", argv[0]);
    return 2;
  }
  const std::string audio_gguf = argv[1];
  const std::string language_gguf = argv[2];
  const std::string ref_dir = argv[3];
  const std::string audio_dir = argv[4];
  std::error_code ec;
  if (!fs::is_regular_file(audio_gguf, ec) || !fs::is_regular_file(language_gguf, ec) ||
      !fs::is_regular_file(ref_dir + "/manifest.json", ec)) {
    std::printf("SKIP  T44b audio/language GGUF or T41 official reference not present\n");
    return 77;
  }

  std::printf("\n[T44b offline: GGUF audio tower + GGUF text-pack tokenizer vs official T41 reference]\n");
  std::string error;
  const auto language_meta = ghostane::gguf::read_metadata(language_gguf, &error);
  check(language_meta.has_value(), "language GGUF metadata read: " + error);
  if (!language_meta) return 1;
  ghostane::WemmTokenizer tokenizer;
  check(ghostane::WemmTokenizer::from_gguf_metadata(*language_meta, &tokenizer, &error),
        "native WeMM tokenizer built from language GGUF tokenizer.ggml.* metadata: " + error);
  check(tokenizer.token_text(ghostane::kWemmAudioStartTokenId) == "<|audio_start|>" &&
            tokenizer.token_text(ghostane::kWemmAudioTokenId) == "<|audio_pad|>" &&
            tokenizer.token_text(ghostane::kWemmAudioEndTokenId) == "<|audio_end|>",
        "language GGUF tokenizer maps audio markers 248070/248076/248071 to <|audio_start|>/<|audio_pad|>/<|audio_end|>");
  check(tokenizer.embedding_token_id() == 248077, "language GGUF tokenizer embedding marker id is 248077");

  const double load_start = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
  std::shared_ptr<const ghostane::WemmAudioTower> tower = ghostane::WemmAudioTower::load_gguf(audio_gguf, &error);
  const double load_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now().time_since_epoch()).count() - load_start;
  check(tower != nullptr && tower->load_info().available, "audio GGUF tower loaded read-only as CPU FP32: " + error);
  if (!tower) return 1;
  const ghostane::WemmAudioLoadInfo &li = tower->load_info();
  check(li.format == "gguf" && li.source_dtype == "f16-gguf" && li.architecture == "wemm_audio" &&
            li.protocol == "wemm_embedding_whisper30_qformer_v1" && li.profile == "cpu-fp32" &&
            li.compute_units == "cpu" && li.whisper_layers == 12 && li.qformer_layers == 2 &&
            li.hidden == 768 && li.out_hidden == 1024 && li.weight_tensors == 244 &&
            li.weight_bytes_fp32 == 431389696 && li.resource_bytes == 216005024,
        "honest audio GGUF provenance: format=gguf architecture=wemm_audio protocol=wemm_embedding_whisper30_qformer_v1 "
        "source_dtype=f16-gguf cpu-fp32 12+2 layers 244 tensors 431389696 FP32 bytes resource_bytes=216005024");
  check(li.weight_source == "read-only-f16-gguf-decoded-to-cpu-fp32" &&
            contains(li.detail, "wemm_audio") && contains(li.detail, "source_dtype=f16-gguf") &&
            li.config_sha256.size() == 64 &&
            li.source_config_sha256 == "5964df503a1b487f9e9c184d2e7805da029578095295616f8d29de05de366c93",
        "load info records GGUF weight source, config SHA-256 and upstream source_config_sha256; load_ms=" +
            std::to_string(load_ms));

  const ghostane::Json manifest = ghostane::Json::parse(read_file(ref_dir + "/manifest.json"));
  bool all_ok = true;
  double min_flat_cos = 1.0, min_token_cos = 1.0, max_max_abs = 0.0;
  for (const ghostane::Json &c : manifest.at("cases").as_array()) {
    const std::string id = c.at("id").as_string();
    const std::string audio_path = audio_dir + "/" + c.at("audio").as_string();
    const auto npz = ghostane::read_npz(ref_dir + "/" + c.at("vector_file").as_string());
    const auto &af_ref = npz.at("audio_features");
    const auto &ae_ref = npz.at("audio_embeds");
    const int chunks = c.at("audio_chunks").as_int();
    const int audio_tokens = c.at("audio_tokens").as_int();
    const int token_count = c.at("token_count").as_int();

    ghostane::DecodedAudio decoded;
    const bool decoded_ok = ghostane::decode_audio_source(audio_path, &decoded, &error);
    check(decoded_ok && static_cast<int>(decoded.samples.size()) == c.at("samples").as_int(),
          id + ": native AudioToolbox decode yields official " + std::to_string(c.at("samples").as_int()) + " samples");
    all_ok = all_ok && decoded_ok;
    if (!decoded_ok) continue;

    ghostane::WemmAudioFeatures features;
    const bool features_ok = ghostane::prepare_wemm_audio_features(decoded, &features, &error);
    check(features_ok && features.chunks == chunks && features.audio_tokens == audio_tokens &&
              features.input_features.size() == af_ref.values.size(),
          id + ": native Whisper log-mel features [chunks=" + std::to_string(chunks) + ",80,3000]");
    if (!features_ok) { all_ok = false; continue; }
    const double af_cos = cosine_rows(features.input_features.data(), af_ref.values.data(), 1,
                                      static_cast<int>(std::min(features.input_features.size(), af_ref.values.size())));
    check(af_cos >= 0.999999, id + ": audio_features vs official FP32 cosine=" + std::to_string(af_cos));
    all_ok = all_ok && af_cos >= 0.999999;

    ghostane::WemmAudioGroups groups;
    const bool groups_ok = ghostane::wemm_build_audio_groups(features.sample_count, features.chunks, &groups, &error);
    bool groups_match = groups_ok && groups.group_tokens.size() == c.at("audio_group_tokens").as_array().size() &&
                        groups.timestamps.size() == c.at("audio_group_timestamps").as_array().size();
    for (std::size_t i = 0; groups_match && i < groups.group_tokens.size(); ++i) {
      groups_match = groups.group_tokens[i] == c.at("audio_group_tokens").as_array()[i].as_int() &&
                     std::fabs(groups.timestamps[i] - c.at("audio_group_timestamps").as_array()[i].as_number()) < 1e-12;
    }
    check(groups_match, id + ": standalone audio grouping matches official processor (" +
                            std::to_string(groups.group_tokens.size()) + " groups, " +
                            std::to_string(groups.audio_tokens) + " pads)");
    all_ok = all_ok && groups_match;

    std::string before, after;
    bool ids_equal = ghostane::wemm_split_canonical_audio_prompt(c.at("canonical_text").as_string(), &before, &after, &error);
    std::vector<int> ids;
    if (ids_equal) {
      const std::string rendered = ghostane::wemm_render_audio_prompt(before, after, groups);
      ids_equal = tokenizer.encode_rendered_prompt(rendered, &ids, &error);
    }
    ids_equal = ids_equal && static_cast<int>(ids.size()) == token_count;
    for (std::size_t i = 0; ids_equal && i < ids.size(); ++i) {
      if (ids[i] != c.at("input_ids").as_array()[i].as_int()) ids_equal = false;
    }
    check(ids_equal && !ids.empty() && ids.back() == 248077,
          id + ": GGUF-tokenizer input_ids match official exactly (" + std::to_string(ids.size()) +
              " tokens, trailing <embedding>=248077)");
    if (!ids_equal) { all_ok = false; continue; }

    std::vector<int> pt, ph, pw;
    const bool positions_ok = ghostane::wemm_build_audio_position_ids(ids, audio_tokens, &pt, &ph, &pw, &error);
    bool pos_equal = positions_ok && static_cast<int>(pt.size()) == token_count &&
                     c.at("position_ids").as_array()[0].as_array().size() == static_cast<std::size_t>(token_count);
    for (std::size_t i = 0; pos_equal && i < pt.size(); ++i) {
      if (pt[i] != c.at("position_ids").as_array()[0].as_array()[i].as_int() ||
          ph[i] != c.at("position_ids").as_array()[1].as_array()[i].as_int() ||
          pw[i] != c.at("position_ids").as_array()[2].as_array()[i].as_int()) pos_equal = false;
    }
    check(pos_equal, id + ": 3-D MRoPE position ids match official [3,1,L]");
    all_ok = all_ok && pos_equal;

    std::vector<float> audio_embeds;
    ghostane::WemmAudioStats stats;
    const bool projected = tower->project(features, &audio_embeds, &stats, &error);
    const bool shape_ok = projected && audio_embeds.size() == ae_ref.values.size() && stats.chunks == chunks &&
                          stats.tokens == audio_tokens && stats.whisper_layers == 12 && stats.qformer_layers == 2;
    check(shape_ok, id + ": GGUF audio tower Whisper+Q-Former+audio_proj output shape matches official");
    if (!shape_ok) { all_ok = false; continue; }
    const double flat_cos = cosine_rows(audio_embeds.data(), ae_ref.values.data(), 1,
                                        static_cast<int>(audio_embeds.size()));
    double token_min = 1.0, max_abs = 0.0;
    for (int r = 0; r < audio_tokens; ++r) {
      token_min = std::min(token_min, cosine_rows(audio_embeds.data() + std::size_t(r) * 1024,
                                                  ae_ref.values.data() + std::size_t(r) * 1024, 1, 1024));
    }
    for (std::size_t i = 0; i < audio_embeds.size(); ++i) {
      max_abs = std::max(max_abs, std::fabs(double(audio_embeds[i]) - ae_ref.values[i]));
    }
    min_flat_cos = std::min(min_flat_cos, flat_cos);
    min_token_cos = std::min(min_token_cos, token_min);
    max_max_abs = std::max(max_max_abs, max_abs);
    const bool tower_ok = flat_cos >= 0.999 && token_min >= 0.999;
    check(tower_ok, id + ": audio_embeds vs official FP32 flat cosine=" + std::to_string(flat_cos) +
                        " token_min=" + std::to_string(token_min) + " max_abs=" + std::to_string(max_abs) +
                        " (gate >=0.999 high-precision F16 source)");
    all_ok = all_ok && tower_ok;
    std::printf("     %s: GGUF tower conv=%.3f whisper=%.3f qformer=%.3f proj=%.3f forward=%.3f ms\n",
                id.c_str(), stats.conv_ms, stats.whisper_ms, stats.qformer_ms, stats.project_ms, stats.forward_ms);
  }
  std::printf("\nT44b offline summary: min_flat_cos=%.9f min_token_cos=%.9f max_abs=%.9g tower_load_ms=%.3f\n",
              min_flat_cos, min_token_cos, max_max_abs, load_ms);
  std::printf("%d checks, %d failures\n", g_checks, g_failures);
  return (all_ok && g_failures == 0) ? 0 : 1;
}
