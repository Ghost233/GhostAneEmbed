// Offline regression for T52b Omni-5B media prompt templates and tokenization.
// Uses the native renderers + tokenizer against the external official PyTorch
// reference manifest; no weights, ANE, or service process are started.
//
// usage: wemm_media_tokenizer_tests <tokenizer.json> <reference_manifest.json>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "json_dom.h"
#include "wemm_audio.h"
#include "wemm_tokenizer.h"
#include "wemm_vision.h"

namespace {
int g_checks = 0;
int g_failures = 0;
void check(bool condition, const std::string &what) {
  ++g_checks;
  if (condition) std::printf("ok   %s\n", what.c_str());
  else { ++g_failures; std::printf("FAIL %s\n", what.c_str()); }
}
std::string read_text(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}
std::string join_ids(const std::vector<int> &ids) {
  std::string out;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (i) out += ",";
    out += std::to_string(ids[i]);
  }
  return out;
}

void check_image_case(const ghostane::WemmTokenizer &tokenizer, const ghostane::Json &entry,
                      const std::string &category) {
  const std::string id = entry.at("id").as_string();
  const std::string canonical = entry.at("canonical_text").as_string();
  const int image_tokens = static_cast<int>(entry.at("image_tokens").as_int());
  const std::vector<int> expected = entry.at("input_ids").as_int_vector();
  std::string before, after, error;
  const bool split = ghostane::wemm_split_canonical_image_prompt(canonical, &before, &after, &error);
  check(split, category + "/" + id + ": canonical image placeholder splits: " + error);
  if (!split) return;
  const std::string rendered = ghostane::wemm_render_image_prompt(before, after, image_tokens);
  std::vector<int> actual;
  const bool encoded = tokenizer.encode_rendered_prompt(rendered, &actual, &error);
  const bool equal = encoded && actual == expected;
  check(equal, category + "/" + id + ": native image template tokenizes to official input_ids (" +
                   std::to_string(actual.size()) + "/" + std::to_string(expected.size()) + ")");
  if (!equal) {
    std::printf("     expected: %s\n     actual:   %s\n", join_ids(expected).c_str(), join_ids(actual).c_str());
  }
}

void check_audio_case(const ghostane::WemmTokenizer &tokenizer, const ghostane::Json &entry,
                      double second_per_window, int tokens_per_chunk) {
  const std::string id = entry.at("id").as_string();
  const std::string canonical = entry.at("canonical_text").as_string();
  const int samples = static_cast<int>(entry.at("samples").as_int());
  const int chunks = static_cast<int>(entry.at("audio_chunks").as_int());
  const int audio_tokens = static_cast<int>(entry.at("audio_tokens").as_int());
  const std::vector<int> expected = entry.at("input_ids").as_int_vector();
  ghostane::WemmAudioGroups manifest_groups;
  manifest_groups.chunks = chunks;
  manifest_groups.audio_tokens = audio_tokens;
  manifest_groups.sample_count = samples;
  for (const auto &v : entry.at("audio_group_tokens").as_array()) {
    manifest_groups.group_tokens.push_back(static_cast<int>(v.as_int()));
  }
  for (const auto &v : entry.at("audio_group_timestamps").as_array()) {
    manifest_groups.timestamps.push_back(v.as_number());
  }
  ghostane::WemmAudioGroups geometry_groups;
  std::string error;
  const bool grouped = ghostane::wemm_build_audio_groups(samples, chunks, second_per_window,
                                                        tokens_per_chunk, &geometry_groups, &error);
  check(grouped && geometry_groups.group_tokens == manifest_groups.group_tokens &&
            geometry_groups.timestamps == manifest_groups.timestamps &&
            geometry_groups.audio_tokens == audio_tokens && geometry_groups.chunks == chunks,
        "audio/" + id + ": engine grouping matches official groups/timestamps/tokens: " + error);
  std::string before, after, split_error;
  const bool split = ghostane::wemm_split_canonical_audio_prompt(canonical, &before, &after, &split_error);
  check(split, "audio/" + id + ": canonical audio placeholder splits: " + split_error);
  if (!split) return;
  const std::string block = ghostane::wemm_audio_prompt_block(manifest_groups);
  const std::string rendered = ghostane::wemm_render_audio_prompt(before, after, manifest_groups);
  check(rendered.find(block) != std::string::npos,
        "audio/" + id + ": rendered prompt embeds the native audio block");
  std::vector<int> actual;
  const bool encoded = tokenizer.encode_rendered_prompt(rendered, &actual, &error);
  const bool equal = encoded && actual == expected;
  check(equal, "audio/" + id + ": native audio template tokenizes to official input_ids (" +
                   std::to_string(actual.size()) + "/" + std::to_string(expected.size()) + ")");
  if (!equal) {
    std::printf("     expected: %s\n     actual:   %s\n", join_ids(expected).c_str(), join_ids(actual).c_str());
  }
}
}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc != 3) {
    std::fprintf(stderr, "usage: wemm_media_tokenizer_tests <tokenizer.json> <reference_manifest.json>\n");
    return 2;
  }
  if (!std::ifstream(argv[1]).good() || !std::ifstream(argv[2]).good()) {
    std::fprintf(stderr, "missing tokenizer or reference manifest: %s %s\n", argv[1], argv[2]);
    return 2;
  }
  ghostane::WemmTokenizer tokenizer = ghostane::WemmTokenizer::load(argv[1]);
  const ghostane::Json manifest = ghostane::Json::parse(read_text(argv[2]));
  for (const auto &entry : manifest.at("image_cases").as_array()) {
    check_image_case(tokenizer, entry, "image");
  }
  if (manifest.contains("raw_image_cases")) {
    for (const auto &entry : manifest.at("raw_image_cases").as_array()) {
      check_image_case(tokenizer, entry, "raw-image");
    }
  }
  const double second_per_window = manifest.at("audio_config").at("second_per_window").as_number();
  const int tokens_per_chunk = static_cast<int>(manifest.at("audio_tokens_per_chunk").as_int());
  for (const auto &entry : manifest.at("audio_cases").as_array()) {
    check_audio_case(tokenizer, entry, second_per_window, tokens_per_chunk);
  }
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
