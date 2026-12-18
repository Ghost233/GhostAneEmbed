// Unit tests for T41 WeMM audio grouping, native prompt template, position
// construction and log-mel feature framing. No model weights or ANE required;
// real tower/projector and service checks live in wemm_audio_blackbox_tests.

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "wemm_audio.h"
#include "wemm_tokenizer.h"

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
std::string repeat(const std::string &s, int n) {
  std::string out; for (int i = 0; i < n; ++i) out += s; return out;
}

void test_audio_groups() {
  std::printf("\n[standalone audio grouping]\n");
  struct Case { int samples, chunks; std::vector<int> tokens; std::vector<double> ts; };
  const Case cases[] = {
      {12800, 1, {150}, {0.0}},                       // 0.8 s short audio -> padded single group
      {80000, 1, {150}, {0.0}},                       // exactly 5.0 s boundary stays one group
      {83200, 1, {25, 125}, {0.0, 5.0}},              // 5.2 s crosses boundary at 5.0 s
      {163200, 1, {25, 25, 100}, {0.0, 5.0, 10.0}},   // 10.2 s crosses at 5.0/10.0 s
      {480000, 1, {25, 25, 25, 25, 25, 25}, {0.0, 5.0, 10.0, 15.0, 20.0, 25.0}},  // 30 s one chunk
      {483200, 2, {25, 25, 25, 25, 25, 25, 150}, {0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0}},  // 30.2 s two chunks
      {5760000, 12, {25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25}, {}},
  };
  for (const Case &c : cases) {
    ghostane::WemmAudioGroups g; std::string error;
    const bool ok = ghostane::wemm_build_audio_groups(c.samples, c.chunks, &g, &error);
    const std::string label = std::to_string(c.samples) + " samples / " + std::to_string(c.chunks) + " chunks";
    check(ok, label + " groups succeed: " + error);
    if (!ok) continue;
    bool tokens_ok = g.group_tokens == c.tokens;
    bool ts_ok = g.timestamps.size() == (c.ts.size() ? c.ts.size() : 72);
    if (!c.ts.empty()) {
      for (std::size_t i = 0; i < ts_ok && i < c.ts.size(); ++i) ts_ok = ts_ok && g.timestamps[i] == c.ts[i];
    } else {
      for (std::size_t i = 0; i < g.timestamps.size(); ++i) ts_ok = ts_ok && g.timestamps[i] == 5.0 * static_cast<double>(i);
    }
    check(tokens_ok && ts_ok && g.audio_tokens == c.chunks * 150 && g.chunks == c.chunks && g.sample_count == c.samples,
          label + " -> audio_tokens=" + std::to_string(g.audio_tokens) + " groups=" + std::to_string(g.group_tokens.size()));
  }
  ghostane::WemmAudioGroups g; std::string error;
  check(!ghostane::wemm_build_audio_groups(12800, 0, &g, &error), "zero chunks rejected");
  check(!ghostane::wemm_build_audio_groups(0, 1, &g, &error), "zero samples rejected");
  check(!ghostane::wemm_build_audio_groups(-1, 1, &g, &error), "negative samples rejected");
  check(!ghostane::wemm_build_audio_groups(5760001, 13, &g, &error) && contains(error, "360"), "more than 360 seconds rejected");
}

void test_prompt_template() {
  std::printf("\n[native <|audio|> prompt template]\n");
  std::string before, after, error;
  check(ghostane::wemm_split_canonical_audio_prompt("<|audio|>", &before, &after, &error) && before.empty() && after.empty(),
        "audio-only canonical placeholder splits into empty text sides");
  check(ghostane::wemm_split_canonical_audio_prompt("before the tone <|audio|> after the tone", &before, &after, &error) &&
            before == "before the tone " && after == " after the tone", "explicit middle placeholder keeps position");
  check(!ghostane::wemm_split_canonical_audio_prompt("no placeholder", &before, &after, &error) && contains(error, "0"), "missing placeholder rejected");
  check(!ghostane::wemm_split_canonical_audio_prompt("<|audio|> and <|audio|>", &before, &after, &error) && contains(error, "multiple"), "multiple placeholders rejected");

  ghostane::WemmAudioGroups g52, g08;
  check(ghostane::wemm_build_audio_groups(83200, 1, &g52, &error) && ghostane::wemm_build_audio_groups(12800, 1, &g08, &error), "groups for template cases");
  const std::string pad = "<|audio_pad|>";
  check(ghostane::wemm_audio_prompt_block(g52) ==
            "<|audio_start|><0.0 seconds>" + repeat(pad, 25) + "<5.0 seconds>" + repeat(pad, 125) + "<|audio_end|>",
        "5.2 s prompt block has timestamp 0.0/5.0 and 25/125 pads");
  std::string rendered = ghostane::wemm_render_audio_prompt("left side ", " right side", g52);
  const std::string expected = "\n<|im_start|>user\nleft side<|audio_start|><0.0 seconds>" + repeat(pad, 25) +
                               "<5.0 seconds>" + repeat(pad, 125) + "<|audio_end|>right side<|im_end|>\n";
  check(rendered == expected, "rendered 5.2 s joint prompt matches official full template string");
  const std::string only = ghostane::wemm_render_audio_prompt("", "", g08);
  check(only == "\n<|im_start|>user\n<|audio_start|><0.0 seconds>" + repeat(pad, 150) + "<|audio_end|><|im_end|>\n",
        "audio-only render has one 0.0 s timestamp and 150 pads");
  const std::string spaced = ghostane::wemm_render_audio_prompt("  leading  ", "  trailing \t", g08);
  check(spaced == "\n<|im_start|>user\nleading<|audio_start|><0.0 seconds>" + repeat(pad, 150) + "<|audio_end|>trailing<|im_end|>\n",
        "text around the audio block is Python-stripped");
}

void test_positions() {
  std::printf("\n[audio 3-D MRoPE positions]\n");
  ghostane::WemmAudioGroups g;
  std::string error;
  check(ghostane::wemm_build_audio_groups(83200, 1, &g, &error), "groups for positions");
  std::vector<int> ids = {248045, 846, 198, 100, 248070, 27, 15, 13, 15, 6283, 29};
  for (int i = 0; i < 25; ++i) ids.push_back(248076);
  ids.push_back(27); ids.push_back(20); for (int t : {13, 15, 6283, 29}) ids.push_back(t);
  for (int i = 0; i < 125; ++i) ids.push_back(248076);
  ids.push_back(248071); ids.push_back(248046); ids.push_back(248077);
  std::vector<int> pt, ph, pw;
  const bool ok = ghostane::wemm_build_audio_position_ids(ids, 150, &pt, &ph, &pw, &error);
  bool sequential = ok && pt.size() == ids.size() && ph.size() == ids.size() && pw.size() == ids.size();
  for (std::size_t i = 0; sequential && i < ids.size(); ++i) {
    sequential = pt[i] == static_cast<int>(i) && ph[i] == static_cast<int>(i) && pw[i] == static_cast<int>(i);
  }
  check(sequential, "audio tokens use sequential 0..L-1 positions on T/H/W like official get_rope_index");
  check(!ghostane::wemm_build_audio_position_ids(ids, 149, &pt, &ph, &pw, &error) && contains(error, "audio_pad"), "audio_pad count mismatch rejected");
  std::vector<int> no_start = ids; no_start[4] = 100;
  check(!ghostane::wemm_build_audio_position_ids(no_start, 150, &pt, &ph, &pw, &error) && contains(error, "audio_start"), "missing audio_start rejected");
  std::vector<int> extra = ids; extra[3] = 248070;  // second audio_start before the real block
  check(!ghostane::wemm_build_audio_position_ids(extra, 150, &pt, &ph, &pw, &error) && contains(error, "multiple"), "multiple audio_start rejected");
  std::vector<int> trailing = ids; trailing.pop_back();
  check(!ghostane::wemm_build_audio_position_ids(trailing, 150, &pt, &ph, &pw, &error), "template without trailing <embedding> rejected");
}

void test_whisper_features() {
  std::printf("\n[whisper log-mel feature framing]\n");
  ghostane::DecodedAudio zero;
  zero.samples.assign(3200, 0.0f);  // 0.2 s -> padded to 1 s then 30 s chunk
  ghostane::WemmAudioFeatures f;
  std::string error;
  const bool ok = ghostane::prepare_wemm_audio_features(zero, &f, &error);
  check(ok, "silent 0.2 s audio features succeed: " + error);
  check(ok && f.chunks == 1 && f.audio_tokens == 150 && f.sample_count == 3200 &&
            f.input_features.size() == static_cast<std::size_t>(80) * 3000,
        "features are [1,80,3000] and 150 audio tokens");
  bool all_floor = ok;
  for (float v : f.input_features) all_floor = all_floor && std::isfinite(v) && v == -1.5f;
  check(all_floor, "silent input gives the log10(1e-10) floor scaled to (x+4)/4 = -1.5");

  ghostane::DecodedAudio too_long;
  too_long.samples.assign(static_cast<std::size_t>(ghostane::kWemmAudioMaxSeconds) * 16000 + 1, 0.0f);
  check(!ghostane::prepare_wemm_audio_features(too_long, &f, &error) && contains(error, "360"), "audio longer than 360 s rejected");
  ghostane::DecodedAudio bad;
  bad.samples = {0.0f, NAN, 0.0f};
  check(!ghostane::prepare_wemm_audio_features(bad, &f, &error) && contains(error, "finite"), "non-finite samples rejected");
  ghostane::DecodedAudio empty;
  check(!ghostane::prepare_wemm_audio_features(empty, &f, &error), "empty audio rejected");

  ghostane::DecodedAudio chunked;
  chunked.samples.assign(483200, 0.0f);  // 30.2 s -> two 30 s feature chunks
  check(ghostane::prepare_wemm_audio_features(chunked, &f, &error) && f.chunks == 2 &&
            f.audio_tokens == 300 && f.input_features.size() == static_cast<std::size_t>(2) * 80 * 3000,
        "30.2 s audio produces two chunks / 300 tokens");
  bool second_floor = f.input_features.size() == static_cast<std::size_t>(2) * 80 * 3000;
  for (std::size_t i = static_cast<std::size_t>(80) * 3000; second_floor && i < f.input_features.size(); ++i) second_floor = f.input_features[i] == -1.5f;
  check(second_floor, "mostly-zero second chunk reflects the floor");
}

}  // namespace

int main() {
  test_audio_groups();
  test_prompt_template();
  test_positions();
  test_whisper_features();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
