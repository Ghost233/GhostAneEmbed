// Pure C++ unit tests for T43b WeMM image/audio/text interleaving planning,
// native prompt rendering, mixed audio blocks and interleaved 3-D MRoPE
// positions. No model files, no ANE.
#include <cstdio>
#include <string>
#include <vector>

#include "wemm_interleave.h"

namespace {
int g_checks = 0, g_failures = 0;
void check(bool ok, const std::string &what) {
  ++g_checks;
  if (ok) std::printf("ok   %s\n", what.c_str());
  else { ++g_failures; std::printf("FAIL %s\n", what.c_str()); }
}
bool contains(const std::string &text, const std::string &needle) {
  return text.find(needle) != std::string::npos;
}
std::string pads(const char *token, int n) {
  std::string out;
  for (int i = 0; i < n; ++i) out += token;
  return out;
}
using ghostane::WemmInterleaveMedia;
using ghostane::WemmInterleaveMediaKind;
using ghostane::WemmInterleaveToken;
using ghostane::WemmInterleaveTokenKind;

void test_parse_and_render() {
  std::printf("\n[canonical placeholder parsing and native rendering]\n");
  const std::string canonical = "  A <|image|> B <|audio|> C <|image|> D  ";
  const std::vector<WemmInterleaveMedia> media = {
      {WemmInterleaveMediaKind::kImage, "square.png"},
      {WemmInterleaveMediaKind::kAudio, "tone.wav"},
      {WemmInterleaveMediaKind::kImage, "wide.jpg"},
  };
  std::vector<WemmInterleaveToken> tokens;
  std::string error;
  check(ghostane::wemm_parse_interleaved_prompt(canonical, media, &tokens, &error),
        "ordered image/audio/image canonical prompt parses: " + error);
  check(tokens.size() == 7 && tokens[0].kind == WemmInterleaveTokenKind::kText &&
            tokens[0].text == "  A " && tokens[1].kind == WemmInterleaveTokenKind::kImage &&
            tokens[1].media_index == 0 && tokens[2].kind == WemmInterleaveTokenKind::kText &&
            tokens[2].text == " B " && tokens[3].kind == WemmInterleaveTokenKind::kAudio &&
            tokens[3].media_index == 1 && tokens[4].text == " C " &&
            tokens[5].kind == WemmInterleaveTokenKind::kImage && tokens[5].media_index == 2 &&
            tokens[6].text == " D  ",
        "parser preserves exact sequence order and raw text segments around placeholders");
  const std::string mixed_audio = ghostane::wemm_audio_mixed_prompt_block(3);
  check(mixed_audio == "<|audio_start|><|audio_pad|><|audio_pad|><|audio_pad|><|audio_end|>",
        "mixed image+audio block has no timestamps and exact <|audio_pad|> count");
  std::string rendered;
  const bool ok = ghostane::wemm_render_interleaved_prompt(
      tokens, {2, 3}, {"<|audio_start|>" + pads("<|audio_pad|>", 4) + "<|audio_end|>"}, &rendered, &error);
  const std::string expected =
      std::string("\n<|im_start|>user\n") +
      "A<|vision_start|>" + pads("<|image_pad|>", 2) + "<|vision_end|>" +
      "B<|audio_start|>" + pads("<|audio_pad|>", 4) + "<|audio_end|>" +
      "C<|vision_start|>" + pads("<|image_pad|>", 3) + "<|vision_end|>" +
      "D<|im_end|>\n";
  check(ok && rendered == expected, "render strips each text segment and expands image/audio blocks in order");

  // Swapped media positions produce swapped native block order.
  const std::vector<WemmInterleaveMedia> swapped = {
      {WemmInterleaveMediaKind::kAudio, "tone.wav"},
      {WemmInterleaveMediaKind::kImage, "square.png"},
  };
  tokens.clear();
  check(ghostane::wemm_parse_interleaved_prompt("x <|audio|> y <|image|> z", swapped, &tokens, &error) &&
            tokens.size() == 5 && tokens[1].kind == WemmInterleaveTokenKind::kAudio &&
            tokens[3].kind == WemmInterleaveTokenKind::kImage,
        "swapped image/audio positions parse in the new placeholder order");
  rendered.clear();
  check(ghostane::wemm_render_interleaved_prompt(
            tokens, {1}, {"<|audio_start|><|audio_pad|><|audio_end|>"}, &rendered, &error) &&
            rendered == "\n<|im_start|>user\nx<|audio_start|><|audio_pad|><|audio_end|>y<|vision_start|><|image_pad|><|vision_end|>z<|im_end|>\n",
        "swapped prompt renders audio block before image block");

  // Empty surrounding text and consecutive markers.
  tokens.clear();
  check(ghostane::wemm_parse_interleaved_prompt("<|image|><|audio|>", media, &tokens, &error) == false &&
            contains(error, "fewer") && contains(error, "image") && contains(error, "audio"),
        "missing placeholders for ordered media are rejected with counts");
  const std::vector<WemmInterleaveMedia> pair = {
      {WemmInterleaveMediaKind::kImage, "a"}, {WemmInterleaveMediaKind::kAudio, "b"}};
  tokens.clear();
  check(ghostane::wemm_parse_interleaved_prompt("<|image|><|audio|>", pair, &tokens, &error) &&
            tokens.size() == 2 && tokens[0].kind == WemmInterleaveTokenKind::kImage &&
            tokens[1].kind == WemmInterleaveTokenKind::kAudio,
        "adjacent markers without text parse into adjacent media tokens");
  rendered.clear();
  check(ghostane::wemm_render_interleaved_prompt(
            tokens, {1}, {"<|audio_start|><|audio_pad|><|audio_end|>"}, &rendered, &error) &&
            rendered == "\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|><|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n",
        "adjacent media blocks render with no spurious text");

  tokens.clear();
  check(!ghostane::wemm_parse_interleaved_prompt("a <|audio|> b <|image|>", pair, &tokens, &error) &&
            contains(error, "order") && contains(error, "audio"),
        "placeholder order that disagrees with ordered media is rejected");
  check(!ghostane::wemm_parse_interleaved_prompt("a <|image|>", pair, &tokens, &error) &&
            contains(error, "fewer"), "unreferenced trailing media are rejected");
  check(!ghostane::wemm_parse_interleaved_prompt("<|image|> <|audio|> <|image|>", pair, &tokens, &error) &&
            contains(error, "more"), "extra placeholders beyond ordered media are rejected");

  tokens.clear();
  check(ghostane::wemm_parse_interleaved_prompt("<|image|> <|audio|>", pair, &tokens, &error), "pair parses");
  check(!ghostane::wemm_render_interleaved_prompt(tokens, {}, {"<|audio_start|><|audio_end|>"}, &rendered, &error) &&
            contains(error, "image"), "render rejects fewer prepared images than placeholders");
  check(!ghostane::wemm_render_interleaved_prompt(tokens, {1}, {}, &rendered, &error) &&
            contains(error, "audio"), "render rejects fewer prepared audio blocks than placeholders");
  check(!ghostane::wemm_render_interleaved_prompt(tokens, {1, 2}, {"<|audio_start|><|audio_end|>"}, &rendered, &error) &&
            contains(error, "image"), "render rejects extra prepared images");
}

void test_positions() {
  std::printf("\n[interleaved 3-D MRoPE positions with sequential audio]\n");
  const int VS = 248053, IP = 248056, VE = 248054, AS = 248070, AP = 248076, AE = 248071, EMB = 248077;
  auto image_block = [&](int n) {
    std::vector<int> out = {VS};
    out.insert(out.end(), static_cast<std::size_t>(n), IP);
    out.push_back(VE);
    return out;
  };
  std::vector<int> ids = {1, 2};
  { auto b = image_block(4); ids.insert(ids.end(), b.begin(), b.end()); }
  ids.push_back(3);
  ids.push_back(AS); ids.push_back(AP); ids.push_back(AP); ids.push_back(AE);
  ids.push_back(4);
  { auto b = image_block(9); ids.insert(ids.end(), b.begin(), b.end()); }
  ids.push_back(5); ids.push_back(EMB);
  std::vector<int> t, h, w; std::string error;
  const bool ok = ghostane::wemm_build_interleaved_position_ids(ids, {{1, 4, 4}, {1, 6, 6}}, &t, &h, &w, &error);
  check(ok && t.size() == ids.size() && h.size() == ids.size() && w.size() == ids.size(),
        "two images with interleaved audio block build positions: " + error);
  // Prefix tokens 0..2 are 0,1,2; first 2x2 grid starts at 3 on every axis.
  bool first_ok = ok && t[0] == 0 && h[0] == 0 && w[0] == 0 && t[1] == 1 && h[1] == 1 && w[1] == 1 &&
                  t[2] == 2 && h[2] == 2 && w[2] == 2;
  const int hi1[] = {3, 3, 4, 4};
  const int wi1[] = {3, 4, 3, 4};
  for (int k = 0; first_ok && k < 4; ++k) {
    const int idx = 3 + k;
    first_ok = t[idx] == 3 && h[idx] == hi1[k] && w[idx] == wi1[k];
  }
  check(first_ok, "first image block occupies T=3 with H/W 3..4 (2x2 merged grid)");
  // Between images indices 7..14: vision_end, text, audio_start, 2 pads, audio_end, text, vision_start.
  bool audio_ok = ok;
  for (int idx = 7; idx <= 14; ++idx) {
    const int expected = 5 + (idx - 7);
    audio_ok = audio_ok && t[idx] == expected && h[idx] == expected && w[idx] == expected;
  }
  check(audio_ok, "vision_end, audio markers/pads and following text advance 1-D sequentially on T/H/W");
  // Second image 3x3 grid starts at 13; temporal offset 0.
  bool second_ok = ok;
  for (int idx = 0; second_ok && idx < 9; ++idx) {
    const int row = idx / 3, col = idx % 3;
    second_ok = t[15 + idx] == 13 && h[15 + idx] == 13 + row && w[15 + idx] == 13 + col;
  }
  check(second_ok, "second image block gets its own 3x3 MRoPE grid at base 13");
  check(ok && t[24] == 16 && h[24] == 16 && w[24] == 16 && t[25] == 17 && h[25] == 17 && w[25] == 17 &&
            t[26] == 18 && h[26] == 18 && w[26] == 18,
        "trailing vision_end, text and <embedding> resume from max(grid)+1 sequentially");

  // Single image positions match the existing T40 single-image contract.
  std::vector<int> single = {1, VS, IP, IP, IP, IP, VE, 2, EMB};
  t.clear(); h.clear(); w.clear(); error.clear();
  check(ghostane::wemm_build_interleaved_position_ids(single, {{1, 4, 4}}, &t, &h, &w, &error) &&
            t[0] == 0 && t[1] == 1 && t[2] == 2 && h[2] == 2 && w[2] == 2 &&
            t[3] == 2 && h[3] == 2 && w[3] == 3 && t[4] == 2 && h[4] == 3 && w[4] == 2 &&
            t[5] == 2 && h[5] == 3 && w[5] == 3 && t[6] == 4 && t[7] == 5 && t[8] == 6,
        "single-image grid prefix/grid/tail positions match official formula");

  // Rejections: grid/pad count mismatch, t!=1, odd grid, missing trailing embedding, video token.
  t.clear(); h.clear(); w.clear(); error.clear();
  check(!ghostane::wemm_build_interleaved_position_ids(ids, {{1, 4, 4}}, &t, &h, &w, &error) &&
            contains(error, "does not match"), "image_pad total mismatch against grids rejected");
  check(!ghostane::wemm_build_interleaved_position_ids(ids, {{1, 4, 4}, {2, 6, 6}}, &t, &h, &w, &error) &&
            contains(error, "grid_t=1"), "temporal grid_t != 1 rejected for still-image interleaving");
  check(!ghostane::wemm_build_interleaved_position_ids(ids, {{1, 4, 4}, {1, 5, 6}}, &t, &h, &w, &error) &&
            contains(error, "even"), "odd grid dimension rejected");
  std::vector<int> bad_tail = ids; bad_tail.back() = 5;
  check(!ghostane::wemm_build_interleaved_position_ids(bad_tail, {{1, 4, 4}, {1, 6, 6}}, &t, &h, &w, &error) &&
            contains(error, "<embedding>"), "sequence not ending in <embedding> rejected");
  std::vector<int> with_video = ids; with_video[3] = 248057;
  check(!ghostane::wemm_build_interleaved_position_ids(with_video, {{1, 4, 4}, {1, 6, 6}}, &t, &h, &w, &error) &&
            contains(error, "video"), "video pad token in image/audio interleaved positions rejected");
  std::vector<int> missing_start = ids; missing_start[2] = 99;
  check(!ghostane::wemm_build_interleaved_position_ids(missing_start, {{1, 4, 4}, {1, 6, 6}}, &t, &h, &w, &error) &&
            contains(error, "vision_start"), "image block without preceding vision_start rejected");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_parse_and_render();
  test_positions();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
