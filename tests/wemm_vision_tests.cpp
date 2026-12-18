// Unit tests for T40 WeMM vision preprocessing, native image prompt template
// and 3-D MRoPE position construction. These tests do not load the model or
// run ANE; real tower/projector and service checks live in
// wemm_vision_blackbox_tests.

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>

#include "wemm_vision.h"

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

void test_smart_resize() {
  std::printf("\n[smart_resize]\n");
  struct Case { int w, h, ew, eh; };
  const Case cases[] = {
      {96, 96, 256, 256},       // small square below min_pixels upscaled
      {32, 32, 256, 256},
      {640, 240, 640, 256},     // wide landscape, h/32 = 7.5 -> banker's round 8
      {180, 480, 192, 480},     // portrait
      {333, 197, 352, 224},     // asymmetric odd dims, min-pixel ceil path
      {608, 144, 608, 128},     // 144/32 = 4.5 -> banker's round 4 (not 5)
      {8192, 8192, 2880, 2880}, // max_pixels downscale path
      {256, 256, 256, 256},     // exact min bound unchanged
  };
  for (const Case &c : cases) {
    int tw = 0, th = 0; std::string error;
    const bool ok = ghostane::wemm_vision_smart_resize(c.w, c.h, &tw, &th, &error);
    check(ok && tw == c.ew && th == c.eh,
          std::to_string(c.w) + "x" + std::to_string(c.h) + " -> " + std::to_string(tw) + "x" +
              std::to_string(th) + " (expected " + std::to_string(c.ew) + "x" + std::to_string(c.eh) + ")");
  }
  int tw = 0, th = 0; std::string error;
  check(!ghostane::wemm_vision_smart_resize(0, 32, &tw, &th, &error) && contains(error, "positive"),
        "zero dimension rejected");
  check(!ghostane::wemm_vision_smart_resize(201 * 32, 32, &tw, &th, &error) && contains(error, "aspect"),
        "aspect ratio > 200 rejected");
  check(ghostane::wemm_vision_smart_resize(200 * 32, 32, &tw, &th, &error),
        "aspect ratio == 200 accepted");
}

void test_patch_layout_and_normalization() {
  std::printf("\n[patchify and normalization]\n");
  ghostane::DecodedImage image;
  image.width = 256; image.height = 256;
  image.rgb.assign(static_cast<std::size_t>(256) * 256 * 3, 0);
  for (int y = 0; y < 256; ++y) {
    for (int x = 0; x < 256; ++x) {
      const std::size_t p = (static_cast<std::size_t>(y) * 256 + x) * 3;
      if (x < 128) { image.rgb[p] = 255; image.rgb[p + 1] = 0; image.rgb[p + 2] = 0; }
      else { image.rgb[p] = 0; image.rgb[p + 1] = 0; image.rgb[p + 2] = 255; }
    }
  }
  ghostane::WemmImagePreprocessInfo info; std::string error;
  const bool ok = ghostane::prepare_wemm_vision_inputs(image, &info, &error);
  check(ok, "prepare 256x256 RGB image succeeds: " + error);
  if (!ok) return;
  check(info.resized_width == 256 && info.resized_height == 256 && info.grid_h == 16 &&
            info.grid_w == 16 && info.grid_t == 1 && info.patches == 256 && info.merged_tokens == 64,
        "resized 256x256, grid 1x16x16, 256 patches, 64 merged tokens");
  check(info.pixel_values.size() == static_cast<std::size_t>(256) * 1536,
        "pixel_values has [256,1536] floats");
  if (info.pixel_values.size() != static_cast<std::size_t>(256) * 1536) return;
  auto row_value = [&](int token, int c, int t, int ph, int pw) {
    return info.pixel_values[static_cast<std::size_t>(token) * 1536 +
                             ((c * 2 + t) * 16 + ph) * 16 + pw];
  };
  bool norm_ok = true;
  for (int token : {0, 15, 16, 31, 32, 63, 64, 127, 255}) {
    // Token order is merged blocks row-major, then 2x2 intra-patch order.
    const int br = token / 64, bc = (token / 4) % 8, ic = token % 2;
    const int patch_col = bc * 2 + ic;
    const bool red = patch_col < 8;
    (void)br;
    if (red) {
      norm_ok = norm_ok && row_value(token, 0, 0, 0, 0) == 1.0f &&
                row_value(token, 1, 1, 15, 15) == -1.0f && row_value(token, 2, 0, 7, 8) == -1.0f;
    } else {
      norm_ok = norm_ok && row_value(token, 0, 0, 0, 0) == -1.0f &&
                row_value(token, 2, 1, 15, 15) == 1.0f && row_value(token, 1, 0, 7, 8) == -1.0f;
    }
  }
  check(norm_ok, "2x2 merged token ordering, temporal duplicate and (v-127.5)/127.5 normalization");
  const float first = row_value(0, 0, 0, 0, 0);
  const float last = row_value(0, 2, 1, 15, 15);
  check(first == row_value(0, 0, 1, 0, 0) && last == row_value(0, 2, 0, 15, 15),
        "temporal_patch_size=2 duplicates the single image frame across both temporal slots");
}

void test_native_image_prompt() {
  std::printf("\n[native WeMM image template]\n");
  std::string before, after, error;
  check(ghostane::wemm_split_canonical_image_prompt("left side <|image|> right side", &before, &after, &error) &&
            before == "left side " && after == " right side",
        "canonical <|image|> split keeps text on both sides");
  check(ghostane::wemm_split_canonical_image_prompt("\xE3\x80\x80hello\xE3\x80\x80<|image|>", &before, &after, &error),
        "unicode whitespace around placeholder accepted");
  const std::string rendered = ghostane::wemm_render_image_prompt(before, after, 4);
  check(rendered == "\n<|im_start|>user\nhello<|vision_start|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|vision_end|><|im_end|>\n",
        "native template: python-stripped text + vision_start/image_pad*N/vision_end + im_end");
  check(ghostane::wemm_split_canonical_image_prompt("<|image|>", &before, &after, &error) &&
            ghostane::wemm_render_image_prompt(before, after, 2) ==
                "\n<|im_start|>user\n<|vision_start|><|image_pad|><|image_pad|><|vision_end|><|im_end|>\n",
        "image-only prompt has no text between user newline and vision_start");
  check(ghostane::wemm_split_canonical_image_prompt("hello <|image|>", &before, &after, &error) &&
            ghostane::wemm_render_image_prompt(before, after, 1) ==
                "\n<|im_start|>user\nhello<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n",
        "text-then-image keeps text before vision_start");
  check(!ghostane::wemm_split_canonical_image_prompt("no placeholder", &before, &after, &error) &&
            contains(error, "exactly one"),
        "missing placeholder rejected");
  check(!ghostane::wemm_split_canonical_image_prompt("<|image|> and <|image|>", &before, &after, &error) &&
            contains(error, "exactly one"),
        "multiple placeholders rejected");
  check(!ghostane::wemm_render_image_prompt("a", "b", 0).empty() &&
            ghostane::wemm_render_image_prompt("a", "b", 0).find("<|image_pad|>") == std::string::npos,
        "zero image tokens produces no image_pad placeholder");
}

void test_image_positions() {
  std::printf("\n[3-D MRoPE image positions]\n");
  std::vector<int> ids = {248045, 846, 248053};
  for (int i = 0; i < 64; ++i) ids.push_back(248056);
  ids.push_back(248054); ids.push_back(14556); ids.push_back(248046); ids.push_back(248077);
  std::vector<int> pt, ph, pw; std::string error;
  const bool ok = ghostane::wemm_build_image_position_ids(ids, 1, 16, 16, &pt, &ph, &pw, &error);
  check(ok && pt.size() == ids.size() && ph.size() == ids.size() && pw.size() == ids.size(),
        "position arrays built for L=" + std::to_string(ids.size()) + ": " + error);
  if (!ok || pt.size() != ids.size()) return;
  check(pt[0] == 0 && pt[1] == 1 && pt[2] == 2, "prefix text positions 0,1,2");
  check(pt[3] == 3 && pt[66] == 3, "all image tokens have temporal position = first image token index (3)");
  check(ph[3] == 3 && ph[10] == 3 && ph[11] == 4 && ph[18] == 4 && ph[19] == 5 && ph[66] == 10,
        "image height positions increase per merged row from prefix len (3..10)");
  check(pw[3] == 3 && pw[4] == 4 && pw[10] == 10 && pw[11] == 3 && pw[66] == 10,
        "image width positions cycle per merged column (3..10)");
  check(pt[67] == 11 && ph[67] == 11 && pw[67] == 11 && pt[69] == 13 && pt[70] == 14,
        "suffix text positions start at prefix_len + max(llm_h,llm_w)=11");
  std::vector<int> bad = {1, 2, 3, 4};
  check(!ghostane::wemm_build_image_position_ids(bad, 1, 16, 16, &pt, &ph, &pw, &error) &&
            contains(error, "vision_start"),
        "missing vision_start rejected");
  std::vector<int> bad2 = {248053, 248056, 248054};
  check(!ghostane::wemm_build_image_position_ids(bad2, 1, 16, 16, &pt, &ph, &pw, &error),
        "image pad count inconsistent with grid rejected");
}

}  // namespace

int main() {
  test_smart_resize();
  test_patch_layout_and_normalization();
  test_native_image_prompt();
  test_image_positions();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
