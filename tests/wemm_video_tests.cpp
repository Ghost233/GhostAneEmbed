// Unit tests for T42 WeMM-Embedding-Omni-0.9B video sampling, timestamp
// grouping, native video prompt template, 3-D MRoPE positions and path-video
// preprocessing/patch layout. No model weights or ANE are required; official
// references and real tower/service checks live in wemm_video_blackbox_tests.

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>

#include "wemm_video.h"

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
std::string indices_text(const std::vector<int> &v) {
  std::string out; for (int x : v) { if (!out.empty()) out += ","; out += std::to_string(x); } return out;
}

void test_video_sampling() {
  std::printf("\n[WeMM video official frame sampling]\n");
  std::vector<int> indices; std::string error;
  struct Case { int total; double fps; int max_frames; std::vector<int> expected; };
  const Case cases[] = {
      {41, 5.0, 64, {0, 5, 10, 15, 20, 25, 30, 35, 40}},
      {72, 30.0, 64, {0, 30, 60}},
      {63, 30.0, 64, {0, 30, 60}},
      {126, 30.0, 64, {0, 30, 60, 90, 120}},
      {48, 24.0, 64, {0, 24}},
      {1, 5.0, 64, {0}},
      {3, 2.5, 64, {0, 2}},
      {150, 2.0, 64, {0, 2, 5, 7, 9, 12, 14, 17, 19, 21, 24, 26, 28, 31, 33, 35, 38, 40, 43, 45, 47, 50, 52, 54, 57, 59, 61, 64, 66, 69, 71, 73, 76, 78, 80, 83, 85, 88, 90, 92, 95, 97, 99, 102, 104, 106, 109, 111, 114, 116, 118, 121, 123, 125, 128, 130, 132, 135, 137, 140, 142, 144, 147, 149}},
  };
  for (const Case &c : cases) {
    if (c.expected.empty()) continue;
    error.clear();
    const bool ok = ghostane::wemm_video_sample_indices(c.total, c.fps, c.max_frames, &indices, &error);
    check(ok && indices == c.expected,
          std::to_string(c.total) + " frames @ " + std::to_string(c.fps) + " fps max " +
              std::to_string(c.max_frames) + " -> [" + indices_text(indices) + "]");
  }
  // source fps below target: max(1, round(fps)) = 1; overflow max_frames=3.
  check(ghostane::wemm_video_sample_indices(5, 0.5, 3, &indices, &error) && indices == std::vector<int>({0, 2, 4}),
        "fps=0.5 step=max(1,round(0.5))=1; initial [0,1,2,3,4] overflows max_frames=3 uniformly to [0,2,4]");
  check(ghostane::wemm_video_sample_indices(5, 0.5, 64, &indices, &error) && indices == std::vector<int>({0, 1, 2, 3, 4}),
        "fps=0.5 step 1 and no overflow keeps all 5 frames");
  check(ghostane::wemm_video_sample_indices(10, 5.0, 1, &indices, &error) && indices == std::vector<int>({0}),
        "max_frames=1 uniform overflow yield sole frame 0");
  check(!ghostane::wemm_video_sample_indices(0, 5.0, 64, &indices, &error) && contains(error, "positive"),
        "zero total frames rejected");
  check(!ghostane::wemm_video_sample_indices(10, 0.0, 64, &indices, &error) && contains(error, "fps"),
        "zero source fps rejected");
  check(!ghostane::wemm_video_sample_indices(10, NAN, 64, &indices, &error), "NaN source fps rejected");
  check(!ghostane::wemm_video_sample_indices(10, 5.0, 0, &indices, &error), "non-positive max_frames rejected");
  check(ghostane::kWemmVideoTokenId == 248057 && ghostane::kWemmVideoSamplingFps == 1.0 &&
            ghostane::kWemmVideoDefaultMaxFrames == 64,
        "WeMM video constants: video_pad=248057, sample fps=1, max_frames=64");
}

void test_video_timestamps() {
  std::printf("\n[video token timestamps from source frame indices]\n");
  std::vector<double> token_ts; std::string error;
  check(ghostane::wemm_video_token_timestamps({0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0}, 5, &token_ts, &error) &&
            token_ts == std::vector<double>({0.5, 2.5, 4.5, 6.5, 8.0}),
        "9 frame timestamps at 1 s -> padded pair averages [0.5,2.5,4.5,6.5,8.0]");
  check(ghostane::wemm_video_token_timestamps({0.0, 0.4, 0.8}, 2, &token_ts, &error) &&
            token_ts == std::vector<double>({0.2, 0.8}),
        "odd 3 frame timestamps average first pair and repeat last frame for pair 2");
  check(ghostane::wemm_video_token_timestamps({0.0, 1.0}, 1, &token_ts, &error) &&
            token_ts == std::vector<double>({0.5}),
        "2 frames -> one temporal block timestamp 0.5 s");
  check(!ghostane::wemm_video_token_timestamps({0.0, 1.0, 2.0}, 1, &token_ts, &error),
        "frame timestamp count not equal grid_t*2 or grid_t*2-1 rejected");
  check(!ghostane::wemm_video_token_timestamps({0.0, 1.0}, 0, &token_ts, &error), "zero grid_t rejected");
  check(!ghostane::wemm_video_token_timestamps({0.0, -1.0}, 1, &token_ts, &error) && contains(error, "ordered"),
        "decreasing frame timestamps rejected");
  check(!ghostane::wemm_video_token_timestamps({0.0, NAN}, 1, &token_ts, &error), "non-finite timestamp rejected");
}

void test_video_prompt() {
  std::printf("\n[native WeMM <|video|> prompt template]\n");
  std::string before, after, error;
  check(ghostane::wemm_split_canonical_video_prompt("<|video|>", &before, &after, &error) &&
            before.empty() && after.empty(),
        "video-only placeholder splits into empty text sides");
  check(ghostane::wemm_split_canonical_video_prompt("before clip <|video|> after clip", &before, &after, &error) &&
            before == "before clip " && after == " after clip",
        "explicit middle placeholder keeps canonical position");
  check(!ghostane::wemm_split_canonical_video_prompt("no placeholder", &before, &after, &error) &&
            contains(error, "0"), "missing video placeholder rejected");
  check(!ghostane::wemm_split_canonical_video_prompt("<|video|> and <|video|>", &before, &after, &error) &&
            contains(error, "multiple"), "multiple video placeholders rejected");

  const std::vector<double> ts = {0.5, 2.5, 4.5, 6.5, 8.0};
  const std::string block = "<|vision_start|>" + repeat("<|video_pad|>", 4) + "<|vision_end|>";
  std::string expected = "\n<|im_start|>user\n<|vision_start|>";
  for (double t : ts) {
    char buffer[32]; std::snprintf(buffer, sizeof(buffer), "<%.1f seconds>", t);
    expected += buffer; expected += block;
  }
  expected += "<|vision_end|><|im_end|>\n";
  check(ghostane::wemm_render_video_prompt("", "", 5, 4, 4, ts) == expected,
        "rendered video-only template matches official decoded structure: leading vision_start, timestamp+vision block per temporal pair, trailing vision_end");
  check(ghostane::wemm_render_video_prompt("  leading ", "\t trailing  ", 1, 4, 8, {0.5}) ==
            "\n<|im_start|>user\nleading<|vision_start|><0.5 seconds><|vision_start|>" +
                repeat("<|video_pad|>", 8) + "<|vision_end|><|vision_end|>trailing<|im_end|>\n",
        "text around video block is Python-stripped; block repeat = grid_h*grid_w/merge^2");
  check(ghostane::wemm_render_video_prompt("", "", 1, 4, 4, {}) ==
            "\n<|im_start|>user\n<|vision_start|><0.0 seconds><|vision_start|>" +
                repeat("<|video_pad|>", 4) + "<|vision_end|><|vision_end|><|im_end|>\n",
        "missing token timestamp falls back to 0.0 seconds");
}

void test_video_positions() {
  std::printf("\n[video block 3-D MRoPE positions]\n");
  const std::vector<int> stamp = {27, 15, 13, 20, 6283, 29};  // <0.5 seconds>
  std::vector<int> ids = {248045, 846, 248053};
  auto append_block = [&]() {
    ids.insert(ids.end(), stamp.begin(), stamp.end());
    ids.push_back(248053);
    for (int i = 0; i < 4; ++i) ids.push_back(248057);
    ids.push_back(248054);
  };
  append_block();
  append_block();
  ids.push_back(248054); ids.push_back(248046); ids.push_back(248077);
  check(ids.size() == 30, "synthetic 2-block video prompt has 30 tokens");
  std::vector<int> pt, ph, pw; std::string error;
  const bool ok = ghostane::wemm_build_video_position_ids(ids, 2, 4, 4, &pt, &ph, &pw, &error);
  check(ok && pt.size() == ids.size() && ph.size() == ids.size() && pw.size() == ids.size(),
        "positions built for L=" + std::to_string(ids.size()) + ": " + error);
  if (!ok || pt.size() != ids.size()) return;
  std::vector<int> et, eh, ew;
  for (int i = 0; i < 10; ++i) { et.push_back(i); eh.push_back(i); ew.push_back(i); }
  for (int i = 0; i < 4; ++i) { et.push_back(10); eh.push_back(10 + i / 2); ew.push_back(10 + i % 2); }
  for (int i = 0; i < 8; ++i) { et.push_back(12 + i); eh.push_back(12 + i); ew.push_back(12 + i); }
  for (int i = 0; i < 4; ++i) { et.push_back(20); eh.push_back(20 + i / 2); ew.push_back(20 + i % 2); }
  for (int i = 0; i < 4; ++i) { et.push_back(22 + i); eh.push_back(22 + i); ew.push_back(22 + i); }
  check(pt == et && ph == eh && pw == ew,
        "positions follow official get_rope_index: sequential text incl. timestamps/vision markers, per-block 1x2x2 grid at prefix offset, trailing text starts at previous max+1");
  check(ghostane::wemm_build_video_position_ids(ids, 2, 4, 4, &pt, nullptr, nullptr, &error) && pt.size() == ids.size(),
        "position outputs may be partially requested");
  std::vector<int> wrong_grid = ids;  // 2 blocks of 4 pads = 8 video_pad; grid 4x4 needs 8, grid 4x8 needs 16
  check(!ghostane::wemm_build_video_position_ids(wrong_grid, 2, 4, 8, &pt, &ph, &pw, &error) &&
            contains(error, "video_pad"),
        "video_pad count inconsistent with grid rejected");
  std::vector<int> bad = {1, 2, 3};
  check(!ghostane::wemm_build_video_position_ids(bad, 1, 4, 4, &pt, &ph, &pw, &error),
        "template without video tokens rejected");
  std::vector<int> with_image = ids; with_image[10] = 248056;
  check(!ghostane::wemm_build_video_position_ids(with_image, 2, 4, 4, &pt, &ph, &pw, &error) &&
            contains(error, "image"),
        "mixed image/video template rejected");
  check(!ghostane::wemm_build_video_position_ids(ids, 1, 4, 4, &pt, &ph, &pw, &error),
        "grid_t block count mismatch rejected");
}

ghostane::DecodedImage solid_frame(int w, int h, std::uint8_t r, std::uint8_t g, std::uint8_t b) {
  ghostane::DecodedImage f; f.width = w; f.height = h;
  f.rgb.resize(static_cast<std::size_t>(w) * h * 3);
  for (std::size_t i = 0; i < f.rgb.size(); i += 3) { f.rgb[i] = r; f.rgb[i + 1] = g; f.rgb[i + 2] = b; }
  return f;
}

void test_video_preprocessing() {
  std::printf("\n[video path preprocessing, temporal patch layout and resize]\n");
  std::vector<ghostane::DecodedImage> frames = {
      solid_frame(64, 64, 255, 0, 0),
      solid_frame(64, 64, 0, 255, 0),
      solid_frame(64, 64, 0, 0, 255),
  };
  ghostane::WemmVideoPreprocessInfo info; std::string error;
  const bool ok = ghostane::prepare_wemm_video_inputs(frames, &info, &error);
  check(ok, "3-frame 64x64 video preprocessing succeeds: " + error);
  if (!ok) return;
  check(info.original_width == 64 && info.original_height == 64 && info.resized_width == 64 &&
            info.resized_height == 64,
        "64x64 frame stays 64x64 under factor-64 smart_resize within [4096,262144]");
  check(info.sampled_frames == 3 && info.padded_frames == 4 && info.grid_t == 2 && info.grid_h == 4 &&
            info.grid_w == 4 && info.patches == 32 && info.merged_tokens == 8,
        "3 frames pad with repeated last to 4 -> temporal pairs grid_t=2, grid 4x4, 32 patches, 8 merged tokens");
  check(info.pixel_values.size() == static_cast<std::size_t>(32) * 1536,
        "pixel_values is [patches=32, 1536]");
  if (info.pixel_values.size() != static_cast<std::size_t>(32) * 1536) return;
  auto value = [&](int token, int c, int tt, int ph, int pw) {
    return info.pixel_values[static_cast<std::size_t>(token) * 1536 +
                             ((c * 2 + tt) * 16 + ph) * 16 + pw];
  };
  // Temporal slice 0 (tokens 0..3) pairs frame0(red) and frame1(green).
  check(value(0, 0, 0, 0, 0) == 1.0f && value(0, 0, 1, 0, 0) == -1.0f &&
            value(0, 1, 0, 0, 0) == -1.0f && value(0, 1, 1, 0, 0) == 1.0f &&
            value(0, 2, 0, 0, 0) == -1.0f && value(0, 2, 1, 0, 0) == -1.0f,
        "slice 0 temporal slot 0 = frame0 red, slot 1 = frame1 green, normalized (v-127.5)/127.5");
  // Pixel rows 0..15 are temporal slice 0 (16 patches in merged-block
  // order); rows 16..31 are temporal slice 1 pairing frame2(blue) with the
  // repeated last frame2.
  check(value(16, 2, 0, 15, 15) == 1.0f && value(16, 2, 1, 15, 15) == 1.0f &&
            value(31, 2, 1, 0, 0) == 1.0f && value(31, 0, 1, 0, 0) == -1.0f,
        "slice 1 slot 0 = frame2 blue and slot 1 repeats last frame2; token order temporal slice outer");
  check(value(15, 0, 0, 0, 0) == 1.0f && value(15, 1, 1, 0, 0) == 1.0f && value(15, 2, 0, 0, 0) == -1.0f,
        "last patch of temporal slice 0 still carries the same frame pair (merged-block ordering)");
  // Merged-block ordering: for 4x4 grid tokens 0..3 are (br,bc,ir,ic) = (0,0,0,0),(0,0,0,1),(0,0,1,0),(0,0,1,1).
  // Use a per-pixel pattern frame to distinguish intra-block ordering.
  ghostane::DecodedImage pattern = solid_frame(64, 64, 0, 0, 0);
  for (int y = 0; y < 64; ++y) for (int x = 0; x < 64; ++x) {
    const std::size_t p = (static_cast<std::size_t>(y) * 64 + x) * 3;
    pattern.rgb[p] = static_cast<std::uint8_t>((x < 32) ? 255 : 0);
    pattern.rgb[p + 1] = static_cast<std::uint8_t>((y < 32) ? 255 : 0);
  }
  ghostane::WemmVideoPreprocessInfo pinfo;
  check(ghostane::prepare_wemm_video_inputs({pattern}, &pinfo, &error), "pattern frame preprocesses");
  if (pinfo.pixel_values.size() == static_cast<std::size_t>(16) * 1536) {
    auto pv = [&](int token, int c, int ph, int pw) {
      return pinfo.pixel_values[static_cast<std::size_t>(token) * 1536 + ((c * 2) * 16 + ph) * 16 + pw];
    };
    // 64x64 -> grid 4x4, merged blocks 2x2; token0=top-left block, token1=top-right, token2=bottom-left, token3=bottom-right.
    // Patch rows: 0..3 merged block (br0,bc0), 4..7 (br0,bc1), 8..11 (br1,bc0), 12..15 (br1,bc1).
    check(pv(0, 0, 0, 0) == 1.0f && pv(0, 1, 0, 0) == 1.0f, "patch row0 merged block (br0,bc0) top-left is red+green bright");
    check(pv(4, 0, 0, 0) == -1.0f && pv(4, 1, 0, 0) == 1.0f, "patch row4 merged block (br0,bc1) top-right is red-off green-on");
    check(pv(8, 0, 0, 0) == 1.0f && pv(8, 1, 0, 0) == -1.0f, "patch row8 merged block (br1,bc0) bottom-left is red-on green-off");
    check(pv(12, 0, 0, 0) == -1.0f && pv(12, 1, 0, 0) == -1.0f, "patch row12 merged block (br1,bc1) bottom-right both off");
  }

  // Resize geometries: path video uses qwen_vl_utils _fetch_image factor 64.
  struct Geometry { int w, h, ew, eh, gt, gh, gw; };
  const Geometry geoms[] = {
      {160, 96, 128, 128, 2, 8, 8},  // official probe: video_motion_short_160x96.mov grid [2,8,8]
      {96, 64, 128, 64, 2, 4, 8},
      {48, 64, 64, 64, 1, 4, 4},
      {320, 180, 320, 192, 2, 12, 20},
  };
  for (const Geometry &g : geoms) {
    std::vector<ghostane::DecodedImage> gf;
    const int count = g.gt == 1 ? 2 : 3;
    for (int i = 0; i < count; ++i) gf.push_back(solid_frame(g.w, g.h, 100, 120, 140));
    ghostane::WemmVideoPreprocessInfo gi; error.clear();
    const bool gok = ghostane::prepare_wemm_video_inputs(gf, &gi, &error);
    check(gok && gi.resized_width == g.ew && gi.resized_height == g.eh && gi.grid_t == g.gt &&
              gi.grid_h == g.gh && gi.grid_w == g.gw && gi.patches == g.gt * g.gh * g.gw &&
              gi.merged_tokens == g.gt * g.gh * g.gw / 4,
          std::to_string(g.w) + "x" + std::to_string(g.h) + " -> " + std::to_string(gi.resized_width) +
              "x" + std::to_string(gi.resized_height) + " grid " + std::to_string(gi.grid_t) + "x" +
              std::to_string(gi.grid_h) + "x" + std::to_string(gi.grid_w));
  }
  // Downscale path: 640x512 exceeds 262144 px -> factor-64 floor rescale.
  {
    std::vector<ghostane::DecodedImage> df = {solid_frame(640, 512, 10, 20, 30)};
    ghostane::WemmVideoPreprocessInfo di; error.clear();
    const bool dok = ghostane::prepare_wemm_video_inputs(df, &di, &error);
    check(dok && di.resized_width == 512 && di.resized_height == 448 && di.grid_h == 28 && di.grid_w == 32,
          "640x512 downscales to 512x448 (factor64 floor under 262144 px cap)");
  }
  std::vector<ghostane::DecodedImage> empty;
  check(!ghostane::prepare_wemm_video_inputs(empty, &info, &error), "empty video frame list rejected");
  std::vector<ghostane::DecodedImage> mixed_sizes = {solid_frame(64, 64, 1, 2, 3), solid_frame(64, 48, 1, 2, 3)};
  check(!ghostane::prepare_wemm_video_inputs(mixed_sizes, &info, &error) && contains(error, "size"),
        "mismatched frame sizes rejected");
  std::vector<ghostane::DecodedImage> corrupt = {solid_frame(64, 64, 1, 2, 3)};
  corrupt[0].rgb.pop_back();
  check(!ghostane::prepare_wemm_video_inputs(corrupt, &info, &error), "invalid RGB buffer rejected");
}

void test_vl_video_rules() {
  std::printf("\n[T54h WeMM-Embedding-2B VL video rules: qwen_vl_utils sampling / Qwen3VL prompt / resize]\n");
  const ghostane::WemmVideoRules vl = ghostane::WemmVideoRules::wemm_vl_qwen3vl();
  check(vl.sampler == ghostane::WemmVideoSampler::kQwenVlSmartNframes &&
            vl.resize_kernel == ghostane::WemmVideoResizeKernel::kTorchvisionAntialias && vl.qwen3vl_prompt &&
            vl.sample_fps == 2.0 && vl.min_frames == 4 && vl.max_frames == 768 && vl.resize_factor == 32 &&
            vl.min_pixels == 128 * 32 * 32 && vl.max_pixels == 768.0 * 32.0 * 32.0 &&
            vl.total_pixels == 128000.0 * 32.0 * 32.0 * 0.9 && vl.max_pixels_floor == 137625 &&
            vl.processor_resize_factor == 32 && vl.processor_min_pixels == 4096 &&
            vl.processor_max_pixels == 234881024LL,
        "VL rules: fps=2 min_frames=4 max_frames=768 factor=32 min_px=131072 max_px=786432 total_px=117964800 floor=137625 processor=[32,4096,234881024]");
  struct SampleCase { int total; double fps; std::vector<int> expected; };
  const SampleCase cases[] = {
      {12, 6.0, {0, 4, 7, 11}},
      {10, 5.0, {0, 3, 6, 9}},
      {96, 8.0, {0, 4, 8, 12, 17, 21, 25, 29, 33, 37, 41, 45, 50, 54, 58, 62, 66, 70, 74, 78, 83, 87, 91, 95}},
      {3, 24.0, {0, 2}},
      {2, 30.0, {0, 1}},
      {5, 2.0, {0, 1, 3, 4}},
  };
  std::vector<int> indices; std::string error;
  for (const SampleCase &c : cases) {
    error.clear();
    const bool ok = ghostane::wemm_video_sample_indices_qwen_vl(c.total, c.fps, vl, &indices, &error);
    check(ok && indices == c.expected,
          "smart_nframes " + std::to_string(c.total) + " frames @ " + std::to_string(c.fps) +
              " fps -> " + std::to_string(indices.size()) + " sampled [" + indices_text(indices) + "]");
  }
  error.clear();
  const bool cap_ok = ghostane::wemm_video_sample_indices_qwen_vl(800, 1.0, vl, &indices, &error) &&
                      indices.size() == 768 && indices.front() == 0 && indices.back() == 799 &&
                      indices[12] == 13 && indices[767] == 799;
  check(cap_ok, "800 frames @ 1 fps requests 1600 -> even max_frames cap 768 uniform torch.linspace indices");
  check(!ghostane::wemm_video_sample_indices_qwen_vl(1, 24.0, vl, &indices, &error) && contains(error, "nframes"),
        "single-frame video rejected by smart_nframes (nframes below 2)");
  check(!ghostane::wemm_video_sample_indices_qwen_vl(10, 0.0, vl, &indices, &error), "zero source fps rejected (VL)");

  const std::string vs = "<" "|vision_start|>";
  const std::string ve = "<" "|vision_end|>";
  const std::string vp = "<" "|video_pad|>";
  const std::string is = "<" "|im_start|>";
  const std::string ie = "<" "|im_end|>";
  std::string expected = is + "user\n" + vs + "<0.3 seconds>" + vs + repeat(vp, 4) + ve +
                         "<1.5 seconds>" + vs + repeat(vp, 4) + ve + ve + ie + "\n";
  check(ghostane::wemm_render_video_prompt_qwen3vl("", "", 2, 4, 4, {1.0 / 3.0, 1.5}) == expected,
        "Qwen3VL video-only prompt: outer vision pair + one timestamped inner pair per temporal block");
  std::string expected_text = is + "user\nbefore the clip" + vs + "<0.3 seconds>" + vs + repeat(vp, 4) + ve +
                              ve + "after the clip" + ie + "\n";
  check(ghostane::wemm_render_video_prompt_qwen3vl("  before the clip ", "\t after the clip  ", 1, 4, 4,
                                                   {1.0 / 3.0}) == expected_text,
        "Qwen3VL prompt keeps trimmed text around the outer vision pair and appends <embedding> at tokenization");

  // 2B official first-stage resize: 64x64 -> 384x384 (min_pixels 131072,
  // factor 32); 4 frames -> grid_t=2, grid 24x24, 288 video tokens.
  std::vector<ghostane::DecodedImage> frames(4, solid_frame(64, 64, 100, 100, 100));
  ghostane::WemmVideoPreprocessInfo info; error.clear();
  const bool ok = ghostane::prepare_wemm_video_inputs(frames, vl, &info, &error);
  check(ok && info.resized_width == 384 && info.resized_height == 384 && info.grid_t == 2 &&
            info.grid_h == 24 && info.grid_w == 24 && info.patches == 1152 && info.merged_tokens == 288,
        "VL 4x64x64 preprocess -> 384x384, grid 2x24x24, 1152 patches, 288 merged video tokens");
  double max_diff = 0.0;
  const float expected_value = (100.0f - 127.5f) / 127.5f;
  for (float v : info.pixel_values) max_diff = std::max(max_diff, std::fabs(double(v) - expected_value));
  check(!info.pixel_values.empty() && max_diff < 1e-4,
        "torchvision antialias bicubic preserves uniform 100 over 64x64 -> 384x384, normalized max_diff=" +
            std::to_string(max_diff));
  std::vector<ghostane::DecodedImage> mov_frames(4, solid_frame(96, 64, 100, 110, 120));
  ghostane::WemmVideoPreprocessInfo mov_info;
  const bool mov_ok = ghostane::prepare_wemm_video_inputs(mov_frames, vl, &mov_info, &error);
  check(mov_ok && mov_info.resized_width == 448 && mov_info.resized_height == 320 && mov_info.grid_h == 20 &&
            mov_info.grid_w == 28 && mov_info.merged_tokens == 280,
        "VL 4x96x64 ProRes frames -> 448x320, grid 2x20x28, 280 merged video tokens");
}

}  // namespace

int main() {
  test_video_sampling();
  test_video_timestamps();
  test_video_prompt();
  test_video_positions();
  test_video_preprocessing();
  test_vl_video_rules();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
