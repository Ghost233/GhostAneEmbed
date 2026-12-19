// Unit tests for T43a WeMM-Embedding-Omni-0.9B joint video-audio planning,
// audio token grouping, prompt template, 3-D MRoPE positions and joint path
// preprocessing. No model weights or ANE are required; official references and
// real decode/service checks live in wemm_video_audio_blackbox_tests.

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
bool near(double a, double b, double eps = 1e-9) { return std::fabs(a - b) <= eps; }
std::string repeat(const std::string &s, int n) {
  std::string out; for (int i = 0; i < n; ++i) out += s; return out;
}
void test_joint_plan() {
  std::printf("\n[joint AV common-window policy and audio/video budget]\n");
  ghostane::WemmJointVideoAudioPlan p; std::string error;
  bool ok = ghostane::wemm_plan_joint_video_audio(0.0, 2.0, 0.0, 2.0, 64, 360.0, &p, &error);
  check(ok && near(p.start_seconds, 0.0) && near(p.end_seconds, 2.0) && near(p.video_end_seconds, 2.0) &&
            near(p.duration_seconds, 2.0) && near(p.fps, 1.0) && p.frames == 2 &&
            near(p.original_audio_seconds, 2.0) && near(p.audio_prefix_trimmed_seconds, 0.0) &&
            near(p.original_common_seconds, 2.0) && !p.truncated,
        "2 s video+audio: start=0 end=2 video_end=2 duration=2 fps=1 frames=2 untruncated");
  ok = ghostane::wemm_finalize_joint_audio_video_budget(&p, 32000, &error);
  check(ok && p.audio_chunks == 1 && p.audio_tokens == 150 && p.visual_tokens == 8042 &&
            p.groups == 1 && p.max_pixels == 524288 && p.total_pixels == 8235008LL,
        "2 s audio samples=32000: chunks=1 audio_tokens=150 visual=8042 groups=1 max_pixels=524288 total=8235008");

  ok = ghostane::wemm_plan_joint_video_audio(0.0, 66.0, 0.0, 66.0, 64, 360.0, &p, &error);
  check(ok && near(p.fps, 64.0 / 66.0) && p.frames == 64 && p.groups == 0,
        "66 s clip: official fps=min(1,64/66)=0.969697, frames=64 request (budget groups filled next)");
  ok = ghostane::wemm_finalize_joint_audio_video_budget(&p, 66 * 16000, &error);
  check(ok && p.audio_chunks == 3 && p.audio_tokens == 450 && p.visual_tokens == 7742 &&
            p.groups == 32 && p.max_pixels == 247744 && p.total_pixels == 7927808LL,
        "66 s audio samples=1056000: chunks=3 audio_tokens=450 visual=7742 groups=32 max_pixels=247744 total=7927808");

  ok = ghostane::wemm_plan_joint_video_audio(0.0, 400.0, 0.0, 400.0, 64, 360.0, &p, &error);
  check(ok && near(p.end_seconds, 360.0) && near(p.video_end_seconds, 360.0) && near(p.duration_seconds, 360.0) &&
            p.truncated,
        "400 s tracks truncate common window to official max_audio_seconds=360");
  ok = ghostane::wemm_finalize_joint_audio_video_budget(&p, 360 * 16000, &error);
  check(ok && p.audio_chunks == 12 && p.audio_tokens == 1800 && p.visual_tokens == 6392 &&
            p.groups == 32 && p.max_pixels == 204544 && p.total_pixels == 6545408LL,
        "max 360 s budget: chunks=12 tokens=1800 visual=6392 groups=32 max_pixels=204544 total=6545408");

  ok = ghostane::wemm_plan_joint_video_audio(1.0, 5.0, 0.0, 4.0, 64, 360.0, &p, &error);
  check(ok && near(p.start_seconds, 1.0) && near(p.end_seconds, 4.0) && near(p.video_end_seconds, 4.0) &&
            near(p.duration_seconds, 3.0) && p.frames == 3 && near(p.original_audio_seconds, 4.0) &&
            near(p.audio_prefix_trimmed_seconds, 1.0) && near(p.original_common_seconds, 3.0),
        "offset starts: common [1,4], prefix trim 1 s, video_end=min(5,4)=4, frames=3 (odd)");

  ok = ghostane::wemm_plan_joint_video_audio(0.0, 10.0, 0.0, 6.0, 64, 360.0, &p, &error);
  check(ok && near(p.end_seconds, 6.0) && near(p.video_end_seconds, 6.0) && near(p.duration_seconds, 6.0) &&
            p.frames == 6 && !p.truncated,
        "audio shorter than video bounds common window at audio_end=6");
  ok = ghostane::wemm_plan_joint_video_audio(0.0, 2.0, 0.0, 5.0, 64, 360.0, &p, &error);
  check(ok && near(p.end_seconds, 5.0) && near(p.video_end_seconds, 2.0) && near(p.duration_seconds, 2.0) &&
            p.frames == 2 && !p.truncated,
        "video shorter than audio: duration/frames follow video_end=2, audio window remains [0,5]");

  error.clear();
  check(!ghostane::wemm_plan_joint_video_audio(5.0, 10.0, 0.0, 4.0, 64, 360.0, &p, &error) &&
            contains(error, "No positive common audiovisual window"),
        "disjoint video/audio tracks rejected with official no-common-window diagnostic");
  check(!ghostane::wemm_plan_joint_video_audio(0.0, 2.0, 0.0, 2.0, 63, 360.0, &p, &error) && contains(error, "even"),
        "odd max_frames rejected (official VideoAudioPolicy requires even >=2)");
  check(!ghostane::wemm_plan_joint_video_audio(0.0, 2.0, 0.0, 2.0, 64, 0.0, &p, &error) && contains(error, "max_seconds"),
        "non-positive max_seconds rejected");
  check(!ghostane::wemm_plan_joint_video_audio(NAN, 2.0, 0.0, 2.0, 64, 360.0, &p, &error) && contains(error, "finite"),
        "non-finite track bounds rejected");
  ok = ghostane::wemm_plan_joint_video_audio(0.0, 2.0, 0.0, 2.0, 64, 360.0, &p, &error);
  check(ok && !ghostane::wemm_finalize_joint_audio_video_budget(&p, 0, &error) && contains(error, "budget"),
        "zero audio samples rejected by official AV media budget");
  check(!ghostane::wemm_finalize_joint_audio_video_budget(nullptr, 32000, &error), "null plan rejected");
}

void test_audio_groups() {
  std::printf("\n[audio_pad allocation across joint video temporal blocks]\n");
  std::vector<int> groups; std::string error;
  bool ok = ghostane::wemm_joint_audio_group_tokens(150, 1, 1.0, &groups, &error);
  check(ok && groups == std::vector<int>({150}),
        "150 audio tokens, grid_t=1, fps=1 -> [150] (all pads in single video block)");
  ok = ghostane::wemm_joint_audio_group_tokens(150, 2, 1.0, &groups, &error);
  check(ok && groups == std::vector<int>({10, 140}), "150 tokens, grid_t=2, fps=1 -> official [10,140]");
  ok = ghostane::wemm_joint_audio_group_tokens(300, 5, 1.0, &groups, &error);
  check(ok && groups == std::vector<int>({10, 10, 10, 10, 260}), "300 tokens, grid_t=5, fps=1 -> [10,10,10,10,260]");
  ok = ghostane::wemm_joint_audio_group_tokens(150, 2, 0.5, &groups, &error);
  check(ok && groups == std::vector<int>({20, 130}), "150 tokens, grid_t=2, fps=0.5 -> second=20 -> [20,130]");
  ok = ghostane::wemm_joint_audio_group_tokens(450, 32, 64.0 / 66.0, &groups, &error);
  const std::vector<int> long_expected = {10,10,10,11,10,10,11,10,10,11,10,10,11,10,10,11,10,10,10,11,
                                          10,10,11,10,10,11,10,10,11,10,10,131};
  check(ok && groups == long_expected,
        "450 tokens, grid_t=32, fps=64/66 -> official float32 floor boundaries ending [...,10,131]");
  check(ok && groups.size() == 32 && [&] { int s=0; for (int x : groups) s += x; return s; }() == 450,
        "long split has 32 non-negative groups summing to 450 audio tokens");
  check(!ghostane::wemm_joint_audio_group_tokens(150, 0, 1.0, &groups, &error) && contains(error, "grid_t"),
        "zero grid_t rejected");
  check(!ghostane::wemm_joint_audio_group_tokens(0, 1, 1.0, &groups, &error) && contains(error, "audio"),
        "zero audio tokens rejected");
  check(!ghostane::wemm_joint_audio_group_tokens(150, 2, 0.0, &groups, &error) && contains(error, "fps"),
        "zero fps rejected");
  check(!ghostane::wemm_joint_audio_group_tokens(150, 2, NAN, &groups, &error), "NaN fps rejected");
}

void test_joint_5b_geometry() {
  std::printf("\n[5B joint AV geometry: 0.1 s/window, 300 audio tokens/chunk, 2560-d engine]\n");
  ghostane::WemmJointVideoAudioPlan p;
  std::string error;
  bool ok = ghostane::wemm_plan_joint_video_audio(0.0, 2.0, 0.0, 2.0, 64, 360.0, 0.1, 300, &p, &error);
  check(ok && near(p.second_per_window, 0.1) && p.tokens_per_chunk == 300 && p.frames == 2 && p.groups == 0,
        "5B 2 s clip carries config geometry second_per_window=0.1 tokens_per_chunk=300 frames=2");
  ok = ghostane::wemm_finalize_joint_audio_video_budget(&p, 32000, &error);
  check(ok && p.audio_chunks == 1 && p.audio_tokens == 300 && p.visual_tokens == 7892 &&
            p.groups == 1 && p.max_pixels == 524288 && p.total_pixels == 8081408LL,
        "5B 2 s audio samples=32000: chunks=1 audio_tokens=300 visual=7892 groups=1 max_pixels=524288 total=8081408");

  ok = ghostane::wemm_plan_joint_video_audio(0.0, 4.0, 0.0, 4.0, 64, 360.0, 0.1, 300, &p, &error);
  check(ok && p.frames == 4, "5B 4 s clip samples 4 frames on the 1 fps grid");
  ok = ghostane::wemm_finalize_joint_audio_video_budget(&p, 64000, &error);
  check(ok && p.audio_chunks == 1 && p.audio_tokens == 300 && p.visual_tokens == 7892 &&
            p.groups == 2 && p.max_pixels == 524288 && p.total_pixels == 8081408LL,
        "5B 4 s audio samples=64000: chunks=1 audio_tokens=300 visual=7892 groups=2 max_pixels=524288 total=8081408");

  ok = ghostane::wemm_plan_joint_video_audio(0.0, 66.0, 0.0, 66.0, 64, 360.0, 0.1, 300, &p, &error);
  check(ok && near(p.fps, 64.0 / 66.0) && p.frames == 64,
        "5B 66 s clip: official fps=min(1,64/66), frames=64");
  ok = ghostane::wemm_finalize_joint_audio_video_budget(&p, 66 * 16000, &error);
  check(ok && p.audio_chunks == 3 && p.audio_tokens == 900 && p.visual_tokens == 7292 &&
            p.groups == 32 && p.max_pixels == 233344 && p.total_pixels == 7467008LL,
        "5B 66 s: chunks=3 audio_tokens=900 visual=7292 groups=32 max_pixels=233344 total=7467008");

  ok = ghostane::wemm_plan_joint_video_audio(0.0, 360.0, 0.0, 360.0, 64, 360.0, 0.1, 300, &p, &error);
  check(ok && near(p.fps, 64.0 / 360.0) && p.frames == 64,
        "5B max 360 s clip: fps=64/360, frames=64");
  ok = ghostane::wemm_finalize_joint_audio_video_budget(&p, 360 * 16000, &error);
  check(ok && p.audio_chunks == 12 && p.audio_tokens == 3600 && p.visual_tokens == 4592 &&
            p.groups == 32 && p.max_pixels == 146944 && p.total_pixels == 4702208LL,
        "5B max 360 s: chunks=12 audio_tokens=3600 visual=4592 groups=32 max_pixels=146944 total=4702208");

  std::vector<int> groups;
  ok = ghostane::wemm_joint_audio_group_tokens(300, 1, 1.0, 0.1, &groups, &error);
  check(ok && groups == std::vector<int>({300}),
        "5B 300 audio tokens, grid_t=1, fps=1, spw=0.1 -> single block [300]");
  ok = ghostane::wemm_joint_audio_group_tokens(300, 2, 1.0, 0.1, &groups, &error);
  check(ok && groups == std::vector<int>({20, 280}),
        "5B 300 tokens, grid_t=2, fps=1, spw=0.1 -> second=20 -> official [20,280]");
  ok = ghostane::wemm_joint_audio_group_tokens(900, 32, 64.0 / 66.0, 0.1, &groups, &error);
  const std::vector<int> long_expected = {20,21,20,21,21,20,21,21,20,21,20,21,21,20,21,21,20,21,20,21,
                                          21,20,21,21,20,21,20,21,21,20,21,261};
  check(ok && groups == long_expected && groups.size() == 32 &&
            [&] { int s = 0; for (int x : groups) s += x; return s; }() == 900,
        "5B 900 tokens, grid_t=32, fps=64/66, spw=0.1 -> official float32 floor boundaries summing to 900");
  ok = ghostane::wemm_joint_audio_group_tokens(3600, 32, 64.0 / 360.0, 0.1, &groups, &error);
  const std::vector<int> max_expected = {112,113,112,113,112,113,112,113,112,113,112,113,112,113,112,113,
                                         112,113,112,113,112,113,112,113,112,113,112,113,112,113,112,113};
  check(ok && groups == max_expected &&
            [&] { int s = 0; for (int x : groups) s += x; return s; }() == 3600,
        "5B 3600 tokens, grid_t=32, fps=64/360, spw=0.1 -> official alternating 112/113 groups summing to 3600");

  check(!ghostane::wemm_plan_joint_video_audio(0.0, 2.0, 0.0, 2.0, 64, 360.0, 0.0, 300, &p, &error) &&
            contains(error, "second_per_window"),
        "zero second_per_window rejected");
  check(!ghostane::wemm_plan_joint_video_audio(0.0, 2.0, 0.0, 2.0, 64, 360.0, NAN, 300, &p, &error) &&
            contains(error, "second_per_window"),
        "non-finite second_per_window rejected");
  check(!ghostane::wemm_plan_joint_video_audio(0.0, 2.0, 0.0, 2.0, 64, 360.0, 0.1, 0, &p, &error) &&
            contains(error, "tokens_per_chunk"),
        "zero tokens_per_chunk rejected");
  check(!ghostane::wemm_joint_audio_group_tokens(300, 2, 1.0, 0.0, &groups, &error) &&
            contains(error, "second_per_window"),
        "group split rejects zero second_per_window");
  check(!ghostane::wemm_joint_audio_group_tokens(300, 2, 1.0, NAN, &groups, &error) &&
            contains(error, "second_per_window"),
        "group split rejects non-finite second_per_window");
}

void test_joint_prompt_render() {
  std::printf("\n[native WeMM joint <|video|> <|audio|> prompt template]\n");
  std::string before, after, error;
  check(ghostane::wemm_split_canonical_video_audio_prompt("<|video|> <|audio|>", &before, &after, &error) &&
            before.empty() && after.empty(),
        "joint media-only canonical pair splits into empty sides");
  check(ghostane::wemm_split_canonical_video_audio_prompt("watch and listen <|video|> <|audio|>", &before, &after, &error) &&
            before == "watch and listen " && after.empty(),
        "appended auto pair after text keeps text as prefix");
  check(ghostane::wemm_split_canonical_video_audio_prompt("before the clip <|video|> <|audio|> after the clip", &before, &after, &error) &&
            before == "before the clip " && after == " after the clip",
        "explicit adjacent pair preserves surrounding text positions");
  check(ghostane::wemm_split_canonical_video_audio_prompt("x <|video|>\t <|audio|> y", &before, &after, &error) &&
            before == "x " && after == " y",
        "ASCII whitespace between the adjacent pair is accepted as one joint marker");
  check(!ghostane::wemm_split_canonical_video_audio_prompt("no marker", &before, &after, &error) &&
            contains(error, "0"), "missing video placeholder rejected");
  check(!ghostane::wemm_split_canonical_video_audio_prompt("<|video|>", &before, &after, &error) &&
            contains(error, "audio"), "video-only prompt lacks required audio-track placeholder");
  check(!ghostane::wemm_split_canonical_video_audio_prompt("<|audio|> <|video|>", &before, &after, &error) &&
            contains(error, "adjacent"), "reversed audio-before-video pair rejected explicitly");
  check(!ghostane::wemm_split_canonical_video_audio_prompt("<|video|> text <|audio|>", &before, &after, &error) &&
            contains(error, "adjacent"), "non-adjacent audio marker rejected explicitly");
  check(!ghostane::wemm_split_canonical_video_audio_prompt("<|video|> <|audio|> <|audio|>", &before, &after, &error) &&
            contains(error, "multiple"), "duplicate audio placeholder rejected");

  const std::string first_expected =
      std::string("\n<|im_start|>user\n<|vision_start|><0.5 seconds><|vision_start|>") +
      repeat("<|video_pad|>", 4) + repeat("<|audio_pad|>", 150) +
      "<|vision_end|><|vision_end|><|im_end|>\n";
  check(ghostane::wemm_render_video_audio_prompt("", "", 1, 4, 4, {0.5}, {150}) == first_expected,
        "2 s joint rendered template matches official decoded structure: leading vision_start, one timestamp block, 4 video pads then 150 audio pads, trailing markers");

  const std::string two_expected =
      std::string("\n<|im_start|>user\nbefore the clip<|vision_start|>") +
      "<0.5 seconds><|vision_start|>" + repeat("<|video_pad|>", 4) + repeat("<|audio_pad|>", 10) + "<|vision_end|>" +
      "<2.5 seconds><|vision_start|>" + repeat("<|video_pad|>", 4) + repeat("<|audio_pad|>", 140) + "<|vision_end|>" +
      "<|vision_end|>after the clip<|im_end|>\n";
  check(ghostane::wemm_render_video_audio_prompt("before the clip ", " after the clip", 2, 4, 4,
                                                 {0.5, 2.5}, {10, 140}) == two_expected,
        "two temporal blocks place [10,140] audio pads inside each block after that block's video pads; surrounding text Python-stripped");

  const std::string overflow_expected =
      std::string("\n<|im_start|>user\n<|vision_start|><0.5 seconds><|vision_start|>") +
      repeat("<|video_pad|>", 4) + "<|audio_pad|>" + "<|vision_end|>" +
      "<2.6 seconds><|vision_start|>" + repeat("<|video_pad|>", 4) + repeat("<|audio_pad|>", 149) + "<|vision_end|>" +
      "<|vision_end|><|im_end|>\n";
  check(ghostane::wemm_render_video_audio_prompt("", "", 2, 4, 4, {0.515625, 2.578125}, {1, 149}) == overflow_expected,
        "resolved source PTS timestamps format to 0.5/2.6 seconds while audio pads stay in template block order");
  check(contains(ghostane::wemm_render_video_audio_prompt("", "", 2, 4, 4, {0.5}, {10, 140}),
                 "<0.5 seconds><|vision_start|><|video_pad|>" + repeat("<|video_pad|>", 3) + repeat("<|audio_pad|>", 140)),
        "missing later per-block token timestamp reuses the last resolved timestamp (0.5 s) like the native video renderer");
}

void test_joint_positions() {
  std::printf("\n[joint video_pad/audio_pad 3-D MRoPE positions]\n");
  const std::vector<int> stamp = {27, 15, 13, 20, 6283, 29};  // <0.5 seconds>
  std::vector<int> ids = {248045, 846, 248053};
  auto append_block = [&]() {
    ids.insert(ids.end(), stamp.begin(), stamp.end());
    ids.push_back(248053);  // <|vision_start|>
    for (int i = 0; i < 4; ++i) ids.push_back(248057);  // <|video_pad|>
    for (int i = 0; i < 3; ++i) ids.push_back(248076);  // <|audio_pad|>
    ids.push_back(248054);  // <|vision_end|>
  };
  append_block(); append_block();
  ids.push_back(248054); ids.push_back(248046); ids.push_back(248077);
  check(ids.size() == 36, "synthetic joint prompt has 36 tokens (prefix 3 + 2*15 + trailing 3)");
  std::vector<int> pt, ph, pw; std::string error;
  const bool ok = ghostane::wemm_build_video_audio_position_ids(ids, 2, 4, 4, {3, 3}, &pt, &ph, &pw, &error);
  check(ok && pt.size() == ids.size() && ph.size() == ids.size() && pw.size() == ids.size(),
        "joint positions built for L=" + std::to_string(ids.size()) + ": " + error);
  if (!ok || pt.size() != ids.size()) return;
  std::vector<int> et, eh, ew;
  for (int i = 0; i <= 9; ++i) { et.push_back(i); eh.push_back(i); ew.push_back(i); }
  // First block video pads (indices 10..13): 1 x 2 x 2 grid at base 10.
  for (int i = 0; i < 4; ++i) { et.push_back(10); eh.push_back(10 + i / 2); ew.push_back(10 + i % 2); }
  // Audio pads, vision_end, next timestamp, next vision_start are ordinary
  // sequential text tokens for MRoPE (indices 14..24 -> 12..22).
  for (int i = 0; i < 11; ++i) { et.push_back(12 + i); eh.push_back(12 + i); ew.push_back(12 + i); }
  // Second block video pads (indices 25..28): 1 x 2 x 2 grid at base 23.
  for (int i = 0; i < 4; ++i) { et.push_back(23); eh.push_back(23 + i / 2); ew.push_back(23 + i % 2); }
  // Trailing audio pads/vision_end/wrapper/embedding (indices 29..35 -> 25..31).
  for (int i = 0; i < 7; ++i) { et.push_back(25 + i); eh.push_back(25 + i); ew.push_back(25 + i); }
  check(et.size() == 36 && pt == et && ph == eh && pw == ew,
        "audio_pad tokens get sequential MRoPE positions while each video block keeps its 1x2x2 grid");
  check(ghostane::wemm_build_video_audio_position_ids(ids, 2, 4, 4, {3, 3}, &pt, nullptr, nullptr, &error),
        "joint position outputs may be partially requested");
  check(!ghostane::wemm_build_video_audio_position_ids(ids, 2, 4, 4, {3, 2}, &pt, &ph, &pw, &error) &&
            contains(error, "audio_pad"),
        "audio group token count mismatch rejected");
  std::vector<int> misplaced = ids;
  misplaced[17] = 248076;  // audio_pad replaces <|vision_end|> between blocks
  misplaced[35] = 248054;
  check(!ghostane::wemm_build_video_audio_position_ids(misplaced, 2, 4, 4, {3, 3}, &pt, &ph, &pw, &error),
        "audio_pad outside the video block's video_pad..vision_end region rejected");
  check(!ghostane::wemm_build_video_audio_position_ids(ids, 2, 4, 4, {3, 3, 0}, &pt, &ph, &pw, &error),
        "audio group vector length differing from grid_t rejected");
}

ghostane::DecodedImage solid_frame(int w, int h, std::uint8_t r, std::uint8_t g, std::uint8_t b) {
  ghostane::DecodedImage f; f.width = w; f.height = h;
  f.rgb.resize(static_cast<std::size_t>(w) * h * 3);
  for (std::size_t i = 0; i < f.rgb.size(); i += 3) { f.rgb[i] = r; f.rgb[i + 1] = g; f.rgb[i + 2] = b; }
  return f;
}

void test_joint_preprocess() {
  std::printf("\n[joint AV path preprocessing: factor32 decode resize, factor64 video resize, odd padding]\n");
  std::vector<ghostane::DecodedImage> frames = {
      solid_frame(96, 64, 255, 0, 0),
      solid_frame(96, 64, 0, 255, 0),
      solid_frame(96, 64, 0, 0, 255),
  };
  ghostane::WemmVideoPreprocessInfo info; std::string error;
  const bool ok = ghostane::prepare_wemm_joint_video_inputs(frames, 524288, 8235008LL, &info, &error);
  check(ok, "joint 3-frame 96x64 preprocessing succeeds: " + error);
  if (!ok) return;
  check(info.original_width == 96 && info.original_height == 64 && info.resized_width == 128 &&
            info.resized_height == 64 && info.sampled_frames == 3 && info.padded_frames == 4 &&
            info.grid_t == 2 && info.grid_h == 4 && info.grid_w == 8 && info.patches == 64 &&
            info.merged_tokens == 16 && info.pixel_values.size() == static_cast<std::size_t>(64) * 1536,
        "96x64 odd 3 frames -> padded 4, resized 128x64, grid 2x4x8, 64 patches, 16 merged video tokens");
  // 64x64 under a tight joint max_pixels budget still remains 64x64 here; a
  // large geometry is capped by budget.max_pixels (247744 for the 66 s case):
  // 512x512 -> factor32 smart_resize(512,512,min4096,max247744)=352x352? verify
  // via decoder smart resize formula: beta=sqrt(262144/247744)=1.0285; floor(512/beta/32)*32=floor(15.55)*32=480.
  std::vector<ghostane::DecodedImage> large = {solid_frame(512, 512, 90, 100, 110)};
  ghostane::WemmVideoPreprocessInfo li; error.clear();
  const bool lok = ghostane::prepare_wemm_joint_video_inputs(large, 247744, 7927808LL, &li, &error);
  check(lok && li.resized_width == 448 && li.resized_height == 448 && li.grid_t == 1 && li.grid_h == 28 &&
            li.grid_w == 28 && li.patches == 784 && li.merged_tokens == 196,
        "512x512 joint frame stages factor32 480x480 -> factor64 448x448 under max_pixels=247744 (28x28 grid), padded/patched");
  std::vector<ghostane::DecodedImage> empty;
  check(!ghostane::prepare_wemm_joint_video_inputs(empty, 524288, 8235008LL, &info, &error) &&
            contains(error, "frames"), "empty joint frame list rejected");
  std::vector<ghostane::DecodedImage> mixed = {solid_frame(96, 64, 1, 2, 3), solid_frame(64, 64, 1, 2, 3)};
  check(!ghostane::prepare_wemm_joint_video_inputs(mixed, 524288, 8235008LL, &info, &error) &&
            contains(error, "size"), "mixed-size joint frames rejected");
  check(!ghostane::prepare_wemm_joint_video_inputs(frames, 2048, 8235008LL, &info, &error) &&
            contains(error, "min_frame_pixels"),
        "max_pixels below official min_frame_pixels=4096 rejected");
}

}  // namespace

int main() {
  test_joint_plan();
  test_audio_groups();
  test_joint_5b_geometry();
  test_joint_prompt_render();
  test_joint_positions();
  test_joint_preprocess();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
