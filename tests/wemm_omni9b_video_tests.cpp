// T54g Omni-9B offline video checks: configured 0.1 s/300-token joint
// geometry and 8192 AV budget, NFC-only 7-token video/joint prompt planning,
// 3-D MRoPE positions after the NFC prefix, and real AVFoundation/AudioToolbox
// frame order, PTS timestamps and optional-audio-track behavior on committed
// fixtures. Pure CPU; no model weights, no Core ML, no ANE, no network,
// no Python.
//
// usage: wemm_omni9b_video_tests <pure-videos-dir> <va-videos-dir>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "wemm_long_context.h"
#include "wemm_video.h"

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

bool near(double a, double b, double eps = 1e-6) { return std::fabs(a - b) <= eps; }

bool near_vec(const std::vector<double> &a, const std::vector<double> &b, double eps = 1e-6) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (!near(a[i], b[i], eps)) return false;
  }
  return true;
}

bool has(const std::string &text, const std::string &needle) {
  return text.find(needle) != std::string::npos;
}

std::size_t count_of(const std::vector<int> &ids, int value) {
  return static_cast<std::size_t>(std::count(ids.begin(), ids.end(), value));
}

bool all_finite(const std::vector<float> &v) {
  for (float x : v) {
    if (!std::isfinite(x)) return false;
  }
  return true;
}

std::vector<int> range_indices(int total, int step) {
  std::vector<int> out;
  for (int i = 0; i < total; i += step) out.push_back(i);
  return out;
}

std::vector<int> overflow_64_indices() {
  return {0, 2, 5, 7, 9, 12, 14, 17, 19, 21, 24, 26, 28, 31, 33, 35, 38, 40, 43, 45, 47,
          50, 52, 54, 57, 59, 61, 64, 66, 69, 71, 73, 76, 78, 80, 83, 85, 88, 90, 92, 95, 97,
          99, 102, 104, 106, 109, 111, 114, 116, 118, 121, 123, 125, 128, 130, 132, 135, 137,
          140, 142, 144, 147, 149};
}

std::vector<int> long_66_indices() {
  std::vector<int> out;
  for (int i = 0; i <= 65; ++i) {
    if (i != 16 && i != 49) out.push_back(i);
  }
  return out;
}

std::vector<int> nfc_template(const std::vector<int> &body) {
  // Omni-9B NFC-only tokenizer preserves the template newlines:
  // [198, im_start, user, 198, ...body..., im_end, 198, embedding].
  std::vector<int> ids = {198, 248045, 846, 198};
  ids.insert(ids.end(), body.begin(), body.end());
  ids.insert(ids.end(), {248046, 198, 248077});
  return ids;
}

std::vector<int> pure_video_body(int video_pads) {
  std::vector<int> body = {248053};
  body.insert(body.end(), static_cast<std::size_t>(video_pads), 248057);
  body.push_back(248054);
  return body;
}

std::vector<int> joint_body(int video_pads, int audio_pads) {
  // Official joint prompt: outer vision_start, then per block
  // <0.5 seconds><vision_start|>video_pad*audio_pad*<vision_end|>, outer vision_end.
  std::vector<int> body = {248053, 27, 15, 13, 20, 6283, 29, 248053};
  body.insert(body.end(), static_cast<std::size_t>(video_pads), 248057);
  body.insert(body.end(), static_cast<std::size_t>(audio_pads), 248076);
  body.insert(body.end(), {248054, 248054});
  return body;
}

void test_joint_geometry() {
  std::printf("\n[9B joint geometry: 0.1 s/window, 300 audio tokens/chunk, 8192 budget]\n");
  ghostane::WemmJointVideoAudioPlan p;
  std::string error;
  bool ok = ghostane::wemm_plan_joint_video_audio(0.0, 2.0, 0.0, 2.0, 64, 360.0, 0.1, 300, &p, &error);
  check(ok && near(p.second_per_window, 0.1) && p.tokens_per_chunk == 300 && p.frames == 2,
        "9B 2 s clip carries config geometry second_per_window=0.1 tokens_per_chunk=300 frames=2");
  ok = ghostane::wemm_finalize_joint_audio_video_budget(&p, 32000, &error);
  check(ok && p.audio_chunks == 1 && p.audio_tokens == 300 && p.visual_tokens == 7892 && p.groups == 1 &&
            p.max_pixels == 524288 && p.total_pixels == 8081408LL,
        "9B 2 s: 1 chunk/300 audio tokens, visual budget 7892, 1 group, max_pixels 524288, total_pixels 8081408");

  ok = ghostane::wemm_plan_joint_video_audio(0.0, 4.0, 0.0, 4.0, 64, 360.0, 0.1, 300, &p, &error);
  check(ok && p.frames == 4, "9B 4 s clip samples 4 frames on the 1 fps grid");
  ok = ghostane::wemm_finalize_joint_audio_video_budget(&p, 64000, &error);
  std::vector<int> groups;
  ok = ok && ghostane::wemm_joint_audio_group_tokens(p.audio_tokens, 2, 1.0, 0.1, &groups, &error);
  check(ok && p.audio_chunks == 1 && p.audio_tokens == 300 && p.visual_tokens == 7892 && p.groups == 2 &&
            p.max_pixels == 524288 && p.total_pixels == 8081408LL && groups == std::vector<int>({20, 280}),
        "9B 4 s chord: 1 chunk/300 tokens, 2 groups, audio_pad groups [20,280], visual 7892, max_pixels 524288");

  ok = ghostane::wemm_plan_joint_video_audio(0.0, 3.0, 0.0, 3.0, 64, 360.0, 0.1, 300, &p, &error);
  ok = ok && ghostane::wemm_finalize_joint_audio_video_budget(&p, 48000, &error);
  groups.clear();
  ok = ok && ghostane::wemm_joint_audio_group_tokens(p.audio_tokens, 2, 1.0, 0.1, &groups, &error);
  check(ok && p.frames == 3 && p.audio_chunks == 1 && p.audio_tokens == 300 && p.groups == 2 &&
            groups == std::vector<int>({20, 280}),
        "9B 3 s odd-frame clip: 3 sampled frames padded to grid_t=2, groups [20,280], 1 chunk/300 tokens");

  ok = ghostane::wemm_plan_joint_video_audio(0.0, 66.0, 0.0, 66.0, 64, 360.0, 0.1, 300, &p, &error);
  const bool plan66 = ok && p.frames == 64 && near(p.fps, 64.0 / 66.0, 1e-12);
  ok = ok && ghostane::wemm_finalize_joint_audio_video_budget(&p, 1056000, &error);
  const std::vector<int> expected_groups_66 = {
      20, 21, 20, 21, 21, 20, 21, 21, 20, 21, 20, 21, 21, 20, 21, 21,
      20, 21, 20, 21, 21, 20, 21, 21, 20, 21, 20, 21, 21, 20, 21, 261};
  groups.clear();
  ok = ok && ghostane::wemm_joint_audio_group_tokens(p.audio_tokens, 32, p.fps, 0.1, &groups, &error);
  check(plan66 && ok && p.audio_chunks == 3 && p.audio_tokens == 900 && p.visual_tokens == 7292 &&
            p.groups == 32 && p.max_pixels == 233344 && p.total_pixels == 7467008LL &&
            groups == expected_groups_66,
        "9B 66 s long clip: 64 frames at fps 64/66, 3 chunks/900 tokens, 32 groups (preflight list), visual 7292, max_pixels 233344, total 7467008");

  ok = ghostane::wemm_plan_joint_video_audio(0.0, 360.0, 0.0, 360.0, 64, 360.0, 0.1, 300, &p, &error);
  ok = ok && ghostane::wemm_finalize_joint_audio_video_budget(&p, 5760000, &error);
  groups.clear();
  ok = ok && ghostane::wemm_joint_audio_group_tokens(p.audio_tokens, p.groups, p.fps, 0.1, &groups, &error);
  long long group_sum = 0;
  for (int g : groups) group_sum += g;
  check(ok && p.frames == 64 && p.audio_chunks == 12 && p.audio_tokens == 3600 && p.visual_tokens == 4592 &&
            p.groups == 32 && p.max_pixels == 146944 && p.total_pixels == 4702208LL &&
            groups.size() == 32 && group_sum == 3600,
        "9B 360 s max clip: 64 frames, 12 chunks/3600 audio tokens, visual 4592, max_pixels 146944, total 4702208, group sum 3600");

  ghostane::WemmJointVideoAudioPlan bad;
  error.clear();
  check(!ghostane::wemm_plan_joint_video_audio(0.0, 2.0, 0.0, 2.0, 64, 360.0, 0.1, 0, &bad, &error) &&
            has(error, "tokens_per_chunk"),
        "9B joint plan rejects non-positive tokens_per_chunk");
  error.clear();
  check(!ghostane::wemm_plan_joint_video_audio(0.0, 2.0, 0.0, 2.0, 64, 360.0, 0.0, 300, &bad, &error) &&
            has(error, "second_per_window"),
        "9B joint plan rejects non-positive second_per_window");
}

void test_nfc_video_templates() {
  std::printf("\n[9B NFC-only 7-token video/joint template planning and MRoPE]\n");
  const std::vector<int> vbody = pure_video_body(4);
  const std::vector<int> vids = nfc_template(vbody);
  check(vids.size() == 13 && vids[0] == 198 && vids[1] == 248045 && vids[2] == 846 && vids[3] == 198 &&
            vids[10] == 248046 && vids[11] == 198 && vids[12] == 248077,
        "9B pure-video NFC prompt has [198,im_start,user,198] prefix + [im_end,198,embedding] suffix");
  const ghostane::WemmMediaRunPlan vexact = ghostane::plan_wemm_media_run(vids, vids.size(), false);
  check(vexact.ok && !vexact.truncated && vexact.token_ids == vids && vexact.media_blocks == 1 &&
            vexact.protected_tokens == 13 && vexact.protected_media_tokens == 6,
        "9B NFC pure-video exact-fit accepted with 4-token prefix, 6-token vision block and 3-token suffix protected");
  const ghostane::WemmMediaRunPlan vbelow = ghostane::plan_wemm_media_run(vids, 12, true);
  check(!vbelow.ok && has(vbelow.error, "never truncated") && has(vbelow.error, "13"),
        "9B NFC pure-video budget below 13 protected tokens rejected even with --allow-truncate");

  std::vector<int> vtext_body = {100, 101};
  vtext_body.insert(vtext_body.end(), vbody.begin(), vbody.end());
  vtext_body.insert(vtext_body.end(), {102, 103});
  const std::vector<int> vtext_ids = nfc_template(vtext_body);
  const ghostane::WemmMediaRunPlan vtext_trunc = ghostane::plan_wemm_media_run(vtext_ids, 16, true);
  check(vtext_trunc.ok && vtext_trunc.truncated && vtext_trunc.token_ids.size() == 16 &&
            vtext_trunc.token_ids[0] == 198 && vtext_trunc.token_ids[1] == 248045 &&
            vtext_trunc.token_ids[2] == 846 && vtext_trunc.token_ids[3] == 198 &&
            vtext_trunc.token_ids[4] == 100 && vtext_trunc.token_ids[5] == 101 &&
            vtext_trunc.token_ids[6] == 248053 && count_of(vtext_trunc.token_ids, 248057) == 4 &&
            vtext_trunc.token_ids[12] == 102 && vtext_trunc.token_ids[13] == 248046 &&
            vtext_trunc.token_ids[14] == 198 && vtext_trunc.token_ids[15] == 248077,
        "9B NFC video with trailing text truncates only ordinary text, preserving the 4-token prefix, vision block and 3-token suffix");

  const std::vector<int> jbody = joint_body(4, 3);
  const std::vector<int> jids = nfc_template(jbody);
  const ghostane::WemmMediaRunPlan jexact = ghostane::plan_wemm_media_run(jids, jids.size(), false);
  check(jexact.ok && !jexact.truncated && jexact.token_ids == jids &&
            count_of(jexact.token_ids, 248057) == 4 && count_of(jexact.token_ids, 248076) == 3 &&
            jexact.token_ids.front() == 198 && jexact.token_ids[jexact.token_ids.size() - 3] == 248046 &&
            jexact.token_ids[jexact.token_ids.size() - 2] == 198 && jexact.token_ids.back() == 248077,
        "9B NFC joint video+audio exact-fit accepted with video_pad*4 + audio_pad*3 inside the vision block and NFC suffix preserved");

  std::vector<int> jtext_body = {100, 101};
  jtext_body.insert(jtext_body.end(), jbody.begin(), jbody.end());
  jtext_body.insert(jtext_body.end(), {102, 103});
  const std::vector<int> jtext_ids = nfc_template(jtext_body);
  const ghostane::WemmMediaRunPlan jtext_trunc = ghostane::plan_wemm_media_run(jtext_ids, jtext_ids.size() - 2, true);
  check(jtext_trunc.ok && jtext_trunc.truncated &&
            count_of(jtext_trunc.token_ids, 248057) == 4 && count_of(jtext_trunc.token_ids, 248076) == 3 &&
            jtext_trunc.token_ids.front() == 198 && jtext_trunc.token_ids.back() == 248077 &&
            jtext_trunc.token_ids[jtext_trunc.token_ids.size() - 3] == 248046,
        "9B NFC joint prompt truncation preserves nested video/audio pads and both template boundaries");

  std::vector<int> legacy_prefix_with_nfc_suffix = {248045, 846, 198};
  legacy_prefix_with_nfc_suffix.insert(legacy_prefix_with_nfc_suffix.end(), vbody.begin(), vbody.end());
  legacy_prefix_with_nfc_suffix.insert(legacy_prefix_with_nfc_suffix.end(), {248046, 198, 248077});
  const ghostane::WemmMediaRunPlan mixed_style =
      ghostane::plan_wemm_media_run(legacy_prefix_with_nfc_suffix, 64, false);
  check(!mixed_style.ok && has(mixed_style.error, "malformed"),
        "9B video prompt rejects mixed legacy prefix with NFC [im_end,198,embedding] suffix");

  std::vector<int> pt, ph, pw;
  std::string error;
  const bool vpos = ghostane::wemm_build_video_position_ids(vids, 1, 4, 4, &pt, &ph, &pw, &error);
  check(vpos && pt.size() == vids.size() && pt[0] == 0 && pt[1] == 1 && pt[2] == 2 && pt[3] == 3 &&
            pt[4] == 4 && pt[5] == 5 && ph[5] == 5 && pw[5] == 5 && pt[6] == 5 &&
            ph[6] == 5 && pw[6] == 6 && pt[7] == 5 && ph[7] == 6 && pw[7] == 5 &&
            pt[8] == 5 && ph[8] == 6 && pw[8] == 6 && pt[9] == 7 && pt[12] == 10,
        "9B NFC pure-video MRoPE positions include the 4-token prefix before the video block (grid starts at index 5, text resumes at 7)");

  pt.clear();
  ph.clear();
  pw.clear();
  error.clear();
  const bool jpos = ghostane::wemm_build_video_audio_position_ids(jids, 1, 4, 4, {3}, &pt, &ph, &pw, &error);
  // indices: 0..3 NFC prefix, 4 outer vision_start, 5..10 timestamp, 11 inner
  // vision_start, 12..15 video_pad, 16..18 audio_pad, 19 inner vision_end,
  // 20 outer vision_end, 21..23 NFC suffix.
  check(jpos && jids.size() == 24 && pt.size() == 24 && pt[0] == 0 && pt[3] == 3 &&
            pt[12] == 12 && ph[12] == 12 && pw[12] == 12 && pt[15] == 12 && ph[15] == 13 &&
            pw[15] == 13 && pt[16] == 14 && ph[16] == 14 && pw[16] == 14 && pt[18] == 16 &&
            pt[19] == 17 && pt[20] == 18 && pt[21] == 19 && pt[23] == 21,
        "9B NFC joint MRoPE positions start the video grid at index 12 after outer/timestamp/inner markers and keep audio pads sequential at 14..16");
}

void test_real_decode(const std::string &pure_dir, const std::string &va_dir) {
  std::printf("\n[9B native decode: frame order/PTS timestamps and optional audio track]\n");
  struct PureCase {
    std::string label;
    std::string path;
    int source_frames;
    double source_fps;
    double duration;
    std::vector<int> indices;
    std::vector<double> timestamps;
  };
  const std::vector<PureCase> pure_cases = {
      {"gradient 41f MP4", pure_dir + "/video_gradient_41f_64x64.mp4", 41, 5.0, 8.2,
       range_indices(41, 5), {0, 1, 2, 3, 4, 5, 6, 7, 8}},
      {"overflow 150f MP4", pure_dir + "/video_overflow_64f_64x64.mp4", 150, 2.0, 75.0,
       overflow_64_indices(), {}},
      {"resize 3f ProRes MOV", pure_dir + "/video_resize_3f_96x64.mov", 63, 30.0, 2.1,
       {0, 30, 60}, {0, 1, 2}},
      {"short 2f MP4", pure_dir + "/video_short_2f_64x64.mp4", 48, 24.0, 2.0,
       {0, 24}, {0, 1}},
  };
  for (const PureCase &pc : pure_cases) {
    ghostane::WemmDecodedVideo decoded;
    std::string error;
    const bool ok = ghostane::decode_wemm_video_source(pc.path, &decoded, &error);
    std::vector<double> expected_ts = pc.timestamps;
    if (expected_ts.empty()) {
      for (int idx : pc.indices) expected_ts.push_back(static_cast<double>(idx) / pc.source_fps);
    }
    check(ok && decoded.frame_indices == pc.indices && near_vec(decoded.frame_timestamps, expected_ts) &&
              decoded.metadata.total_frames == pc.source_frames &&
              near(decoded.metadata.source_fps, pc.source_fps) &&
              near(decoded.metadata.duration_seconds, pc.duration) &&
              static_cast<int>(decoded.frames.size()) == static_cast<int>(pc.indices.size()),
          "9B pure video " + pc.label + ": frames/order/timestamps match official preflight (" +
              std::to_string(pc.indices.size()) + " sampled frames): " + error);

    error.clear();
    ghostane::WemmDecodedVideoAudio rejected;
    const bool joint_ok =
        ghostane::decode_wemm_video_audio_source(pc.path, 64, 360.0, 0.1, 300, &rejected, &error);
    check(!joint_ok && has(error, "requires one video track and one audio track"),
          "9B pure video " + pc.label + " rejects use_audio_in_video=true when the clip has no audio track");
  }

  {
    const std::string no_audio = va_dir + "/video_no_audio_2s.mp4";
    ghostane::WemmDecodedVideo pure;
    std::string error;
    const bool pure_ok = ghostane::decode_wemm_video_source(no_audio, &pure, &error);
    check(pure_ok && pure.frame_indices == std::vector<int>({0, 5}) &&
              near_vec(pure.frame_timestamps, {0.0, 1.0}),
          "9B optional audio track: video_no_audio_2s.mp4 accepted on the visual-only path [0,5] @ [0,1] s: " + error);
    error.clear();
    ghostane::WemmDecodedVideoAudio rejected;
    const bool joint_ok =
        ghostane::decode_wemm_video_audio_source(no_audio, 64, 360.0, 0.1, 300, &rejected, &error);
    check(!joint_ok && has(error, "no decodable audio track") &&
              has(error, "requires one video track and one audio track"),
          "9B optional audio track: same clip rejected for use_audio_in_video=true with explicit missing-audio diagnostic");
    error.clear();
    ghostane::WemmDecodedVideo rejected_video;
    const bool audio_only = ghostane::decode_wemm_video_source(va_dir + "/audio_only_2s.m4a", &rejected_video, &error);
    check(!audio_only && has(error, "audio") && rejected_video.frame_indices.empty(),
          "9B pure video rejects an audio-only container without producing frames: " + error);
  }

  struct JointCase {
    std::string label;
    std::string path;
    std::vector<int> indices;
    std::vector<double> timestamps;
    int audio_samples;
    int chunks;
    int audio_tokens;
    int visual_tokens;
    int groups;
    int max_pixels;
    long long total_pixels;
    std::vector<int> group_tokens;
  };
  std::vector<double> long_ts;
  for (int idx : long_66_indices()) long_ts.push_back(static_cast<double>(idx));
  const std::vector<JointCase> joint_cases = {
      {"motion tone 2s PCM MOV", va_dir + "/video_motion_tone_2s.mov", {0, 5}, {0, 1}, 32000, 1, 300,
       7892, 1, 524288, 8081408LL, {300}},
      {"chord gradient 4s AAC stereo MP4", va_dir + "/video_chord_gradient_4s.mp4", {0, 8, 16, 24},
       {0, 1, 2, 3}, 64000, 1, 300, 7892, 2, 524288, 8081408LL, {20, 280}},
      {"resize odd 3s MOV", va_dir + "/video_resize_odd_3s.mov", {0, 30, 60}, {0, 1, 2}, 48000, 1, 300,
       7892, 2, 524288, 8081408LL, {20, 280}},
      {"long 66s AAC MP4", va_dir + "/video_long_66f_64x64.mp4", long_66_indices(), long_ts, 1056000, 3,
       900, 7292, 32, 233344, 7467008LL,
       {20, 21, 20, 21, 21, 20, 21, 21, 20, 21, 20, 21, 21, 20, 21, 21,
        20, 21, 20, 21, 21, 20, 21, 21, 20, 21, 20, 21, 21, 20, 21, 261}},
  };
  for (const JointCase &jc : joint_cases) {
    ghostane::WemmDecodedVideo pure;
    std::string error;
    const bool pure_ok = ghostane::decode_wemm_video_source(jc.path, &pure, &error);
    check(pure_ok && pure.frame_indices == jc.indices && near_vec(pure.frame_timestamps, jc.timestamps) &&
              static_cast<int>(pure.frames.size()) == static_cast<int>(jc.indices.size()),
          "9B same-clip visual-only " + jc.label + ": native pure decode frame order/PTS matches official preflight: " + error);

    error.clear();
    ghostane::WemmDecodedVideoAudio joint;
    const bool joint_ok =
        ghostane::decode_wemm_video_audio_source(jc.path, 64, 360.0, 0.1, 300, &joint, &error);
    const std::size_t expected_grid_t = (jc.indices.size() + 1) / 2;
    std::vector<int> groups;
    std::string group_error;
    bool group_ok = false;
    if (joint_ok) {
      group_ok = ghostane::wemm_joint_audio_group_tokens(joint.plan.audio_tokens,
                                                         static_cast<int>(expected_grid_t), joint.plan.fps,
                                                         0.1, &groups, &group_error);
    }
    check(joint_ok && joint.frame_indices == jc.indices && near_vec(joint.frame_timestamps, jc.timestamps) &&
              near_vec(joint.frame_pts, jc.timestamps) && static_cast<int>(joint.frames.size()) == static_cast<int>(jc.indices.size()) &&
              near(joint.plan.second_per_window, 0.1) && joint.plan.tokens_per_chunk == 300 &&
              static_cast<int>(joint.audio_samples.size()) == jc.audio_samples && all_finite(joint.audio_samples) &&
              joint.plan.audio_chunks == jc.chunks && joint.plan.audio_tokens == jc.audio_tokens &&
              joint.plan.visual_tokens == jc.visual_tokens && joint.plan.groups == jc.groups &&
              joint.plan.max_pixels == jc.max_pixels && joint.plan.total_pixels == jc.total_pixels &&
              group_ok && groups == jc.group_tokens,
          "9B same-clip joint " + jc.label + ": frames/order/PTS, 0.1 s/300-token geometry, audio samples, 8192 budget and audio groups match official preflight: " +
              (joint_ok ? group_error : error));
  }
}

}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <pure-videos-dir> <va-videos-dir>\n", argv[0]);
    return 2;
  }
  test_joint_geometry();
  test_nfc_video_templates();
  test_real_decode(argv[1], argv[2]);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
