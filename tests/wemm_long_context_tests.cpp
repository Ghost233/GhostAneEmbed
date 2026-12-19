// Unit tests for T24 WeMM long-context planning: -c/--ctx-size resolution,
// 64-token chunk boundaries, maximum context and explicit truncation policy.
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "wemm_long_context.h"
#include "wemm_audio.h"
#include "wemm_video.h"
#include "wemm_vision.h"

namespace {
int g_checks = 0;
int g_failures = 0;
void check(bool condition, const std::string &what) {
  ++g_checks;
  if (condition) std::printf("ok   %s\n", what.c_str());
  else { ++g_failures; std::printf("FAIL %s\n", what.c_str()); }
}
bool has(const std::string &text, const std::string &needle) {
  return text.find(needle) != std::string::npos;
}
std::vector<int> native_ids(std::size_t total) {
  std::vector<int> ids;
  ids.reserve(total);
  ids.push_back(248045);  // <|im_start|>
  ids.push_back(846);     // user
  ids.push_back(198);     // newline
  while (ids.size() + 2 < total) {
    ids.push_back(1000 + static_cast<int>(ids.size()));
  }
  ids.push_back(248046);  // <|im_end|>
  ids.push_back(248077);  // <embedding>
  return ids;
}
void test_context_resolution() {
  std::printf("\n[-c/--ctx-size resolution]\n");
  std::size_t limit = 0;
  std::string error;
  check(ghostane::resolve_wemm_context_limit(0, 32768, &limit, &error) && limit == 32768,
        "-c 0 selects the model default max_tokens 32768");
  for (const std::size_t requested : {std::size_t{5}, std::size_t{64}, std::size_t{512},
                                      std::size_t{2048}, std::size_t{8192}, std::size_t{32768}}) {
    limit = 0;
    error.clear();
    check(ghostane::resolve_wemm_context_limit(requested, 32768, &limit, &error) &&
              limit == requested,
          "-c " + std::to_string(requested) + " is accepted within the model maximum");
  }
  limit = 7;
  error.clear();
  check(!ghostane::resolve_wemm_context_limit(32769, 32768, &limit, &error) && limit == 7 &&
            has(error, "32769") && has(error, "32768") && has(error, "maximum"),
        "-c above the model max_tokens is rejected naming requested and supported maximum");
  for (const std::size_t tiny : {std::size_t{1}, std::size_t{2}, std::size_t{4}}) {
    limit = 7;
    error.clear();
    check(!ghostane::resolve_wemm_context_limit(tiny, 32768, &limit, &error) && limit == 7 &&
              has(error, "5") && has(error, "template"),
          "-c " + std::to_string(tiny) + " below the 5-token native template is rejected");
  }
  check(!ghostane::resolve_wemm_context_limit(0, 0, &limit, &error) && !error.empty(),
        "non-positive model max_tokens is rejected");
}
void test_boundaries_and_maximum() {
  std::printf("\n[chunk boundaries and maximum context]\n");
  struct Case { std::size_t tokens; std::size_t chunks; };
  const std::vector<Case> cases = {{5, 1}, {6, 1}, {64, 1}, {65, 2}, {512, 8},
                                   {2048, 32}, {8192, 128}, {32768, 512}};
  for (const Case &c : cases) {
    const std::vector<int> ids = native_ids(c.tokens);
    const ghostane::WemmTextRunPlan plan = ghostane::plan_wemm_text_run(ids, 32768, false);
    check(plan.ok && !plan.truncated && plan.original_tokens == c.tokens &&
              plan.evaluated_tokens == c.tokens && plan.context_limit == 32768 &&
              plan.chunks == c.chunks && plan.token_ids == ids,
          std::to_string(c.tokens) + " tokens: unchanged, " + std::to_string(c.chunks) +
              " chunks of at most 64 tokens");
  }
  const std::vector<int> over32768 = native_ids(32768);
  check(!ghostane::plan_wemm_text_run(over32768, 32767, false).ok,
        "32768 tokens over a configured 32767-token context is rejected");
  const ghostane::WemmTextRunPlan maxed = ghostane::plan_wemm_text_run(over32768, 32768, false);
  check(maxed.ok && maxed.chunks == 512 && maxed.evaluated_tokens == 32768,
        "exact model maximum 32768 tokens is accepted without truncation in 512 chunks");
}
void test_overlong_rejection() {
  std::printf("\n[overlong rejection without --allow-truncate]\n");
  const std::vector<int> ids = native_ids(65);
  const ghostane::WemmTextRunPlan plan = ghostane::plan_wemm_text_run(ids, 64, false);
  check(!plan.ok && !plan.truncated && plan.token_ids.empty() && plan.original_tokens == 65 &&
            plan.context_limit == 64 && has(plan.error, "too long") && has(plan.error, "65") &&
            has(plan.error, "64") && has(plan.error, "--allow-truncate"),
        "65 tokens exceeds 64: rejected naming real count, limit and --allow-truncate hint (no silent truncation)");
  const std::vector<int> at_limit = native_ids(64);
  const ghostane::WemmTextRunPlan exact = ghostane::plan_wemm_text_run(at_limit, 64, false);
  check(exact.ok && !exact.truncated && exact.evaluated_tokens == 64 && exact.token_ids == at_limit,
        "exactly 64 tokens is accepted unchanged with rejection policy");
  const ghostane::WemmTextRunPlan over_max = ghostane::plan_wemm_text_run(native_ids(32769), 32768, false);
  check(!over_max.ok && has(over_max.error, "32769") && has(over_max.error, "32768"),
        "32769 tokens over the default maximum 32768 is rejected naming both counts");
}
void test_explicit_truncation() {
  std::printf("\n[explicit --allow-truncate policy]\n");
  for (const auto &sample : std::vector<std::pair<std::size_t, std::size_t>>{{65, 64}, {512, 64},
                                                                             {2048, 512}, {2049, 512},
                                                                             {8192, 2048}, {32769, 32768}}) {
    const std::size_t original = sample.first;
    const std::size_t limit = sample.second;
    const std::vector<int> ids = native_ids(original);
    const ghostane::WemmTextRunPlan plan = ghostane::plan_wemm_text_run(ids, limit, true);
    const std::size_t prefix = ghostane::kWemmTemplatePrefixTokens;
    const std::size_t suffix = ghostane::kWemmTemplateSuffixTokens;
    const std::size_t content_keep = limit - prefix - suffix;
    std::vector<int> expected;
    expected.insert(expected.end(), ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(prefix + content_keep));
    expected.insert(expected.end(), ids.end() - static_cast<std::ptrdiff_t>(suffix), ids.end());
    const std::size_t chunks = (limit + ghostane::kWemmChunkTokens - 1) / ghostane::kWemmChunkTokens;
    check(plan.ok && plan.truncated && plan.original_tokens == original &&
              plan.evaluated_tokens == limit && plan.context_limit == limit && plan.chunks == chunks &&
              plan.token_ids == expected,
          std::to_string(original) + " -> " + std::to_string(limit) +
              ": keeps leading prefix/content and trailing <|im_end|>/<embedding>, drops tail content only");
  }
  const std::vector<int> at_limit = native_ids(2048);
  const ghostane::WemmTextRunPlan unchanged = ghostane::plan_wemm_text_run(at_limit, 2048, true);
  check(unchanged.ok && !unchanged.truncated && unchanged.token_ids == at_limit &&
            unchanged.original_tokens == 2048 && unchanged.evaluated_tokens == 2048,
        "input already within context is unchanged (truncated=false) even when --allow-truncate is on");
  const std::vector<int> minimum = native_ids(6);
  const ghostane::WemmTextRunPlan bare = ghostane::plan_wemm_text_run(minimum, 5, true);
  check(bare.ok && bare.truncated && bare.evaluated_tokens == 5 && bare.token_ids.size() == 5 &&
            bare.token_ids[0] == 248045 && bare.token_ids[1] == 846 && bare.token_ids[2] == 198 &&
            bare.token_ids[3] == 248046 && bare.token_ids[4] == 248077 && bare.chunks == 1,
        "-c 5 --allow-truncate can drop all content while preserving template prefix and <|im_end|>/<embedding>");
  const ghostane::WemmTextRunPlan too_small = ghostane::plan_wemm_text_run(native_ids(6), 4, true);
  check(!too_small.ok && has(too_small.error, "5") && has(too_small.error, "template"),
        "context below the 5 protected template tokens stays rejected even with --allow-truncate");
  const ghostane::WemmTextRunPlan empty = ghostane::plan_wemm_text_run({}, 64, true);
  check(!empty.ok && has(empty.error, "no tokens"), "empty token sequence is rejected");
}

// T54a2: rendered multimodal prompts share one context budget. Template
// prefix/suffix and every balanced media marker block are protected; explicit
// truncation drops only ordinary text tokens from the tail.
std::vector<int> with_template(const std::vector<int>& body) {
  std::vector<int> ids = {248045, 846, 198};
  ids.insert(ids.end(), body.begin(), body.end());
  ids.push_back(248046);
  ids.push_back(248077);
  return ids;
}

void append_image_block(std::vector<int>& ids, int pads) {
  ids.push_back(248053);  // <|vision_start|>
  for (int i = 0; i < pads; ++i) ids.push_back(248056);  // <|image_pad|>
  ids.push_back(248054);  // <|vision_end|>
}

void append_audio_block(std::vector<int>& ids, int pads) {
  ids.push_back(248070);  // <|audio_start|>
  ids.insert(ids.end(), {27, 15, 13, 20, 6283, 29});  // <0.0 seconds>
  for (int i = 0; i < pads; ++i) ids.push_back(248076);  // <|audio_pad|>
  ids.push_back(248071);  // <|audio_end|>
}

void append_video_block(std::vector<int>& ids, int blocks, int pads_per_block) {
  ids.push_back(248053);  // outer <|vision_start|>
  for (int b = 0; b < blocks; ++b) {
    ids.insert(ids.end(), {27, 15, 13, 20, 6283, 29});  // timestamp text
    ids.push_back(248053);  // inner <|vision_start|>
    for (int i = 0; i < pads_per_block; ++i) ids.push_back(248057);  // <|video_pad|>
    if (b == 0) {
      // Joint video+audio prompt: audio pads of each temporal block follow
      // that block's video pads inside the same <|vision_start|>..<|vision_end|>.
    }
    ids.push_back(248054);  // inner <|vision_end|>
  }
  ids.push_back(248054);  // outer <|vision_end|>
}

void append_joint_block(std::vector<int>& ids, int blocks, int video_pads, int audio_pads) {
  ids.push_back(248053);  // outer <|vision_start|>
  for (int b = 0; b < blocks; ++b) {
    ids.insert(ids.end(), {27, 15, 13, 20, 6283, 29});
    ids.push_back(248053);  // inner <|vision_start|>
    for (int i = 0; i < video_pads; ++i) ids.push_back(248057);
    for (int i = 0; i < audio_pads; ++i) ids.push_back(248076);
    ids.push_back(248054);
  }
  ids.push_back(248054);
}

std::size_t count_of(const std::vector<int>& ids, int value) {
  std::size_t count = 0;
  for (const int id : ids) if (id == value) ++count;
  return count;
}

void test_media_exact_fit_and_overlimit() {
  std::printf("\n[T54a2 WeMM multimodal exact fit and over-limit diagnostics]\n");
  std::vector<int> body = {100, 101};
  append_image_block(body, 4);
  body.push_back(102);
  append_audio_block(body, 6);
  body.insert(body.end(), {103, 104, 105});
  const std::vector<int> ids = with_template(body);
  // prefix 3 + text 2 + image 6 + text 1 + audio 14 + text 3 + suffix 2 = 31.
  check(ids.size() == 31, "synthetic interleaved image+audio prompt has 31 tokens");
  const ghostane::WemmMediaRunPlan exact = ghostane::plan_wemm_media_run(ids, ids.size(), false);
  check(exact.ok && !exact.truncated && exact.original_tokens == 31 && exact.evaluated_tokens == 31 &&
            exact.context_limit == 31 && exact.text_tokens_dropped == 0 && exact.chunks == 1 &&
            exact.token_ids == ids,
        "exactly full 31-token image+audio prompt is accepted unchanged in one 64-token chunk");
  const ghostane::WemmMediaRunPlan over = ghostane::plan_wemm_media_run(ids, 30, false);
  check(!over.ok && !over.truncated && over.token_ids.empty() && over.original_tokens == 31 &&
            over.context_limit == 30 && has(over.error, "too long") && has(over.error, "31") &&
            has(over.error, "30") && has(over.error, "--allow-truncate") &&
            has(over.error, "never truncated") && has(over.error, "media"),
        "one token over 30 is rejected with HTTP-400 budget diagnostics naming counts, media protection and --allow-truncate");
  const ghostane::WemmMediaRunPlan under = ghostane::plan_wemm_media_run(ids, 31, true);
  check(under.ok && !under.truncated && under.token_ids == ids && under.text_tokens_dropped == 0,
        "--allow-truncate leaves an exactly fitting multimodal prompt unchanged");
}

void test_media_explicit_truncation_and_protection() {
  std::printf("\n[T54a2 WeMM multimodal explicit truncation keeps paired media blocks]\n");
  std::vector<int> body = {100, 101};
  append_image_block(body, 4);
  body.push_back(102);
  append_audio_block(body, 6);
  body.insert(body.end(), {103, 104, 105});
  const std::vector<int> ids = with_template(body);
  const std::size_t protected_tokens = 3 + 6 + 14 + 2;  // template 5 + image block 6 + audio block 14
  const ghostane::WemmMediaRunPlan drop3 = ghostane::plan_wemm_media_run(ids, 28, true);
  std::vector<int> expected_body = {100, 101};
  append_image_block(expected_body, 4);
  expected_body.push_back(102);
  append_audio_block(expected_body, 6);
  const std::vector<int> expected = with_template(expected_body);
  check(drop3.ok && drop3.truncated && drop3.original_tokens == 31 && drop3.evaluated_tokens == 28 &&
            drop3.text_tokens_dropped == 3 && drop3.chunks == 1 && drop3.token_ids == expected,
        "-c 28 --allow-truncate drops three trailing text tokens after the audio block and preserves every marker/pad");
  const ghostane::WemmMediaRunPlan drop5 = ghostane::plan_wemm_media_run(ids, 26, true);
  std::vector<int> expected_body5 = {100};
  append_image_block(expected_body5, 4);
  append_audio_block(expected_body5, 6);
  const std::vector<int> expected5 = with_template(expected_body5);
  check(drop5.ok && drop5.truncated && drop5.evaluated_tokens == 26 && drop5.text_tokens_dropped == 5 &&
            drop5.token_ids == expected5,
        "-c 26 --allow-truncate removes right-to-left text around media without splitting either media block");
  const ghostane::WemmMediaRunPlan bare = ghostane::plan_wemm_media_run(ids, protected_tokens, true);
  std::vector<int> expected_bare_body;
  append_image_block(expected_bare_body, 4);
  append_audio_block(expected_bare_body, 6);
  check(bare.ok && bare.truncated && bare.evaluated_tokens == protected_tokens &&
            bare.text_tokens_dropped == ids.size() - protected_tokens &&
            bare.token_ids == with_template(expected_bare_body) &&
            count_of(bare.token_ids, 248053) == 1 && count_of(bare.token_ids, 248054) == 1 &&
            count_of(bare.token_ids, 248070) == 1 && count_of(bare.token_ids, 248071) == 1 &&
            count_of(bare.token_ids, 248076) == 6,
        "truncation down to protected rows keeps template prefix/suffix and complete image/audio marker pairs");
  const ghostane::WemmMediaRunPlan impossible = ghostane::plan_wemm_media_run(ids, protected_tokens - 1, true);
  check(!impossible.ok && impossible.token_ids.empty() && has(impossible.error, "never truncated") &&
            has(impossible.error, std::to_string(protected_tokens)) && has(impossible.error, "media") &&
            has(impossible.error, std::to_string(protected_tokens - 1)),
        "budget below protected template + media blocks is rejected naming protected rows and never truncating media");
  const ghostane::WemmMediaRunPlan chunks65 = ghostane::plan_wemm_media_run(with_template([&] {
      std::vector<int> long_body(60, 100);
      append_image_block(long_body, 4);
      return long_body;
    }()), 65, true);
  check(chunks65.ok && chunks65.truncated && chunks65.evaluated_tokens == 65 && chunks65.chunks == 2,
        "truncated 65-token multimodal sequence still reports two 64-token ANE chunks");
}

void test_media_video_and_joint_layouts() {
  std::printf("\n[T54a2 WeMM nested video and joint video-audio protection]\n");
  std::vector<int> video_body = {100, 101, 102};
  append_video_block(video_body, 2, 4);
  video_body.insert(video_body.end(), {103, 104});
  const std::vector<int> video_ids = with_template(video_body);
  check(ghostane::wemm_build_video_position_ids(video_ids, 2, 4, 4, nullptr, nullptr, nullptr, nullptr),
        "synthetic nested video prompt is structurally valid for position planning");
  const ghostane::WemmMediaRunPlan exact_video =
      ghostane::plan_wemm_media_run(video_ids, video_ids.size(), false);
  check(exact_video.ok && !exact_video.truncated && exact_video.token_ids == video_ids,
        "exact-fit nested video prompt (outer + per-block vision markers) is accepted unchanged");
  const ghostane::WemmMediaRunPlan trunc_video =
      ghostane::plan_wemm_media_run(video_ids, video_ids.size() - 3, true);
  std::vector<int> expected_video_body = {100, 101};
  append_video_block(expected_video_body, 2, 4);
  check(trunc_video.ok && trunc_video.truncated && trunc_video.token_ids == with_template(expected_video_body) &&
            count_of(trunc_video.token_ids, 248053) == 3 && count_of(trunc_video.token_ids, 248054) == 3 &&
            count_of(trunc_video.token_ids, 248057) == 8,
        "explicit truncation drops trailing text after the nested video block and the rightmost preceding text token only");
  std::vector<int> video_only_body;
  append_video_block(video_only_body, 2, 4);
  const std::size_t video_block_tokens = video_only_body.size();
  const ghostane::WemmMediaRunPlan bare_video =
      ghostane::plan_wemm_media_run(video_ids, 5 + video_block_tokens, true);
  check(bare_video.ok && bare_video.truncated && bare_video.token_ids == with_template(video_only_body),
        "video truncation down to protected rows preserves outer and per-block vision marker pairs");
  const ghostane::WemmMediaRunPlan impossible_video =
      ghostane::plan_wemm_media_run(video_ids, 5 + video_block_tokens - 1, true);
  check(!impossible_video.ok && has(impossible_video.error, "never truncated") &&
            has(impossible_video.error, std::to_string(5 + video_block_tokens)),
        "video budget one below template + video blocks is rejected without splitting nested markers");

  std::vector<int> joint_body = {110, 111};
  append_joint_block(joint_body, 2, 4, 2);
  joint_body.push_back(112);
  const std::vector<int> joint_ids = with_template(joint_body);
  check(ghostane::wemm_build_video_audio_position_ids(joint_ids, 2, 4, 4, {2, 2}, nullptr, nullptr, nullptr,
                                                      nullptr),
        "synthetic joint video-audio prompt is structurally valid for position planning");
  const ghostane::WemmMediaRunPlan exact_joint =
      ghostane::plan_wemm_media_run(joint_ids, joint_ids.size(), false);
  check(exact_joint.ok && !exact_joint.truncated && exact_joint.token_ids == joint_ids,
        "exact-fit joint video-audio prompt accepts audio pads nested inside vision blocks");
  std::vector<int> joint_block;
  append_joint_block(joint_block, 2, 4, 2);
  std::vector<int> expected_joint_tail = {110, 111};
  expected_joint_tail.insert(expected_joint_tail.end(), joint_block.begin(), joint_block.end());
  const ghostane::WemmMediaRunPlan trunc_tail =
      ghostane::plan_wemm_media_run(joint_ids, joint_ids.size() - 1, true);
  check(trunc_tail.ok && trunc_tail.truncated && trunc_tail.token_ids == with_template(expected_joint_tail),
        "joint video-audio -1 token drops only the trailing text token and keeps both nested audio groups");
  std::vector<int> expected_joint_body = joint_block;
  const ghostane::WemmMediaRunPlan deep_joint =
      ghostane::plan_wemm_media_run(joint_ids, 5 + expected_joint_body.size(), true);
  const std::size_t joint_protected = 5 + joint_block.size();
  check(joint_protected == 35 && deep_joint.ok && deep_joint.truncated &&
            deep_joint.token_ids == with_template(expected_joint_body) &&
            count_of(deep_joint.token_ids, 248057) == 8 && count_of(deep_joint.token_ids, 248076) == 4 &&
            count_of(deep_joint.token_ids, 248053) == 3 && count_of(deep_joint.token_ids, 248054) == 3,
        "joint video-audio truncation drops ordinary text only and keeps every nested video/audio pad and marker pair");
  const ghostane::WemmMediaRunPlan impossible_joint =
      ghostane::plan_wemm_media_run(joint_ids, joint_protected - 1, true);
  check(!impossible_joint.ok && has(impossible_joint.error, "never truncated") &&
            has(impossible_joint.error, std::to_string(joint_protected)),
        "joint video-audio budget below protected template + nested blocks is rejected");
}

void test_media_marker_pairing_rejections() {
  std::printf("\n[T54a2 WeMM multimodal marker pairing validation]\n");
  std::vector<int> body = {100};
  append_image_block(body, 4);
  const std::vector<int> valid = with_template(body);
  auto mutate = [&](std::vector<int> ids) { return ghostane::plan_wemm_media_run(ids, 64, false); };
  std::vector<int> missing_end = {248045, 846, 198, 100, 248053, 248056, 248056, 248056, 248056, 248046, 248077};
  const auto r1 = mutate(missing_end);
  check(!r1.ok && has(r1.error, "vision_end") && has(r1.error, "pair"),
        "unclosed <|vision_start|> rejected as broken media marker pairing");
  std::vector<int> stray_end = valid;
  stray_end.insert(stray_end.begin() + 4, 248054);
  const auto r2 = mutate(stray_end);
  check(!r2.ok && has(r2.error, "vision_end"), "unmatched <|vision_end|> rejected");
  std::vector<int> empty_block = {248045, 846, 198, 100, 248053, 248054, 248046, 248077};
  const auto r3 = mutate(empty_block);
  check(!r3.ok && has(r3.error, "no media pad"), "empty vision block without any media pad token rejected");
  std::vector<int> stray_pad = {248045, 846, 198, 100, 248056, 248046, 248077};
  const auto r4 = mutate(stray_pad);
  check(!r4.ok && has(r4.error, "image_pad") && has(r4.error, "outside"),
        "<|image_pad|> outside a paired vision block rejected");
  std::vector<int> stray_audio_pad = {248045, 846, 198, 100, 248070, 248056, 248071, 248046, 248077};
  const auto r5 = mutate(stray_audio_pad);
  check(!r5.ok && has(r5.error, "image_pad"), "image_pad mixed into audio block rejected");
  std::vector<int> stray_ap = {248045, 846, 198, 100, 248076, 248046, 248077};
  const auto r6 = mutate(stray_ap);
  check(!r6.ok && has(r6.error, "audio_pad") && has(r6.error, "outside"),
        "stray <|audio_pad|> outside vision/audio block rejected");
  std::vector<int> cross = {248045, 846, 198, 248070, 248053, 248056, 248054, 248071, 248046, 248077};
  const auto r7 = mutate(cross);
  check(!r7.ok && has(r7.error, "nested"), "cross-nested vision block inside audio block rejected");
  std::vector<int> empty_audio = {248045, 846, 198, 248070, 248071, 248046, 248077};
  const auto r8 = mutate(empty_audio);
  check(!r8.ok && has(r8.error, "no audio pad"), "empty audio block rejected");
  const auto r9 = mutate({248045, 846, 198, 100, 101, 248046, 248077});
  check(!r9.ok && has(r9.error, "no paired media"), "multimodal planner rejects template with no media markers");
  const auto r10 = mutate({248045, 846, 198, 100, 248046});
  check(!r10.ok && has(r10.error, "template"), "malformed template suffix rejected");
  const auto r11 = ghostane::plan_wemm_media_run(valid, 4, true);
  check(!r11.ok && has(r11.error, "5") && has(r11.error, "template"),
        "context limit below protected 5-token template rejected");
  const auto r12 = ghostane::plan_wemm_media_run({}, 64, true);
  check(!r12.ok && has(r12.error, "no tokens"), "empty multimodal sequence rejected");
}
void test_media_leading_two_token_prefix() {
  std::printf("\n[T54a2 WeMM media-only / media-first 2-token prefix]\n");
  // Official Qwen added_tokens lstrip=true absorbs newline before a leading
  // <|vision_start|> or <|audio_start|> marker (head: [248045, 846, 248053|248070]).
  std::vector<int> bare_video = {248045, 846};
  append_video_block(bare_video, 2, 2);
  bare_video.push_back(248046);
  bare_video.push_back(248077);
  const auto bv = ghostane::plan_wemm_media_run(bare_video, bare_video.size(), false);
  check(bv.ok && !bv.truncated && bv.media_blocks == 3 && bv.protected_tokens == bare_video.size() &&
            bv.token_ids == bare_video,
        "bare nested video with 2-token <|im_start|>user prefix passes exact-fit unchanged");

  std::vector<int> bare_audio = {248045, 846};
  append_audio_block(bare_audio, 6);
  bare_audio.push_back(248046);
  bare_audio.push_back(248077);
  const auto ba = ghostane::plan_wemm_media_run(bare_audio, bare_audio.size(), false);
  check(ba.ok && !ba.truncated && ba.media_blocks == 1 && ba.protected_tokens == bare_audio.size() &&
            ba.token_ids == bare_audio,
        "bare audio with 2-token <|im_start|>user prefix passes exact-fit unchanged");

  // Media-first + trailing text drops all trailing text back to exact bare video.
  std::vector<int> video_first = {248045, 846};
  append_video_block(video_first, 2, 2);
  video_first.push_back(301);
  video_first.push_back(302);
  video_first.push_back(248046);
  video_first.push_back(248077);
  const auto vf_trunc = ghostane::plan_wemm_media_run(video_first, bare_video.size(), true);
  check(vf_trunc.ok && vf_trunc.truncated && vf_trunc.text_tokens_dropped == 2 &&
            vf_trunc.token_ids == bare_video,
        "media-first video with trailing text truncates exactly to bare 2-token-prefix video");
  const auto vf_reject = ghostane::plan_wemm_media_run(video_first, bare_video.size() - 1, true);
  check(!vf_reject.ok && has(vf_reject.error, "never truncated"),
        "media-first video one below protected count is rejected even with --allow-truncate");

  // Missing newline before ordinary text remains malformed.
  std::vector<int> bad_prefix = {248045, 846, 100};
  append_image_block(bad_prefix, 4);
  bad_prefix.push_back(248046);
  bad_prefix.push_back(248077);
  const auto bp = ghostane::plan_wemm_media_run(bad_prefix, 64, false);
  check(!bp.ok && has(bp.error, "malformed"),
        "2-token prefix followed by ordinary text (not media marker) is rejected");
}
}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_context_resolution();
  test_boundaries_and_maximum();
  test_overlong_rejection();
  test_explicit_truncation();
  test_media_exact_fit_and_overlimit();
  test_media_explicit_truncation_and_protection();
  test_media_video_and_joint_layouts();
  test_media_marker_pairing_rejections();
  test_media_leading_two_token_prefix();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
