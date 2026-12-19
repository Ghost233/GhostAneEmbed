// Unit tests for T38 shared media context planning: one context budget counts
// text tokens, special markers and media soft tokens; bucket routing follows
// the same length-bucket table as text; explicit truncation removes only
// unprotected text tokens and never splits media soft tokens or marker pairs.
// Pure C++: no Core ML or model assets required.

#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>

#include "gemma_media_context.h"
#include "gemma_text_buckets.h"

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

bool contains(const std::string &text, const std::string &needle) {
  return text.find(needle) != std::string::npos;
}

std::vector<ghostane::GemmaTextBucket> all_buckets() {
  std::vector<std::string> names;
  for (const auto &bucket : ghostane::gemma_known_text_buckets()) names.push_back(bucket.function);
  return ghostane::gemma_available_text_buckets(names);
}

constexpr int64_t kBos = 2;
constexpr int64_t kEos = 1;
using ghostane::GemmaMediaKind;
using ghostane::GemmaMediaGeometry;

GemmaMediaGeometry image_geometry(int soft) {
  return GemmaMediaGeometry{GemmaMediaKind::kImage, soft, 1};
}
GemmaMediaGeometry audio_geometry(int soft) {
  return GemmaMediaGeometry{GemmaMediaKind::kAudio, soft, 1};
}
GemmaMediaGeometry video_geometry(int frames, int soft_per_frame) {
  return GemmaMediaGeometry{GemmaMediaKind::kVideo, soft_per_frame, frames};
}

std::size_t count_id(const std::vector<int64_t> &ids, int64_t id) {
  std::size_t n = 0;
  for (const int64_t value : ids) {
    if (value == id) ++n;
  }
  return n;
}

void test_geometry_and_placeholder_identity() {
  std::printf("\n[media geometry and special-marker identity]\n");
  check(ghostane::kGemmaImagePlaceholderTokenId == 258880 && ghostane::kGemmaImageBeginTokenId == 255999 &&
            ghostane::kGemmaImageEndTokenId == 258882,
        "image placeholder 258880 expands between <|image> 255999 and <image|> 258882");
  check(ghostane::kGemmaAudioPlaceholderTokenId == 258881 && ghostane::kGemmaAudioBeginTokenId == 256000 &&
            ghostane::kGemmaAudioEndTokenId == 258883,
        "audio placeholder 258881 expands between <|audio> 256000 and <audio|> 258883");
  check(ghostane::kGemmaVideoPlaceholderTokenId == 258884, "video placeholder 258884 is the shared video marker");
  check(ghostane::gemma_media_placeholder_token_id(GemmaMediaKind::kImage) == 258880 &&
            ghostane::gemma_media_placeholder_token_id(GemmaMediaKind::kAudio) == 258881 &&
            ghostane::gemma_media_placeholder_token_id(GemmaMediaKind::kVideo) == 258884,
        "media kind maps to its placeholder token id");
  check(ghostane::gemma_media_expanded_rows(image_geometry(256)) == 258,
        "image 256 soft tokens expand to 256 + begin + end = 258 rows");
  check(ghostane::gemma_media_expanded_rows(audio_geometry(20)) == 22,
        "audio 20 valid soft tokens expand to 20 + begin + end = 22 rows");
  check(ghostane::gemma_media_expanded_rows(video_geometry(2, 135)) == 274,
        "video 2 frames x 135 soft tokens expand to 2 * (135 + 2) = 274 rows");
}

void test_exact_fit_and_overlimit() {
  std::printf("\n[exact fit, over-limit rejection and explicit truncation]\n");
  const auto buckets = all_buckets();
  const std::vector<int64_t> ids = {kBos, 100, ghostane::kGemmaImagePlaceholderTokenId, 101, 102, kEos};
  const std::vector<GemmaMediaGeometry> media = {image_geometry(256)};
  // 6 tokens - 1 placeholder + 258 expansion = 263 evaluated rows.
  const auto exact = ghostane::plan_gemma_shared_context(buckets, 263, false, ids, media);
  check(exact.ok && !exact.truncated && exact.original_rows == 263 && exact.evaluated_rows == 263 &&
            exact.bucket.function == "embed_512" && exact.evaluated_token_ids == ids,
        "exactly full shared context (263 = text + markers + image soft tokens) is accepted in embed_512");
  const auto over = ghostane::plan_gemma_shared_context(buckets, 262, false, ids, media);
  check(!over.ok && contains(over.error, "too long") && contains(over.error, "263") && contains(over.error, "262") &&
            contains(over.error, "--allow-truncate") && contains(over.error, "media"),
        "one row over the context limit is rejected with real count, limit, media protection and --allow-truncate hint");
  const auto trunc = ghostane::plan_gemma_shared_context(buckets, 261, true, ids, media);
  const std::vector<int64_t> expected = {kBos, 100, ghostane::kGemmaImagePlaceholderTokenId, kEos};
  check(trunc.ok && trunc.truncated && trunc.original_rows == 263 && trunc.evaluated_rows == 261 &&
            trunc.text_rows_dropped == 2 && trunc.bucket.function == "embed_512" && trunc.evaluated_token_ids == expected,
        "--allow-truncate removes two trailing text tokens, keeps bos/eos and the paired image block");
  check(trunc.ok && count_id(trunc.evaluated_token_ids, ghostane::kGemmaImagePlaceholderTokenId) == 1,
        "truncated sequence still carries exactly one image placeholder to expand with all 256 soft tokens");
  const auto under = ghostane::plan_gemma_shared_context(buckets, 263, true, ids, media);
  check(under.ok && !under.truncated && under.text_rows_dropped == 0,
        "--allow-truncate does not truncate an input already within context");
  const auto impossible = ghostane::plan_gemma_shared_context(buckets, 259, true, ids, media);
  check(!impossible.ok && contains(impossible.error, "260") && contains(impossible.error, "259") &&
            contains(impossible.error, "never truncated") && contains(impossible.error, "media soft tokens"),
        "budget below bos/eos plus protected image block (+2 markers) is rejected: media soft tokens are never truncated");
  const auto exact_protected = ghostane::plan_gemma_shared_context(buckets, 260, true, ids, media);
  check(exact_protected.ok && exact_protected.truncated && exact_protected.evaluated_rows == 260 &&
            exact_protected.text_rows_dropped == 3 &&
            exact_protected.evaluated_token_ids == std::vector<int64_t>({kBos, ghostane::kGemmaImagePlaceholderTokenId, kEos}),
        "allow-truncate can drop every text token so protected bos/eos + image block exactly fills 260 rows");
}

void test_mixed_modality_single_context() {
  std::printf("\n[mixed image + audio + video share one context and one bucket routing]\n");
  const auto buckets = all_buckets();
  const std::vector<int64_t> ids = {kBos, 100, 101, 102, 103, 104, 105,
                                    ghostane::kGemmaImagePlaceholderTokenId,
                                    106, 107, 108,
                                    ghostane::kGemmaAudioPlaceholderTokenId,
                                    109, 110, 111,
                                    ghostane::kGemmaVideoPlaceholderTokenId,
                                    112, 113, 114, kEos};
  const std::vector<GemmaMediaGeometry> media = {image_geometry(256), audio_geometry(20), video_geometry(2, 135)};
  // 20 tokens - 3 placeholders + 258 + 22 + 274 = 571 rows.
  const auto exact = ghostane::plan_gemma_shared_context(buckets, 571, false, ids, media);
  check(exact.ok && !exact.truncated && exact.original_rows == 571 && exact.evaluated_rows == 571 &&
            exact.bucket.function == "embed_768",
        "image + audio + video + text = 571 rows accepted exactly and routed to embed_768");
  const auto over = ghostane::plan_gemma_shared_context(buckets, 570, false, ids, media);
  check(!over.ok && contains(over.error, "571") && contains(over.error, "570"),
        "571 rows under -c 570 is rejected with HTTP-400 policy diagnostics");
  const auto trunc = ghostane::plan_gemma_shared_context(buckets, 568, true, ids, media);
  const std::vector<int64_t> expected = {kBos, 100, 101, 102, 103, 104, 105,
                                         ghostane::kGemmaImagePlaceholderTokenId,
                                         106, 107, 108,
                                         ghostane::kGemmaAudioPlaceholderTokenId,
                                         109, 110, 111,
                                         ghostane::kGemmaVideoPlaceholderTokenId, kEos};
  check(trunc.ok && trunc.truncated && trunc.original_rows == 571 && trunc.evaluated_rows == 568 &&
            trunc.text_rows_dropped == 3 && trunc.bucket.function == "embed_768" && trunc.evaluated_token_ids == expected,
        "mixed explicit truncation drops only the trailing three text tokens; all three media blocks and markers remain paired");
  const auto trunc_across = ghostane::plan_gemma_shared_context(buckets, 558, true, ids, media);
  const std::vector<int64_t> expected_across = {kBos, 100, 101,
                                                ghostane::kGemmaImagePlaceholderTokenId,
                                                ghostane::kGemmaAudioPlaceholderTokenId,
                                                ghostane::kGemmaVideoPlaceholderTokenId, kEos};
  check(trunc_across.ok && trunc_across.truncated && trunc_across.evaluated_rows == 558 &&
            trunc_across.text_rows_dropped == 13 && trunc_across.evaluated_token_ids == expected_across,
        "deeper truncation removes text from both sides of media while preserving the early prefix and every media block");
  check(trunc_across.ok && count_id(trunc_across.evaluated_token_ids, ghostane::kGemmaImagePlaceholderTokenId) == 1 &&
            count_id(trunc_across.evaluated_token_ids, ghostane::kGemmaAudioPlaceholderTokenId) == 1 &&
            count_id(trunc_across.evaluated_token_ids, ghostane::kGemmaVideoPlaceholderTokenId) == 1,
        "truncated mixed prompt preserves one placeholder per modality for full paired expansion");
}

void test_bucket_routing_up_to_8192() {
  std::printf("\n[shared media context routes through the same buckets up to 8192]\n");
  const auto buckets = all_buckets();
  const std::vector<int64_t> ids = {kBos, ghostane::kGemmaAudioPlaceholderTokenId, kEos};
  const std::vector<std::pair<int, std::string>> cases = {
      {60, "embed_64"},        {61, "embed_128"},       {252, "embed_256"},     {253, "embed_512"},
      {509, "embed_768"},      {765, "embed_1024"},     {1021, "embed_1280"},   {1277, "winp1536_b512"},
      {1533, "winp2048_b512"}, {2045, "winl3072_b512"}, {3069, "winl4096_b512"}, {6140, "winl6144_b512"},
      {8188, "winl8192_b512"},
  };
  for (const auto &c : cases) {
    const std::size_t rows = static_cast<std::size_t>(c.first) + 4;
    const auto plan = ghostane::plan_gemma_shared_context(buckets, 8192, false, ids, {audio_geometry(c.first)});
    check(plan.ok && plan.original_rows == rows && plan.bucket.function == c.second,
          "audio soft=" + std::to_string(c.first) + " -> " + std::to_string(rows) + " rows -> " + c.second);
  }
  const auto over8192 = ghostane::plan_gemma_shared_context(buckets, 8192, false, ids, {audio_geometry(8189)});
  check(!over8192.ok && contains(over8192.error, "8193") && contains(over8192.error, "8192"),
        "8193 evaluated rows exceeds model maximum 8192 and is rejected");
  const auto trunc8192 = ghostane::plan_gemma_shared_context(buckets, 8192, true, ids, {audio_geometry(8189)});
  check(!trunc8192.ok && contains(trunc8192.error, "never truncated"),
        "8193 protected media rows remain rejected under --allow-truncate: no silent media truncation");
  const auto explicit_ctx = ghostane::plan_gemma_shared_context(buckets, 512, false, ids, {audio_geometry(253)});
  check(explicit_ctx.ok && explicit_ctx.bucket.function == "embed_512" &&
            explicit_ctx.evaluated_rows == 257 && explicit_ctx.context_limit == 512,
        "-c 512 accepts 257 shared rows and selects embed_512");
  const auto ctx300 = ghostane::plan_gemma_shared_context(buckets, 300, false, ids, {audio_geometry(253)});
  check(ctx300.ok && ctx300.bucket.function == "embed_512",
        "-c 300 uses smallest available covering bucket embed_512 even though bucket size > context limit");
}

void test_placeholder_pairing_validation() {
  std::printf("\n[placeholder/media pairing diagnostics]\n");
  const auto buckets = all_buckets();
  const auto media = std::vector<GemmaMediaGeometry>{image_geometry(256)};
  const auto missing = ghostane::plan_gemma_shared_context(buckets, 8192, false, {kBos, 100, kEos}, media);
  check(!missing.ok && contains(missing.error, "exactly one") && contains(missing.error, "<|image|>") &&
            contains(missing.error, "found 0"),
        "image input without <|image|> placeholder rejected naming marker and found 0");
  const auto duplicate = ghostane::plan_gemma_shared_context(
      buckets, 8192, false,
      {kBos, ghostane::kGemmaImagePlaceholderTokenId, 100, ghostane::kGemmaImagePlaceholderTokenId, kEos}, media);
  check(!duplicate.ok && contains(duplicate.error, "exactly one") && contains(duplicate.error, "found 2"),
        "two image placeholders with one image rejected naming found 2");
  const auto absent = ghostane::plan_gemma_shared_context(
      buckets, 8192, false, {kBos, ghostane::kGemmaImagePlaceholderTokenId, ghostane::kGemmaAudioPlaceholderTokenId, kEos},
      media);
  check(!absent.ok && contains(absent.error, "<|audio|>") && contains(absent.error, "no audio input"),
        "audio placeholder without audio input is rejected explicitly");
  const auto bad_geometry = ghostane::plan_gemma_shared_context(
      buckets, 8192, false, {kBos, ghostane::kGemmaImagePlaceholderTokenId, kEos}, {image_geometry(0)});
  check(!bad_geometry.ok && contains(bad_geometry.error, "soft tokens"),
        "non-positive media soft token geometry is rejected");
  const auto bad_frames = ghostane::plan_gemma_shared_context(
      buckets, 8192, false, {kBos, ghostane::kGemmaVideoPlaceholderTokenId, kEos}, {video_geometry(0, 121)});
  check(!bad_frames.ok && contains(bad_frames.error, "blocks"), "zero video frames is rejected");
}

void test_planner_input_guards() {
  std::printf("\n[planner input guards]\n");
  const auto buckets = all_buckets();
  const std::vector<int64_t> ids = {kBos, ghostane::kGemmaAudioPlaceholderTokenId, kEos};
  const auto no_buckets = ghostane::plan_gemma_shared_context({}, 8192, false, ids, {audio_geometry(20)});
  check(!no_buckets.ok && contains(no_buckets.error, "no supported"), "empty bucket set rejected");
  const auto zero_limit = ghostane::plan_gemma_shared_context(buckets, 0, false, ids, {audio_geometry(20)});
  check(!zero_limit.ok && contains(zero_limit.error, "context limit must be positive"), "zero context limit rejected");
  const auto no_tokens = ghostane::plan_gemma_shared_context(buckets, 8192, false, {}, {audio_geometry(20)});
  check(!no_tokens.ok && contains(no_tokens.error, "no tokens"), "empty token sequence rejected");
  const auto no_media = ghostane::plan_gemma_shared_context(buckets, 8192, false, ids, {});
  check(!no_media.ok && contains(no_media.error, "no audio input"), "placeholder without media geometry rejected");
}

void test_canonical_separator_truncation() {
  std::printf("\n[explicit truncation keeps canonical marker separators while text content remains]\n");
  const auto buckets = all_buckets();
  constexpr int64_t kSpace = ghostane::kGemmaStandaloneSpaceTokenId;
  // Official-shaped token sequence: bos + six content tokens + "▁" + image +
  // "▁" + audio + eos; expanded rows = 12 - 2 + 258 + 22 = 290.
  const std::vector<int64_t> ids = {kBos, 100, 101, 102, 103, 104, 105, kSpace,
                                    ghostane::kGemmaImagePlaceholderTokenId, kSpace,
                                    ghostane::kGemmaAudioPlaceholderTokenId, kEos};
  const std::vector<GemmaMediaGeometry> media = {image_geometry(256), audio_geometry(20)};
  const auto full = ghostane::plan_gemma_shared_context(buckets, 290, true, ids, media);
  check(full.ok && !full.truncated && full.original_rows == 290 && full.evaluated_token_ids == ids,
        "290-row image+audio canonical prompt is exactly full and unchanged by --allow-truncate");
  const auto drop2 = ghostane::plan_gemma_shared_context(buckets, 288, true, ids, media);
  const std::vector<int64_t> expected2 = {kBos, 100, 101, 102, 103, kSpace,
                                          ghostane::kGemmaImagePlaceholderTokenId, kSpace,
                                          ghostane::kGemmaAudioPlaceholderTokenId, kEos};
  check(drop2.ok && drop2.truncated && drop2.evaluated_rows == 288 && drop2.text_rows_dropped == 2 &&
            drop2.evaluated_token_ids == expected2 && drop2.bucket.function == "embed_512",
        "-c 288 --allow-truncate drops only the last two content tokens, keeping both canonical marker spaces");
  const auto drop3 = ghostane::plan_gemma_shared_context(buckets, 287, true, ids, media);
  const std::vector<int64_t> expected3 = {kBos, 100, 101, 102, kSpace,
                                          ghostane::kGemmaImagePlaceholderTokenId, kSpace,
                                          ghostane::kGemmaAudioPlaceholderTokenId, kEos};
  check(drop3.ok && drop3.truncated && drop3.evaluated_rows == 287 && drop3.text_rows_dropped == 3 &&
            drop3.evaluated_token_ids == expected3,
        "-c 287 --allow-truncate drops three trailing content tokens; marker spacing stays canonical");
  const auto all_content = ghostane::plan_gemma_shared_context(buckets, 284, true, ids, media);
  const std::vector<int64_t> expected_content = {kBos, kSpace, ghostane::kGemmaImagePlaceholderTokenId, kSpace,
                                                 ghostane::kGemmaAudioPlaceholderTokenId, kEos};
  check(all_content.ok && all_content.truncated && all_content.original_rows == 290 &&
            all_content.evaluated_rows == 284 && all_content.text_rows_dropped == 6 &&
            all_content.evaluated_token_ids == expected_content,
        "-c 284 drops all six content tokens but keeps structures + both separators until further needed");
  const auto edge = ghostane::plan_gemma_shared_context(buckets, 283, true, ids, media);
  const std::vector<int64_t> expected_edge = {kBos, ghostane::kGemmaImagePlaceholderTokenId, kSpace,
                                              ghostane::kGemmaAudioPlaceholderTokenId, kEos};
  check(edge.ok && edge.truncated && edge.evaluated_rows == 283 && edge.text_rows_dropped == 7 &&
            edge.evaluated_token_ids == expected_edge,
        "-c 283 then drops the orphaned leading marker separator, matching canonical bare <|image|> <|audio|>");
  const auto bare = ghostane::plan_gemma_shared_context(buckets, 282, true, ids, media);
  const std::vector<int64_t> expected_bare = {kBos, ghostane::kGemmaImagePlaceholderTokenId,
                                              ghostane::kGemmaAudioPlaceholderTokenId, kEos};
  check(bare.ok && bare.truncated && bare.evaluated_rows == 282 && bare.text_rows_dropped == 8 &&
            bare.evaluated_token_ids == expected_bare,
        "-c 282 drops the interior separator too; adjacent media blocks remain paired");
  const auto too_small = ghostane::plan_gemma_shared_context(buckets, 281, true, ids, media);
  check(!too_small.ok && contains(too_small.error, "282") && contains(too_small.error, "never truncated"),
        "-c 281 below the 282 protected rows is rejected: bos/eos and both media blocks are never truncated");
}

void test_multi_image_shared_context() {
  std::printf("\n[T54a2 multiple images share one ordered context budget]\n");
  const auto buckets = all_buckets();
  const std::vector<int64_t> ids = {kBos, ghostane::kGemmaImagePlaceholderTokenId, 100,
                                    ghostane::kGemmaImagePlaceholderTokenId, 101, kEos};
  const std::vector<GemmaMediaGeometry> media = {image_geometry(256), image_geometry(64)};
  // 6 tokens - 2 placeholders + (256+2) + (64+2) = 328 rows.
  const auto exact = ghostane::plan_gemma_shared_context(buckets, 328, false, ids, media);
  check(exact.ok && !exact.truncated && exact.original_rows == 328 && exact.evaluated_rows == 328 &&
            exact.bucket.function == "embed_512" && exact.evaluated_token_ids == ids,
        "two images (256+64 soft tokens) + text = 328 rows accepted exactly in embed_512");
  const auto over = ghostane::plan_gemma_shared_context(buckets, 327, false, ids, media);
  check(!over.ok && contains(over.error, "too long") && contains(over.error, "328") &&
            contains(over.error, "327") && contains(over.error, "--allow-truncate") &&
            contains(over.error, "media"),
        "328 multi-image rows under limit 327 rejected with real count, limit, media protection and --allow-truncate");
  const auto trunc = ghostane::plan_gemma_shared_context(buckets, 326, true, ids, media);
  const std::vector<int64_t> expected = {kBos, ghostane::kGemmaImagePlaceholderTokenId,
                                         ghostane::kGemmaImagePlaceholderTokenId, kEos};
  check(trunc.ok && trunc.truncated && trunc.original_rows == 328 && trunc.evaluated_rows == 326 &&
            trunc.text_rows_dropped == 2 && trunc.bucket.function == "embed_512" &&
            trunc.evaluated_token_ids == expected &&
            count_id(trunc.evaluated_token_ids, ghostane::kGemmaImagePlaceholderTokenId) == 2,
        "--allow-truncate removes only both text tokens and keeps both ordered image placeholders paired");
  const auto protected_exact = ghostane::plan_gemma_shared_context(buckets, 326, true, ids, media);
  check(protected_exact.ok && protected_exact.truncated && protected_exact.evaluated_rows == 326 &&
            protected_exact.text_rows_dropped == 2 &&
            count_id(protected_exact.evaluated_token_ids, ghostane::kGemmaImagePlaceholderTokenId) == 2,
        "multi-image protected rows = bos/eos + both expanded image blocks = 326");
  const auto impossible = ghostane::plan_gemma_shared_context(buckets, 325, true, ids, media);
  check(!impossible.ok && contains(impossible.error, "326") && contains(impossible.error, "325") &&
            contains(impossible.error, "never truncated"),
        "budget one below 326 protected rows rejected: image soft tokens and paired markers are never truncated");
  const auto too_few_placeholders =
      ghostane::plan_gemma_shared_context(buckets, 8192, false,
                                          {kBos, ghostane::kGemmaImagePlaceholderTokenId, 100, kEos}, media);
  check(!too_few_placeholders.ok && contains(too_few_placeholders.error, "exactly 2") &&
            contains(too_few_placeholders.error, "<|image|>") && contains(too_few_placeholders.error, "found 1"),
        "two image inputs with one <|image|> placeholder rejected naming expected 2 and found 1");
  const auto too_many_placeholders =
      ghostane::plan_gemma_shared_context(buckets, 8192, false,
                                          {kBos, ghostane::kGemmaImagePlaceholderTokenId,
                                           ghostane::kGemmaImagePlaceholderTokenId, kEos},
                                          {image_geometry(64)});
  check(!too_many_placeholders.ok && contains(too_many_placeholders.error, "exactly one") &&
            contains(too_many_placeholders.error, "found 2"),
        "one image geometry with two placeholders keeps the explicit found-2 diagnostic");
  const auto separated = ghostane::plan_gemma_shared_context(buckets, 327, true, ids, media);
  check(separated.ok && separated.truncated && separated.evaluated_rows == 327 &&
            separated.evaluated_token_ids ==
                std::vector<int64_t>({kBos, ghostane::kGemmaImagePlaceholderTokenId, 100,
                                      ghostane::kGemmaImagePlaceholderTokenId, kEos}) &&
            count_id(separated.evaluated_token_ids, ghostane::kGemmaImagePlaceholderTokenId) == 2,
        "-c 327 --allow-truncate drops only the rightmost text token between mixed media and keeps both images");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_geometry_and_placeholder_identity();
  test_exact_fit_and_overlimit();
  test_mixed_modality_single_context();
  test_bucket_routing_up_to_8192();
  test_placeholder_pairing_validation();
  test_planner_input_guards();
  test_canonical_separator_truncation();
  test_multi_image_shared_context();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
