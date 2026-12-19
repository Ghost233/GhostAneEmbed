// Unit tests for T24 WeMM long-context planning: -c/--ctx-size resolution,
// 64-token chunk boundaries, maximum context and explicit truncation policy.
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "wemm_long_context.h"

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
}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_context_resolution();
  test_boundaries_and_maximum();
  test_overlong_rejection();
  test_explicit_truncation();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
