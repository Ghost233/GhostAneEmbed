// Unit tests for EmbeddingGemma 2 length-bucket selection, context limit and
// explicit truncation policy (T07). Pure C++: no Core ML or model files needed.

#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>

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

std::vector<std::string> all_function_names() {
  std::vector<std::string> names;
  for (const auto &bucket : ghostane::gemma_known_text_buckets()) names.push_back(bucket.function);
  return names;
}

std::vector<int64_t> sample_ids(std::size_t content_tokens) {
  std::vector<int64_t> ids{2};
  for (std::size_t i = 0; i < content_tokens; ++i) ids.push_back(1000 + static_cast<int64_t>(i));
  ids.push_back(1);
  return ids;
}

void test_known_and_available_buckets() {
  std::printf("\n[known buckets and package discovery]\n");
  const auto &known = ghostane::gemma_known_text_buckets();
  const std::vector<std::pair<std::string, std::size_t>> expected = {
      {"embed_64", 64},       {"embed_128", 128},     {"embed_256", 256},
      {"embed_512", 512},     {"embed_768", 768},     {"embed_1024", 1024},
      {"embed_1280", 1280},   {"winp1536_b512", 1536}, {"winp2048_b512", 2048},
      {"winl3072_b512", 3072}, {"winl4096_b512", 4096}, {"winl6144_b512", 6144},
      {"winl8192_b512", 8192},
  };
  check(known.size() == expected.size(), "13 known text bucket functions");
  bool ascending = true, names_match = true;
  for (std::size_t i = 0; i < known.size() && i < expected.size(); ++i) {
    if (known[i].function != expected[i].first || known[i].tokens != expected[i].second) names_match = false;
    if (i > 0 && known[i].tokens <= known[i - 1].tokens) ascending = false;
  }
  check(names_match, "known functions and token sizes match the compatible multi-function package contract");
  check(ascending, "known buckets are ordered ascending by tokens");
  check(known[0].kind == ghostane::GemmaBucketKind::kPackedSquare && known[0].slots == 8,
        "embed_64 is a packed square bucket with 8 slots");
  check(known[3].slots == 16 && known[6].slots == 40, "embed_512 has 16 slots and embed_1280 has 40");
  check(known[7].kind == ghostane::GemmaBucketKind::kPackedWindow && known[7].slots == 48,
        "winp1536_b512 is a packed window bucket with 48 slots");
  check(known[9].kind == ghostane::GemmaBucketKind::kLongWindow && known[9].slots == 1,
        "winl3072_b512 is a long-window single-sequence bucket");

  auto avail = ghostane::gemma_available_text_buckets(all_function_names());
  check(avail.size() == 13, "all package functions discover all 13 buckets");
  auto generated = ghostane::gemma_available_text_buckets({"embed_64"});
  check(generated.size() == 1 && generated[0].function == "embed_64",
        "T14 raw-generated package with only embed_64 exposes only the 64-token bucket");
  auto partial = ghostane::gemma_available_text_buckets({"winl8192_b512", "embed_512", "unknown_fn", "embed_64"});
  check(partial.size() == 3 && partial[0].function == "embed_64" && partial[1].function == "embed_512" &&
            partial[2].function == "winl8192_b512",
        "available bucket intersection ignores unknown functions and stays ascending");
  check(ghostane::gemma_available_text_buckets({"embed_65", "vision_280"}).empty(),
        "unknown/incompatible functions expose no text bucket");
}

void test_context_limit_resolution() {
  std::printf("\n[-c/--ctx-size resolution]\n");
  const auto all = ghostane::gemma_available_text_buckets(all_function_names());
  const auto generated = ghostane::gemma_available_text_buckets({"embed_64"});
  std::size_t limit = 0;
  std::string error;
  const auto gguf = ghostane::gemma_gguf_text_buckets();
  check(ghostane::resolve_gemma_context_limit(0, gguf, &limit, &error) && limit == 8192,
        "Standalone GGUF defaults to the supported lazy 8192-token bucket");
  const auto short_run = ghostane::plan_gemma_text_run(gguf, limit, false, 64);
  const auto long_run = ghostane::plan_gemma_text_run(gguf, limit, false, 200);
  check(short_run.ok && short_run.bucket.function == "embed_64" &&
            long_run.ok && long_run.bucket.function == "embed_512" && long_run.evaluated_tokens == 200,
        "GGUF routes short text to the primary bucket and preserves longer input");
  for (const auto tokens : {513U, 768U}) {
    const auto run = ghostane::plan_gemma_text_run(gguf, limit, false, tokens);
    check(run.ok && !run.truncated && run.evaluated_tokens == tokens && run.bucket.function == "embed_768",
          "GGUF preserves the full text in the 768-token bucket");
  }
  const auto full = ghostane::plan_gemma_text_run(gguf, limit, false, 8192);
  check(full.ok && full.evaluated_tokens == 8192 && full.bucket.kind == ghostane::GemmaBucketKind::kLongWindow,
        "GGUF plans one full 8192-token sequence without truncation");
  check(!ghostane::plan_gemma_text_run(gguf, limit, false, 8193).ok &&
            !ghostane::resolve_gemma_context_limit(8193, gguf, &limit, &error),
        "GGUF rejects input and explicit context above its supported limit");
  check(ghostane::resolve_gemma_context_limit(3000, gguf, &limit, &error) && limit == 3000,
        "GGUF accepts a context size between compiled bucket sizes");
  const auto custom = ghostane::plan_gemma_text_run(gguf, limit, false, 3000);
  check(custom.ok && custom.evaluated_tokens == 3000 && custom.bucket.tokens == 3072 &&
            !ghostane::plan_gemma_text_run(gguf, limit, false, 3001).ok,
        "Internal bucket padding does not enlarge the configured input limit");
  check(ghostane::resolve_gemma_context_limit(0, all, &limit, &error) && limit == 8192,
        "0 selects the model default = largest available bucket (8192 for the full package)");
  check(ghostane::resolve_gemma_context_limit(0, generated, &limit, &error) && limit == 64,
        "0 selects the model default (64 for an embed_64-only generated package)");
  for (const std::size_t c : {std::size_t{1}, std::size_t{64}, std::size_t{100}, std::size_t{128}, std::size_t{4096}, std::size_t{8192}}) {
    error.clear();
    check(ghostane::resolve_gemma_context_limit(c, all, &limit, &error) && limit == c,
          "explicit -c " + std::to_string(c) + " is accepted unchanged");
  }
  error.clear();
  check(!ghostane::resolve_gemma_context_limit(8193, all, &limit, &error) && error.find("8192") != std::string::npos,
        "-c above model maximum 8192 is rejected with a diagnostic naming 8192");
  error.clear();
  check(!ghostane::resolve_gemma_context_limit(65, generated, &limit, &error) && error.find("64") != std::string::npos,
        "-c above an embed_64-only package maximum 64 is rejected with a diagnostic naming 64");
  error.clear();
  check(!ghostane::resolve_gemma_context_limit(0, {}, &limit, &error), "no available buckets is rejected");
}

void test_bucket_boundaries() {
  std::printf("\n[bucket mapping at every lower and upper boundary, default context 8192]\n");
  const auto all = ghostane::gemma_available_text_buckets(all_function_names());
  const std::vector<std::pair<std::size_t, std::string>> cases = {
      {2, "embed_64"},          {64, "embed_64"},
      {65, "embed_128"},        {128, "embed_128"},
      {129, "embed_256"},       {256, "embed_256"},
      {257, "embed_512"},       {512, "embed_512"},
      {513, "embed_768"},       {768, "embed_768"},
      {769, "embed_1024"},      {1024, "embed_1024"},
      {1025, "embed_1280"},     {1280, "embed_1280"},
      {1281, "winp1536_b512"},  {1536, "winp1536_b512"},
      {1537, "winp2048_b512"},  {2048, "winp2048_b512"},
      {2049, "winl3072_b512"},  {3072, "winl3072_b512"},
      {3073, "winl4096_b512"},  {4096, "winl4096_b512"},
      {4097, "winl6144_b512"},  {6144, "winl6144_b512"},
      {6145, "winl8192_b512"},  {8192, "winl8192_b512"},
  };
  for (const auto &c : cases) {
    const ghostane::GemmaTextRunPlan plan = ghostane::plan_gemma_text_run(all, 8192, false, c.first);
    check(plan.ok && !plan.truncated && plan.evaluated_tokens == c.first && plan.original_tokens == c.first &&
              plan.bucket.function == c.second,
          std::to_string(c.first) + " tokens -> " + c.second + " (no truncation)");
  }
  const ghostane::GemmaTextRunPlan over = ghostane::plan_gemma_text_run(all, 8192, false, 8193);
  check(!over.ok && over.error.find("too long") != std::string::npos &&
            over.error.find("8193") != std::string::npos && over.error.find("8192") != std::string::npos &&
            over.error.find("--allow-truncate") != std::string::npos,
        "8193 tokens with default policy is rejected with real count, limit and --allow-truncate hint");

  const auto generated = ghostane::gemma_available_text_buckets({"embed_64"});
  const ghostane::GemmaTextRunPlan g64 = ghostane::plan_gemma_text_run(generated, 64, false, 64);
  check(g64.ok && g64.bucket.function == "embed_64", "embed_64-only package accepts exactly 64 tokens");
  const ghostane::GemmaTextRunPlan g65 = ghostane::plan_gemma_text_run(generated, 64, false, 65);
  check(!g65.ok && g65.error.find("65 tokens") != std::string::npos && g65.error.find("64-token") != std::string::npos,
        "embed_64-only package rejects 65 tokens naming the real count and 64-token limit");

  // Sparse package: only embed_64 and winl8192_b512 present.
  const auto sparse = ghostane::gemma_available_text_buckets({"embed_64", "winl8192_b512"});
  const ghostane::GemmaTextRunPlan s65 = ghostane::plan_gemma_text_run(sparse, 8192, false, 65);
  check(s65.ok && s65.bucket.function == "winl8192_b512",
        "sparse package selects the smallest available covering bucket");
}

void test_explicit_context_limits() {
  std::printf("\n[explicit -c context limits: reject vs --allow-truncate]\n");
  const auto all = ghostane::gemma_available_text_buckets(all_function_names());
  const ghostane::GemmaTextRunPlan c128ok = ghostane::plan_gemma_text_run(all, 128, false, 128);
  check(c128ok.ok && c128ok.bucket.function == "embed_128" && c128ok.evaluated_tokens == 128,
        "-c 128 accepts 128 tokens in embed_128");
  const ghostane::GemmaTextRunPlan c128over = ghostane::plan_gemma_text_run(all, 128, false, 129);
  check(!c128over.ok && c128over.error.find("129 tokens") != std::string::npos &&
            c128over.error.find("128-token") != std::string::npos,
        "-c 128 rejects 129 tokens with HTTP-400 policy message naming real count and 128-token limit");
  const ghostane::GemmaTextRunPlan c128trunc = ghostane::plan_gemma_text_run(all, 128, true, 129);
  check(c128trunc.ok && c128trunc.truncated && c128trunc.original_tokens == 129 && c128trunc.evaluated_tokens == 128 &&
            c128trunc.bucket.function == "embed_128",
        "--allow-truncate with -c 128 truncates 129 evaluated tokens to 128 and selects embed_128");
  const ghostane::GemmaTextRunPlan under = ghostane::plan_gemma_text_run(all, 128, true, 100);
  check(under.ok && !under.truncated && under.evaluated_tokens == 100 && under.bucket.function == "embed_128",
        "--allow-truncate does not mark inputs already within context as truncated");
  const ghostane::GemmaTextRunPlan mid = ghostane::plan_gemma_text_run(all, 100, true, 200);
  check(mid.ok && mid.truncated && mid.evaluated_tokens == 100 && mid.bucket.function == "embed_128",
        "-c 100 + --allow-truncate truncates to 100 tokens and selects embed_128 even though bucket size > context");
  const ghostane::GemmaTextRunPlan longmid = ghostane::plan_gemma_text_run(all, 3000, false, 3000);
  check(longmid.ok && longmid.bucket.function == "winl3072_b512",
        "-c 3000 accepts 3000 tokens in the smallest covering window long bucket (3072)");
  const ghostane::GemmaTextRunPlan trunc8193 = ghostane::plan_gemma_text_run(all, 8192, true, 8300);
  check(trunc8193.ok && trunc8193.truncated && trunc8193.original_tokens == 8300 && trunc8193.evaluated_tokens == 8192 &&
            trunc8193.bucket.function == "winl8192_b512",
        "default 8192 + --allow-truncate truncates 8300 tokens to 8192 and selects winl8192_b512");
  const ghostane::GemmaTextRunPlan c1 = ghostane::plan_gemma_text_run(all, 1, true, 10);
  check(c1.ok && c1.truncated && c1.evaluated_tokens == 1 && c1.bucket.function == "embed_64",
        "-c 1 + --allow-truncate evaluates exactly one token with embed_64");
  const ghostane::GemmaTextRunPlan zero = ghostane::plan_gemma_text_run(all, 8192, false, 0);
  check(!zero.ok, "zero tokens is rejected by the planner");
}

void test_truncation_token_policy() {
  std::printf("\n[explicit truncation preserves bos/eos and prefix content]\n");
  const auto ids = sample_ids(10);  // [bos, 1000..1009, eos] = 12 tokens
  const auto same = ghostane::truncate_gemma_token_ids(ids, 12);
  check(same == ids, "limit >= original tokens leaves token ids unchanged");
  const auto longer = ghostane::truncate_gemma_token_ids(ids, 64);
  check(longer == ids, "limit above original tokens leaves token ids unchanged");
  const auto t6 = ghostane::truncate_gemma_token_ids(ids, 6);
  const std::vector<int64_t> e6 = {2, 1000, 1001, 1002, 1003, 1};
  check(t6 == e6, "limit 6 keeps bos + first 4 content tokens + eos");
  const auto t2 = ghostane::truncate_gemma_token_ids(ids, 2);
  check(t2 == std::vector<int64_t>({2, 1}), "limit 2 keeps bos and eos only");
  const auto t1 = ghostane::truncate_gemma_token_ids(ids, 1);
  check(t1 == std::vector<int64_t>({2}), "limit 1 keeps the leading bos token");
  check(ghostane::truncate_gemma_token_ids({}, 5).empty(), "empty ids stay empty");
  check(ghostane::truncate_gemma_token_ids(ids, 0).empty(), "limit 0 yields no tokens");
  const auto t64 = ghostane::truncate_gemma_token_ids(sample_ids(100), 64);
  check(t64.size() == 64 && t64.front() == 2 && t64.back() == 1 && t64[1] == 1000 && t64[62] == 1061,
        "limit 64 on 102 tokens keeps exactly 62 leading content tokens with bos/eos");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_known_and_available_buckets();
  test_context_limit_resolution();
  test_bucket_boundaries();
  test_explicit_context_limits();
  test_truncation_token_policy();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
