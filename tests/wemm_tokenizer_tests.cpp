// Unit tests for the native WeMM tokenizer against official processor fixtures.
//
// Fixtures in tests/fixtures/wemm_tokenizer_cases.json were produced by the
// official tencent/WeMM-Embedding-Omni-0.9B processor (transformers 5.11.0)
// and record input_ids for the prompt template and text edge cases.

#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "json_dom.h"
#include "wemm_tokenizer.h"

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

std::string read_text(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

std::string join_ids(const std::vector<int> &ids) {
  std::string out;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (i) out += ",";
    out += std::to_string(ids[i]);
  }
  return out;
}

}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc != 3) {
    std::fprintf(stderr, "usage: wemm_tokenizer_tests <tokenizer.json> <wemm_tokenizer_cases.json>\n");
    return 2;
  }
  const std::string tokenizer_path = argv[1];
  const std::string fixture_path = argv[2];
  if (!std::ifstream(tokenizer_path).good()) {
    std::printf("SKIP tokenizer not found: %s\n", tokenizer_path.c_str());
    return 0;
  }
  if (!std::ifstream(fixture_path).good()) {
    std::printf("SKIP fixture not found: %s\n", fixture_path.c_str());
    return 0;
  }

  ghostane::WemmTokenizer tokenizer = ghostane::WemmTokenizer::load(tokenizer_path);
  const ghostane::Json document = ghostane::Json::parse(read_text(fixture_path));
  const ghostane::Json &cases = document.at("cases");
  check(cases.is_array() && !cases.as_array().empty(), "fixture contains cases");

  for (const ghostane::Json &entry : cases.as_array()) {
    const std::string text = entry.at("text").as_string();
    const std::vector<int> expected = entry.at("input_ids").as_int_vector();
    std::vector<int> actual;
    std::string error;
    if (!tokenizer.encode_prompt(text, &actual, &error)) {
      check(false, "encode '" + text + "' failed: " + error);
      continue;
    }
    const bool equal = actual == expected;
    check(equal, "prompt ids match official for " + std::string(ghostane::Json(text).dump_escaped_string()));
    check(!actual.empty() && actual.back() == tokenizer.embedding_token_id() && tokenizer.embedding_token_id() == 248077,
          "native prompt ends with the trailing <embedding> marker id 248077 (last-token pooling target)");
    if (!equal) {
      std::printf("     expected: %s\n     actual:   %s\n", join_ids(expected).c_str(),
                  join_ids(actual).c_str());
    }
  }

  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
