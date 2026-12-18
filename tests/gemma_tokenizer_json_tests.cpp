// Unit tests for the native EmbeddingGemma 2 tokenizer.json loader (T03).
// A synthetic Gemma-shaped tokenizer.json exercises loading, BPE and
// diagnostics without any model assets; the real official tokenizer.json is
// exercised through the live service in embedding_blackbox_tests.

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "tokenizer.h"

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

std::string quote(const std::string &s) {
  std::string out = "\"";
  for (const char c : s) {
    if (c == '\"' || c == '\\') out.push_back('\\');
    out.push_back(c);
  }
  out.push_back('\"');
  return out;
}

struct Shape {
  std::string model_type = "BPE";
  bool byte_fallback = true;
  bool omit_last_byte = false;
  std::string normalizer_content = "▁";
  std::string post_single = R"([{"SpecialToken":{"id":"<bos>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<eos>","type_id":0}}])";
  std::string merge = R"(["▁","h"])";
};

std::string make_tokenizer_json(const Shape &shape = {}) {
  std::string out = "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,";
  out += "\"added_tokens\":[";
  const char *added[4][2] = {{"<pad>", "0"}, {"<eos>", "1"}, {"<bos>", "2"}, {"<unk>", "3"}};
  for (int i = 0; i < 4; ++i) {
    if (i) out += ",";
    out += std::string("{\"id\":") + added[i][1] + ",\"content\":" + quote(added[i][0]) +
           ",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":true}";
  }
  out += "],";
  out += "\"normalizer\":{\"type\":\"Replace\",\"pattern\":{\"String\":\" \"},\"content\":" +
         quote(shape.normalizer_content) + "},";
  out += "\"pre_tokenizer\":{\"type\":\"Split\",\"pattern\":{\"String\":\" \"},\"behavior\":\"MergedWithPrevious\",\"invert\":false},";
  out += "\"post_processor\":{\"type\":\"TemplateProcessing\",\"single\":" + shape.post_single +
         ",\"pair\":[],\"special_tokens\":{\"<bos>\":{\"id\":\"<bos>\",\"ids\":[2],\"tokens\":[\"<bos>\"]},\"<eos>\":{\"id\":\"<eos>\",\"ids\":[1],\"tokens\":[\"<eos>\"]}}},";
  out += "\"decoder\":{\"type\":\"Sequence\",\"decoders\":[{\"type\":\"Replace\",\"pattern\":{\"String\":\"▁\"},\"content\":\" \"},{\"type\":\"ByteFallback\"},{\"type\":\"Fuse\"}]},";
  out += "\"model\":{\"type\":" + quote(shape.model_type) + ",\"dropout\":null,\"unk_token\":\"<unk>\"," +
         "\"continuing_subword_prefix\":null,\"end_of_word_suffix\":null,\"fuse_unk\":false,\"byte_fallback\":" +
         (shape.byte_fallback ? "true" : "false") + ",\"ignore_merges\":false,\"vocab\":{";
  int id = 0;
  auto add = [&](const std::string &piece) {
    if (id) out += ",";
    out += quote(piece) + ":" + std::to_string(id++);
  };
  add("<pad>"); add("<eos>"); add("<bos>"); add("<unk>");
  const int byte_count = shape.omit_last_byte ? 255 : 256;
  for (int b = 0; b < byte_count; ++b) {
    char code[8];
    std::snprintf(code, sizeof(code), "<0x%02X>", b);
    add(code);
  }
  add("▁"); add("h"); add("i"); add("▁h"); add("hi"); add("▁hi");
  out += "},\"merges\":[" + shape.merge + ",[\"h\",\"i\"],[\"▁h\",\"i\"]]}}";
  return out;
}

std::string temp_path(const char *suffix) {
  const char *tmpdir = std::getenv("TMPDIR");
  return std::string(tmpdir ? tmpdir : "/tmp") + "/ghostane-tokjson-" + std::to_string(::getpid()) + suffix;
}

void write_file(const std::string &path, const std::string &content) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(content.data(), static_cast<std::streamsize>(content.size()));
}

bool has(const std::string &text, const std::string &needle) { return text.find(needle) != std::string::npos; }

void test_valid_synthetic() {
  std::printf("\n[valid synthetic tokenizer.json]\n");
  const std::string path = temp_path(".json");
  write_file(path, make_tokenizer_json());
  std::string error;
  const auto tokenizer = ghostane::GemmaTokenizer::load_from_tokenizer_json(path, &error);
  check(tokenizer != nullptr, "synthetic Gemma tokenizer.json loads: " + error);
  if (!tokenizer) { ::unlink(path.c_str()); return; }
  check(tokenizer->vocabulary_size() == 266, "vocabulary keeps all 266 entries");
  check(tokenizer->merge_count() == 3, "merge table counts all ranks");
  check(tokenizer->added_token_count() == 4, "added tokens are loaded");
  check(tokenizer->encode("hi") == std::vector<int64_t>({2, 264, 1}), "encode adds <bos>/<eos> by default");
  check(tokenizer->encode("hi", {.add_special = false}) == std::vector<int64_t>({264}),
        "raw encoding without specials merges h+i to id 264");
  check(tokenizer->encode(" ", {.add_special = false}) == std::vector<int64_t>({260}),
        "space normalizes to the bare ▁ token");
  check(tokenizer->decode(tokenizer->encode("hi")) == "hi", "default decode round-trips text");
  check(tokenizer->decode({2, 264, 1}, {.skip_special_tokens = false}) == "<bos>hi<eos>",
        "keeping special tokens prints their raw pieces");
  check(tokenizer->is_special(1) && tokenizer->is_special(2) && !tokenizer->is_special(264),
        "added special tokens are marked special");
  check(tokenizer->piece(264) == "hi", "raw vocabulary piece lookup works");
  ::unlink(path.c_str());
}

void expect_failure(const std::string &body, const char *label, const std::string &needle, bool missing_file = false) {
  const std::string path = missing_file ? temp_path(".missing") : temp_path(".bad");
  if (!missing_file) write_file(path, body);
  ::unlink(temp_path(".missing").c_str());
  std::string error;
  const auto tokenizer = ghostane::GemmaTokenizer::load_from_tokenizer_json(path, &error);
  check(tokenizer == nullptr, std::string(label) + ": rejected");
  check(has(error, needle), std::string(label) + ": diagnostic mentions '" + needle + "' (got: " + error + ")");
  if (!missing_file) ::unlink(path.c_str());
}

void test_failures() {
  std::printf("\n[tokenizer.json diagnostics]\n");
  expect_failure("", "missing file", "cannot open", true);
  expect_failure("{not json", "malformed JSON", "invalid tokenizer.json");
  { Shape s; s.model_type = "WordPiece"; expect_failure(make_tokenizer_json(s), "non-BPE model", "BPE"); }
  { Shape s; s.byte_fallback = false; expect_failure(make_tokenizer_json(s), "byte_fallback=false", "byte_fallback"); }
  { Shape s; s.omit_last_byte = true; expect_failure(make_tokenizer_json(s), "missing byte token", "byte-fallback"); }
  {
    Shape s;
    s.post_single = R"([{"Sequence":{"id":"A","type_id":0}}])";
    expect_failure(make_tokenizer_json(s), "post_processor without bos/eos", "post_processor");
  }
  {
    Shape s; s.normalizer_content = "_";
    expect_failure(make_tokenizer_json(s), "wrong normalizer", "normalizer");
  }
  {
    Shape s; s.merge = R"(["▁","unknown-token"])";
    expect_failure(make_tokenizer_json(s), "merge with unknown token", "merge");
  }
  {
    Shape s; s.merge = R"(["h",""])";
    expect_failure(make_tokenizer_json(s), "malformed merge pair", "merge");
  }
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_valid_synthetic();
  test_failures();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}