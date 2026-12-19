// T48 tokenizer normalizer regression: honors tokenizer.json normalizer declaration.
//
// Covers:
// 1. Explicit NFC-only normalizer (Omni-9B): leading/trailing template newline tokens are preserved.
// 2. Explicit Sequence[Replace(\\n$,""), NFC] (legacy 0.9B/3B/5B): historical newline stripping retained.
// 3. Omitted normalizer declaration: compatibility default keeps historical stripping so existing
//    no-normalizer fixtures remain byte-identical.

#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "wemm_tokenizer.h"

namespace fs = std::filesystem;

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

void write_text(const fs::path &path, const std::string &text) {
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << text;
}

std::string join_ids(const std::vector<int> &ids) {
  std::string out;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (i) out += ",";
    out += std::to_string(ids[i]);
  }
  return out;
}

// Minimal byte-level BPE tokenizer accepted by WemmTokenizer::load. Printable ASCII bytes map
// directly; space (0x20) maps to U+0120 and newline (0x0a) maps to U+010A per the GPT-2 byte table.
// No merges are defined, so each UTF-16 code unit remains an independent token.
std::string tokenizer_json(const std::string &normalizer_field) {
  return std::string(R"({
  "added_tokens": [
    {"id": 1000, "content": "\u003c|im_start|>"},
    {"id": 1001, "content": "\u003c|im_end|>"},
    {"id": 1002, "content": "<embedding>"}
  ],
  "model": {
    "type": "BPE",
    "vocab": {
      "a": 97, "b": 98, "e": 101, "r": 114, "s": 115, "u": 117,
      "Ċ": 198, "Ġ": 288
    },
    "merges": []
  },
  "pre_tokenizer": {
    "type": "Sequence",
    "pretokenizers": [
      {"type": "Split", "pattern": {"Regex": "(?s)."}, "behavior": "Isolated", "invert": false},
      {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
    ]
  })") + normalizer_field + R"(
})";
}

std::vector<int> encode(const fs::path &path, const std::string &text) {
  ghostane::WemmTokenizer tokenizer = ghostane::WemmTokenizer::load(path.string());
  std::vector<int> ids;
  std::string error;
  if (!tokenizer.encode_prompt(text, &ids, &error)) {
    throw std::runtime_error("encode_prompt failed: " + error);
  }
  return ids;
}

}  // namespace

int main() {
  const fs::path root = fs::temp_directory_path() / "ghostane_t48_tokenizer_normalizer_tests";
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root, ec);
  try {
    const fs::path nfc_path = root / "tokenizer_nfc.json";
    const fs::path legacy_path = root / "tokenizer_legacy_replace.json";
    const fs::path omitted_path = root / "tokenizer_omitted.json";
    write_text(nfc_path, tokenizer_json(R"(,
  "normalizer": {"type": "NFC"})"));
    write_text(legacy_path, tokenizer_json(R"(,
  "normalizer": {"type": "Sequence", "normalizers": [
    {"type": "Replace", "pattern": {"Regex": "\\n$"}, "content": ""},
    {"type": "NFC"}
  ]})"));
    write_text(omitted_path, tokenizer_json(""));

    const std::string text = "a\nb";
    // Template: \n<im_start>user\n + text + <im_end>\n + <embedding>
    // NFC-only (Omni-9B): leading newline(198), im_start(1000), user..., internal newlines, im_end(1001), trailing newline(198), embedding(1002).
    const std::vector<int> expected_nfc = {198, 1000, 117, 115, 101, 114, 198, 97, 198, 98, 1001, 198, 1002};
    // Legacy Replace(\\n$,""): isolated leading/trailing newline buffers are stripped; interior newlines survive.
    const std::vector<int> expected_legacy = {1000, 117, 115, 101, 114, 198, 97, 198, 98, 1001, 1002};

    const std::vector<int> nfc_actual = encode(nfc_path, text);
    check(nfc_actual == expected_nfc, "explicit NFC (Omni-9B): preserve leading/trailing template newlines: got " + join_ids(nfc_actual));
    check(!nfc_actual.empty() && nfc_actual.front() == 198 && nfc_actual.size() >= 2 && nfc_actual[nfc_actual.size() - 2] == 198 &&
              nfc_actual.back() == 1002,
          "explicit NFC leading/trailing newline ids present before <embedding>");

    const std::vector<int> legacy_actual = encode(legacy_path, text);
    check(legacy_actual == expected_legacy, "explicit Sequence[Replace(\\n$,''), NFC]: legacy stripping preserved: got " + join_ids(legacy_actual));
    check(!legacy_actual.empty() && legacy_actual.front() == 1000 && legacy_actual.size() >= 2 && legacy_actual[legacy_actual.size() - 2] == 1001,
          "explicit legacy leading/trailing newline ids stripped");

    const std::vector<int> omitted_actual = encode(omitted_path, text);
    check(omitted_actual == expected_legacy, "omitted normalizer declaration defaults to legacy stripping for fixture compatibility: got " + join_ids(omitted_actual));
  } catch (const std::exception &e) {
    ++g_failures;
    std::printf("EXCEPTION: %s\n", e.what());
  }
  fs::remove_all(root, ec);
  std::printf("\n%d checks, %d failure(s)\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
