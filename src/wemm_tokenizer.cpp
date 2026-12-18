#include "wemm_tokenizer.h"

#include <CoreFoundation/CoreFoundation.h>
#include <unicode/uregex.h>
#include <unicode/ustring.h>

#include <algorithm>
#include <array>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <unordered_map>

#include "json_dom.h"

namespace ghostane {
namespace {

std::string read_file_text(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// Decodes UTF-8 into code points; invalid bytes are passed through as U+FFFD.
std::vector<char32_t> decode_utf8(const std::string &text) {
  std::vector<char32_t> out;
  out.reserve(text.size());
  std::size_t i = 0;
  while (i < text.size()) {
    const unsigned char c = static_cast<unsigned char>(text[i]);
    if (c < 0x80) {
      out.push_back(c);
      ++i;
    } else if ((c >> 5) == 0x6 && i + 1 < text.size()) {
      out.push_back(((c & 0x1f) << 6) | (static_cast<unsigned char>(text[i + 1]) & 0x3f));
      i += 2;
    } else if ((c >> 4) == 0xe && i + 2 < text.size()) {
      out.push_back(((c & 0x0f) << 12) | ((static_cast<unsigned char>(text[i + 1]) & 0x3f) << 6) |
                    (static_cast<unsigned char>(text[i + 2]) & 0x3f));
      i += 3;
    } else if ((c >> 3) == 0x1e && i + 3 < text.size()) {
      out.push_back(((c & 0x07) << 18) | ((static_cast<unsigned char>(text[i + 1]) & 0x3f) << 12) |
                    ((static_cast<unsigned char>(text[i + 2]) & 0x3f) << 6) |
                    (static_cast<unsigned char>(text[i + 3]) & 0x3f));
      i += 4;
    } else {
      out.push_back(0xfffd);
      ++i;
    }
  }
  return out;
}

void append_utf8(std::string &out, char32_t cp) {
  if (cp <= 0x7f) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7ff) {
    out.push_back(static_cast<char>(0xc0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
  } else if (cp <= 0xffff) {
    out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
  } else {
    out.push_back(static_cast<char>(0xf0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
  }
}

std::string encode_utf8(const std::vector<char32_t> &points) {
  std::string out;
  for (const char32_t cp : points) append_utf8(out, cp);
  return out;
}

bool is_python_space(char32_t cp) {
  switch (cp) {
    case 0x09: case 0x0a: case 0x0b: case 0x0c: case 0x0d:
    case 0x1c: case 0x1d: case 0x1e: case 0x1f: case 0x20:
    case 0x85: case 0xa0: case 0x1680:
    case 0x2000: case 0x2001: case 0x2002: case 0x2003: case 0x2004:
    case 0x2005: case 0x2006: case 0x2007: case 0x2008: case 0x2009:
    case 0x200a: case 0x2028: case 0x2029: case 0x202f: case 0x205f:
    case 0x3000:
      return true;
    default:
      return false;
  }
}

// Python str.strip() over the whitespace set above.
std::string python_strip(const std::string &text) {
  const std::vector<char32_t> points = decode_utf8(text);
  std::size_t begin = 0;
  std::size_t end = points.size();
  while (begin < end && is_python_space(points[begin])) ++begin;
  while (end > begin && is_python_space(points[end - 1])) --end;
  std::vector<char32_t> trimmed(points.begin() + begin, points.begin() + end);
  return encode_utf8(trimmed);
}

std::string nfc_normalize(const std::string &text) {
  bool ascii = true;
  for (const unsigned char c : text) {
    if (c >= 0x80) {
      ascii = false;
      break;
    }
  }
  if (ascii) return text;
  CFStringRef source = CFStringCreateWithBytes(kCFAllocatorDefault,
                                               reinterpret_cast<const UInt8 *>(text.data()),
                                               static_cast<CFIndex>(text.size()),
                                               kCFStringEncodingUTF8, false);
  if (source == nullptr) return text;
  CFMutableStringRef mutable_copy = CFStringCreateMutableCopy(kCFAllocatorDefault, 0, source);
  CFRelease(source);
  if (mutable_copy == nullptr) return text;
  CFStringNormalize(mutable_copy, kCFStringNormalizationFormC);
  const CFIndex length = CFStringGetMaximumSizeForEncoding(CFStringGetLength(mutable_copy),
                                                           kCFStringEncodingUTF8) + 1;
  std::string out(static_cast<std::size_t>(length), '\0');
  CFIndex used = 0;
  const bool ok = CFStringGetBytes(mutable_copy, CFRangeMake(0, CFStringGetLength(mutable_copy)),
                                   kCFStringEncodingUTF8, 0, false,
                                   reinterpret_cast<UInt8 *>(out.data()), length, &used);
  CFRelease(mutable_copy);
  if (!ok) return text;
  out.resize(static_cast<std::size_t>(used));
  return out;
}

// Matches the checkpoint normalizer: Replace(Regex("\n$"), "") followed by NFC.
// The replace strips trailing newlines and collapses interior runs of LF.
std::string normalize_segment(const std::string &segment) {
  bool has_newline = false;
  for (const char c : segment) {
    if (c == '\n') {
      has_newline = true;
      break;
    }
  }
  if (!has_newline) return nfc_normalize(segment);
  std::string collapsed;
  collapsed.reserve(segment.size());
  for (std::size_t i = 0; i < segment.size(); ++i) {
    if (segment[i] == '\n') {
      if (i + 1 == segment.size() || segment[i + 1] == '\n') continue;
      collapsed.push_back('\n');
    } else {
      collapsed.push_back(segment[i]);
    }
  }
  return nfc_normalize(collapsed);
}

std::u16string utf8_to_utf16(const std::string &text) {
  std::vector<UChar> buffer(text.size() * 2 + 8);
  int32_t length = 0;
  UErrorCode status = U_ZERO_ERROR;
  u_strFromUTF8(buffer.data(), static_cast<int32_t>(buffer.size()), &length, text.data(),
                static_cast<int32_t>(text.size()), &status);
  return std::u16string(reinterpret_cast<const char16_t *>(buffer.data()), static_cast<std::size_t>(length));
}

std::string utf16_to_utf8(const std::u16string &text) {
  std::vector<char> buffer(text.size() * 4 + 8);
  int32_t length = 0;
  UErrorCode status = U_ZERO_ERROR;
  u_strToUTF8(buffer.data(), static_cast<int32_t>(buffer.size()), &length,
              reinterpret_cast<const UChar *>(text.data()), static_cast<int32_t>(text.size()), &status);
  return std::string(buffer.data(), static_cast<std::size_t>(length));
}

}  // namespace

struct WemmTokenizer::Impl {
  std::vector<std::string> vocab;
  std::unordered_map<std::string, int> vocab_ids;
  std::unordered_map<std::string, int> merge_ranks;
  std::vector<std::pair<std::string, int>> added;  // sorted by content length desc
  std::array<std::string, 256> byte_chars;  // raw byte -> byte-level char string
  URegularExpression *regex = nullptr;
  int embedding_id = 248077;

  ~Impl() {
    if (regex != nullptr) uregex_close(regex);
  }

  void build_byte_table() {
    std::array<bool, 256> direct{};
    int next = 256;
    for (int b = 0x21; b <= 0x7e; ++b) {
      byte_chars[b] = std::string(1, static_cast<char>(b));
      direct[b] = true;
    }
    for (int b = 0xa1; b <= 0xac; ++b) {
      byte_chars[b] = encode_utf8({static_cast<char32_t>(b)});
      direct[b] = true;
    }
    for (int b = 0xae; b <= 0xff; ++b) {
      byte_chars[b] = encode_utf8({static_cast<char32_t>(b)});
      direct[b] = true;
    }
    for (int b = 0; b < 256; ++b) {
      if (!direct[b]) {
        byte_chars[b] = encode_utf8({static_cast<char32_t>(next++)});
      }
    }
  }

  std::vector<int> bpe(const std::string &piece) const {
    // Byte-level encode the piece into UTF-8 chars, then merge by rank.
    std::vector<std::string> symbols;
    for (const unsigned char c : piece) symbols.push_back(byte_chars[c]);
    if (symbols.empty()) return {};
    for (;;) {
      int best_rank = -1;
      std::size_t best_index = 0;
      for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
        const auto it = merge_ranks.find(symbols[i] + ' ' + symbols[i + 1]);
        if (it != merge_ranks.end() && (best_rank < 0 || it->second < best_rank)) {
          best_rank = it->second;
          best_index = i;
        }
      }
      if (best_rank < 0) break;
      const std::string left = symbols[best_index];
      const std::string right = symbols[best_index + 1];
      const std::string merged = left + right;
      std::vector<std::string> next;
      next.reserve(symbols.size() - 1);
      for (std::size_t i = 0; i < symbols.size();) {
        if (i + 1 < symbols.size() && symbols[i] == left && symbols[i + 1] == right) {
          next.push_back(merged);
          i += 2;
        } else {
          next.push_back(symbols[i]);
          ++i;
        }
      }
      symbols = std::move(next);
    }
    std::vector<int> ids;
    ids.reserve(symbols.size());
    for (const std::string &symbol : symbols) {
      const auto it = vocab_ids.find(symbol);
      if (it == vocab_ids.end()) return {};
      ids.push_back(it->second);
    }
    return ids;
  }

  void encode_plain(const std::string &segment, std::vector<int> *out) const {
    const std::string normalized = normalize_segment(segment);
    if (normalized.empty()) return;
    const std::u16string text = utf8_to_utf16(normalized);
    UErrorCode status = U_ZERO_ERROR;
    uregex_setText(regex, reinterpret_cast<const UChar *>(text.data()), static_cast<int32_t>(text.size()), &status);
    while (uregex_findNext(regex, &status) && U_SUCCESS(status)) {
      const int32_t start = uregex_start(regex, 0, &status);
      const int32_t end = uregex_end(regex, 0, &status);
      const std::u16string piece16 = text.substr(static_cast<std::size_t>(start), static_cast<std::size_t>(end - start));
      const std::string piece = utf16_to_utf8(piece16);
      const std::vector<int> ids = bpe(piece);
      out->insert(out->end(), ids.begin(), ids.end());
    }
  }

  void encode_raw(const std::string &text, std::vector<int> *out) const {
    std::string buffer;
    std::size_t i = 0;
    while (i < text.size()) {
      int matched_id = -1;
      std::size_t matched_len = 0;
      for (const auto &entry : added) {
        if (entry.first.size() > matched_len && text.compare(i, entry.first.size(), entry.first) == 0) {
          matched_len = entry.first.size();
          matched_id = entry.second;
        }
      }
      if (matched_id >= 0) {
        if (!buffer.empty()) {
          encode_plain(buffer, out);
          buffer.clear();
        }
        out->push_back(matched_id);
        i += matched_len;
      } else {
        buffer.push_back(text[i]);
        ++i;
      }
    }
    if (!buffer.empty()) encode_plain(buffer, out);
  }
};

WemmTokenizer WemmTokenizer::load(const std::string &tokenizer_json_path) {
  WemmTokenizer tokenizer;
  auto impl = std::make_shared<Impl>();
  impl->build_byte_table();
  const Json root = Json::parse(read_file_text(tokenizer_json_path));

  const Json &model = root.at("model");
  for (const auto &entry : model.at("vocab").as_object()) {
    const int id = entry.second.as_int();
    if (id < 0) throw std::runtime_error("negative token id in tokenizer.json");
    if (static_cast<std::size_t>(id) >= impl->vocab.size()) impl->vocab.resize(static_cast<std::size_t>(id) + 1);
    impl->vocab[static_cast<std::size_t>(id)] = entry.first;
    impl->vocab_ids.emplace(entry.first, id);
  }
  int rank = 0;
  for (const Json &merge : model.at("merges").as_array()) {
    if (!merge.is_array() || merge.as_array().size() != 2) continue;
    const std::string key = merge.as_array()[0].as_string() + ' ' + merge.as_array()[1].as_string();
    impl->merge_ranks.emplace(key, rank++);
  }
  if (root.contains("added_tokens")) {
    for (const Json &entry : root.at("added_tokens").as_array()) {
      const int id = entry.at("id").as_int();
      const std::string content = entry.at("content").as_string();
      impl->added.emplace_back(content, id);
      if (static_cast<std::size_t>(id) >= impl->vocab.size()) impl->vocab.resize(static_cast<std::size_t>(id) + 1);
      if (impl->vocab[static_cast<std::size_t>(id)].empty()) impl->vocab[static_cast<std::size_t>(id)] = content;
      impl->vocab_ids.emplace(content, id);
      if (content == "<embedding>") impl->embedding_id = id;
    }
    std::sort(impl->added.begin(), impl->added.end(), [](const auto &a, const auto &b) {
      if (a.first.size() != b.first.size()) return a.first.size() > b.first.size();
      return a.second < b.second;
    });
  }
  // Compile the pre-tokenizer split regex from tokenizer.json.
  const Json &pre = root.at("pre_tokenizer");
  std::string pattern;
  auto find_regex = [&](const Json &node, auto &&self) -> void {
    if (node.is_object()) {
      if (node.contains("Regex") && node.at("Regex").is_string()) {
        pattern = node.at("Regex").as_string();
        return;
      }
      for (const auto &entry : node.as_object()) self(entry.second, self);
    } else if (node.is_array()) {
      for (const Json &child : node.as_array()) self(child, self);
    }
  };
  find_regex(pre, find_regex);
  if (pattern.empty()) throw std::runtime_error("tokenizer.json has no pre_tokenizer regex");
  UParseError parse_error{};
  UErrorCode status = U_ZERO_ERROR;
  impl->regex = uregex_openC(pattern.c_str(), 0, &parse_error, &status);
  if (U_FAILURE(status) || impl->regex == nullptr) {
    throw std::runtime_error("cannot compile tokenizer pre_tokenizer regex");
  }
  tokenizer.impl_ = impl;
  tokenizer.embedding_token_id_ = impl->embedding_id;
  return tokenizer;
}

bool WemmTokenizer::encode_rendered_prompt(const std::string &rendered, std::vector<int> *ids,
                                           std::string *error) const {
  if (!impl_) {
    if (error) *error = "tokenizer not loaded";
    return false;
  }
  ids->clear();
  impl_->encode_raw(rendered, ids);
  if (embedding_token_id_ >= 0) ids->push_back(embedding_token_id_);
  return true;
}

bool WemmTokenizer::encode_prompt(const std::string &text, std::vector<int> *ids, std::string *error) const {
  if (!impl_) {
    if (error) *error = "tokenizer not loaded";
    return false;
  }
  const std::string rendered = "\n<|im_start|>user\n" + python_strip(text) + "<|im_end|>\n";
  return encode_rendered_prompt(rendered, ids, error);
}

int WemmTokenizer::vocab_size() const {
  return impl_ ? static_cast<int>(impl_->vocab.size()) : 0;
}

std::string WemmTokenizer::token_text(int id) const {
  if (!impl_ || id < 0 || static_cast<std::size_t>(id) >= impl_->vocab.size()) return {};
  return impl_->vocab[static_cast<std::size_t>(id)];
}

}  // namespace ghostane
