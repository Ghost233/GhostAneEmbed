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
#include "wemm_task_prompt.h"

namespace ghostane {
namespace {

std::string read_file_text(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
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
  // Legacy WeMM 0.9B/3B/5B tokenizer.json normalizers are Sequence[Replace(\n$,""), NFC].
  // Omni-9B's tokenizer.json uses NFC only and must preserve template newlines (official
  // tokenizer emits leading/trailing newline id 198 around the user turn).
  bool strip_trailing_newlines = true;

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
    const std::string normalized = strip_trailing_newlines ? normalize_segment(segment) : nfc_normalize(segment);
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

bool WemmTokenizer::from_gguf_metadata(const gguf::Metadata &metadata, WemmTokenizer *out,
                                         std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    return false;
  };
  auto meta = [&](const char *key) -> const gguf::MetaValue * {
    const auto it = metadata.values.find(key);
    return it == metadata.values.end() ? nullptr : &it->second;
  };
  const gguf::MetaValue *model = meta("tokenizer.ggml.model");
  if (model == nullptr || model->kind != gguf::MetaValue::Kind::String || model->string != "gpt2") {
    return fail("WeMM GGUF tokenizer.ggml.model is missing or not 'gpt2'");
  }
  const gguf::MetaValue *pre = meta("tokenizer.ggml.pre");
  if (pre == nullptr || pre->kind != gguf::MetaValue::Kind::String || pre->string != "qwen35") {
    return fail("WeMM GGUF tokenizer.ggml.pre is missing or not 'qwen35'");
  }
  const gguf::MetaValue *nfc = meta("tokenizer.ggml.normalizer.nfc");
  if (nfc == nullptr || nfc->kind != gguf::MetaValue::Kind::Bool || !nfc->boolean) {
    return fail("WeMM GGUF tokenizer.ggml.normalizer.nfc must be true for the Qwen3.5 tokenizer");
  }
  const gguf::MetaValue *tokens = meta("tokenizer.ggml.tokens");
  if (tokens == nullptr || tokens->kind != gguf::MetaValue::Kind::Strings || tokens->strings.empty()) {
    return fail("WeMM GGUF tokenizer.ggml.tokens must be a non-empty string array");
  }
  const gguf::MetaValue *types = meta("tokenizer.ggml.token_type");
  if (types == nullptr || types->kind != gguf::MetaValue::Kind::Integers ||
      types->integers.size() != tokens->strings.size()) {
    return fail("WeMM GGUF tokenizer.ggml.token_type must be an integer array matching tokens (" +
                std::to_string(tokens->strings.size()) + " entries)");
  }
  const gguf::MetaValue *merges = meta("tokenizer.ggml.merges");
  if (merges == nullptr || merges->kind != gguf::MetaValue::Kind::Strings || merges->strings.empty()) {
    return fail("WeMM GGUF tokenizer.ggml.merges must be a non-empty string array");
  }
  auto impl = std::make_shared<Impl>();
  impl->build_byte_table();
  impl->vocab.resize(tokens->strings.size());
  impl->embedding_id = -1;
  for (std::size_t id = 0; id < tokens->strings.size(); ++id) {
    const std::string &piece = tokens->strings[id];
    const std::int64_t type = types->integers[id];
    if (type != 1 && type != 3 && type != 4) {
      return fail("WeMM GGUF tokenizer.ggml.token_type[" + std::to_string(id) + "]=" + std::to_string(type) +
                  " is unsupported (expected 1 normal, 3 control or 4 user-defined)");
    }
    impl->vocab[id] = piece;
    impl->vocab_ids.emplace(piece, static_cast<int>(id));
    if (type != 1) impl->added.emplace_back(piece, static_cast<int>(id));
    if (piece == "<embedding>") {
      if (impl->embedding_id >= 0 && impl->embedding_id != static_cast<int>(id)) {
        return fail("WeMM GGUF tokenizer.ggml.tokens contains duplicate <embedding> tokens");
      }
      impl->embedding_id = static_cast<int>(id);
    }
  }
  if (impl->embedding_id < 0) {
    return fail("WeMM GGUF tokenizer.ggml.tokens has no <embedding> token");
  }
  const gguf::MetaValue *eos = meta("tokenizer.ggml.eos_token_id");
  if (eos == nullptr || eos->kind != gguf::MetaValue::Kind::Integer || eos->integer != impl->embedding_id) {
    return fail("WeMM GGUF tokenizer.ggml.eos_token_id must equal the <embedding> token id " +
                std::to_string(impl->embedding_id));
  }
  for (std::size_t rank = 0; rank < merges->strings.size(); ++rank) {
    const std::string &merge = merges->strings[rank];
    const std::size_t space = merge.find(' ');
    if (space == std::string::npos || space == 0 || space + 1 >= merge.size() ||
        merge.find(' ', space + 1) != std::string::npos) {
      return fail("WeMM GGUF tokenizer.ggml.merges[" + std::to_string(rank) +
                  "] is malformed (expected 'left right' joined by a single space)");
    }
    impl->merge_ranks.emplace(merge, static_cast<int>(rank));
  }
  std::sort(impl->added.begin(), impl->added.end(), [](const auto &a, const auto &b) {
    if (a.first.size() != b.first.size()) return a.first.size() > b.first.size();
    return a.second < b.second;
  });
  // Fixed Qwen3.5 byte-level pre-tokenizer split regex (tokenizer.ggml.pre=qwen35).
  static const char *kQwen35PretokenizerRegex =
      R"REGEX((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)REGEX";
  UParseError parse_error{};
  UErrorCode status = U_ZERO_ERROR;
  impl->regex = uregex_openC(kQwen35PretokenizerRegex, 0, &parse_error, &status);
  if (U_FAILURE(status) || impl->regex == nullptr) {
    return fail("cannot compile WeMM GGUF tokenizer qwen35 pre-tokenizer regex");
  }
  if (out != nullptr) {
    WemmTokenizer tokenizer;
    tokenizer.impl_ = impl;
    tokenizer.embedding_token_id_ = impl->embedding_id;
    *out = std::move(tokenizer);
  }
  if (error != nullptr) error->clear();
  return true;
}

WemmTokenizer WemmTokenizer::load(const std::string &tokenizer_json_path) {
  WemmTokenizer tokenizer;
  auto impl = std::make_shared<Impl>();
  impl->build_byte_table();
  const Json root = Json::parse(read_file_text(tokenizer_json_path));

  // Respect the checkpoint normalizer declaration instead of applying legacy newline
  // stripping to tokenizers whose normalizer is NFC-only (Omni-9B).
  // Compatibility decision for an omitted/unknown declaration: keep the historical
  // legacy newline-stripping behavior so existing no-normalizer fixtures and GGUF
  // imports remain byte-identical. An explicit NFC normalizer disables stripping;
  // an explicit Sequence containing Replace(\n$,"") enables it.
  impl->strip_trailing_newlines = true;
  if (root.contains("normalizer") && root.at("normalizer").is_object()) {
    const Json &normalizer = root.at("normalizer");
    if (normalizer.contains("type") && normalizer.at("type").is_string()) {
      const std::string normalizer_type = normalizer.at("type").as_string();
      if (normalizer_type == "NFC") {
        impl->strip_trailing_newlines = false;
      } else if (normalizer_type == "Sequence" && normalizer.contains("normalizers") &&
                 normalizer.at("normalizers").is_array()) {
        bool saw_known_normalizer = false;
        bool has_legacy_trailing_newline_strip = false;
        for (const Json &item : normalizer.at("normalizers").as_array()) {
          if (!item.is_object() || !item.contains("type") || !item.at("type").is_string()) continue;
          const std::string item_type = item.at("type").as_string();
          if (item_type == "NFC") {
            saw_known_normalizer = true;
          } else if (item_type == "Replace" && item.contains("pattern") &&
                     item.at("pattern").is_object() && item.at("pattern").contains("Regex") &&
                     item.at("pattern").at("Regex").is_string()) {
            saw_known_normalizer = true;
            if (item.at("pattern").at("Regex").as_string() == "\\n$" && item.contains("content") &&
                item.at("content").is_string() && item.at("content").as_string().empty()) {
              has_legacy_trailing_newline_strip = true;
            }
          }
        }
        if (saw_known_normalizer) impl->strip_trailing_newlines = has_legacy_trailing_newline_strip;
      }
    }
  }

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
  const std::string rendered = "\n<|im_start|>user\n" + trim_python_whitespace(text) + "<|im_end|>\n";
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
