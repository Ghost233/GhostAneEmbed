#include "tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <queue>
#include <utility>

#include "json_dom.h"
#include "utf8.h"

namespace ghostane {
namespace {

std::uint64_t pair_key(std::uint32_t left, std::uint32_t right) {
  return (static_cast<std::uint64_t>(left) << 32) | static_cast<std::uint64_t>(right);
}

bool parse_byte_token(const std::string &piece, std::uint8_t *byte) {
  if (piece.size() != 6 || piece.compare(0, 3, "<0x") != 0 || piece[5] != '>') return false;
  auto hex = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  const int high = hex(piece[3]);
  const int low = hex(piece[4]);
  if (high < 0 || low < 0) return false;
  *byte = static_cast<std::uint8_t>((high << 4) | low);
  return true;
}

const gguf::MetaValue *find_meta(const gguf::Metadata &metadata, const std::string &key) {
  const auto it = metadata.values.find(key);
  return it == metadata.values.end() ? nullptr : &it->second;
}

struct MergeCandidate {
  std::uint32_t rank;
  std::uint32_t pos;
  std::uint32_t new_id;
};

struct MergeCandidateLater {
  bool operator()(const MergeCandidate &a, const MergeCandidate &b) const {
    if (a.rank != b.rank) return a.rank > b.rank;
    return a.pos > b.pos;
  }
};

}  // namespace

GemmaTokenizer::GemmaTokenizer() = default;
GemmaTokenizer::~GemmaTokenizer() = default;

std::shared_ptr<const GemmaTokenizer> GemmaTokenizer::load_from_gguf(const std::string &path,
                                                                     std::string *error) {
  std::string gguf_error;
  std::optional<gguf::Metadata> metadata = gguf::read_metadata(path, &gguf_error);
  if (!metadata.has_value()) {
    if (error) *error = gguf_error;
    return nullptr;
  }
  return from_metadata(*metadata, path, error);
}

std::shared_ptr<const GemmaTokenizer> GemmaTokenizer::from_metadata(const gguf::Metadata &metadata,
                                                                    const std::string &source_name,
                                                                    std::string *error) {
  auto fail = [&](const std::string &message) -> std::shared_ptr<const GemmaTokenizer> {
    if (error) *error = "'" + source_name + "': " + message;
    return nullptr;
  };

  const gguf::MetaValue *model = find_meta(metadata, "tokenizer.ggml.model");
  if (model == nullptr || model->kind != gguf::MetaValue::Kind::String) {
    return fail("missing tokenizer metadata 'tokenizer.ggml.model'");
  }
  if (model->string != "gemma4") {
    return fail("unsupported tokenizer model '" + model->string + "' (expected 'gemma4')");
  }
  auto require_flag = [&](const char *key, bool expected) -> bool {
    const gguf::MetaValue *flag = find_meta(metadata, key);
    if (flag == nullptr) return true;
    if (flag->kind != gguf::MetaValue::Kind::Bool || flag->boolean != expected) {
      if (error) {
        *error = "'" + source_name + "': unsupported tokenizer configuration: '" + key +
                 "' must be " + (expected ? "true" : "false");
      }
      return false;
    }
    return true;
  };
  // The official post-processor always adds <bos> before and <eos> after the
  // sequence, and the normalizer does not add a space prefix. Refuse files
  // that declare a different configuration instead of silently diverging.
  if (!require_flag("tokenizer.ggml.add_bos_token", true) ||
      !require_flag("tokenizer.ggml.add_eos_token", true) ||
      !require_flag("tokenizer.ggml.add_sep_token", false) ||
      !require_flag("tokenizer.ggml.add_space_prefix", false)) {
    return nullptr;
  }

  const gguf::MetaValue *tokens = find_meta(metadata, "tokenizer.ggml.tokens");
  if (tokens == nullptr || tokens->kind != gguf::MetaValue::Kind::Strings || tokens->strings.empty()) {
    return fail("missing tokenizer metadata 'tokenizer.ggml.tokens'");
  }
  const gguf::MetaValue *types = find_meta(metadata, "tokenizer.ggml.token_type");
  if (types == nullptr || types->kind != gguf::MetaValue::Kind::Integers) {
    return fail("missing tokenizer metadata 'tokenizer.ggml.token_type'");
  }
  if (types->integers.size() != tokens->strings.size()) {
    return fail("tokenizer metadata 'tokenizer.ggml.token_type' has " +
                std::to_string(types->integers.size()) + " entries but 'tokenizer.ggml.tokens' has " +
                std::to_string(tokens->strings.size()));
  }
  const gguf::MetaValue *merges = find_meta(metadata, "tokenizer.ggml.merges");
  if (merges == nullptr || merges->kind != gguf::MetaValue::Kind::Strings) {
    return fail("missing tokenizer metadata 'tokenizer.ggml.merges'");
  }
  if (tokens->strings.size() > 0xFFFFFFFFull) return fail("vocabulary is too large");

  auto tokenizer = std::shared_ptr<GemmaTokenizer>(new GemmaTokenizer());
  const std::size_t vocab_size = tokens->strings.size();
  tokenizer->pieces_ = tokens->strings;
  tokenizer->special_.assign(vocab_size, 0);
  tokenizer->vocab_.reserve(vocab_size * 2);
  for (std::size_t id = 0; id < vocab_size; ++id) {
    const std::string &piece = tokenizer->pieces_[id];
    if (!utf8::is_valid(piece)) {
      return fail("token " + std::to_string(id) + " is not valid UTF-8");
    }
    if (!tokenizer->vocab_.emplace(piece, static_cast<std::uint32_t>(id)).second) {
      return fail("duplicate vocabulary token '" + piece + "'");
    }
    const std::int64_t type = types->integers[id];
    // GGUF token types 3 (CONTROL) and 4 (USER_DEFINED) are the added tokens
    // that the official tokenizer.json lists in added_tokens.
    if (type == 3 || type == 4) {
      tokenizer->special_[id] = 1;
      tokenizer->added_tokens_.push_back({piece, static_cast<int64_t>(id)});
    }
  }
  std::stable_sort(tokenizer->added_tokens_.begin(), tokenizer->added_tokens_.end(),
                   [](const AddedToken &a, const AddedToken &b) { return a.content.size() > b.content.size(); });

  auto token_id = [&](const char *key, const char *fallback_token, int64_t *out) -> bool {
    if (const gguf::MetaValue *value = find_meta(metadata, key)) {
      if (value->kind != gguf::MetaValue::Kind::Integer) {
        if (error) *error = "'" + source_name + "': tokenizer metadata '" + key + "' is not an integer";
        return false;
      }
      if (value->integer < 0 || static_cast<std::uint64_t>(value->integer) >= vocab_size) {
        if (error) {
          *error = "'" + source_name + "': tokenizer metadata '" + key + "' is out of range";
        }
        return false;
      }
      *out = value->integer;
      return true;
    }
    const auto it = tokenizer->vocab_.find(fallback_token);
    if (it == tokenizer->vocab_.end()) {
      if (error) *error = "'" + source_name + "': missing tokenizer metadata '" + key + "'";
      return false;
    }
    *out = static_cast<int64_t>(it->second);
    return true;
  };
  int64_t unknown_id = -1;
  if (!token_id("tokenizer.ggml.bos_token_id", "<bos>", &tokenizer->bos_id_) ||
      !token_id("tokenizer.ggml.eos_token_id", "<eos>", &tokenizer->eos_id_) ||
      !token_id("tokenizer.ggml.unknown_token_id", "<unk>", &unknown_id)) {
    return nullptr;
  }

  tokenizer->merge_count_ = merges->strings.size();
  tokenizer->merges_.reserve(merges->strings.size() * 2);
  for (std::size_t rank = 0; rank < merges->strings.size(); ++rank) {
    const std::string &line = merges->strings[rank];
    const std::size_t space = line.find(' ');
    if (space == std::string::npos || space == 0 || space + 1 >= line.size() ||
        line.find(' ', space + 1) != std::string::npos) {
      return fail("malformed merge at rank " + std::to_string(rank) + ": '" + line + "'");
    }
    const std::string left = line.substr(0, space);
    const std::string right = line.substr(space + 1);
    const auto left_it = tokenizer->vocab_.find(left);
    const auto right_it = tokenizer->vocab_.find(right);
    if (left_it == tokenizer->vocab_.end() || right_it == tokenizer->vocab_.end()) {
      return fail("merge at rank " + std::to_string(rank) + " references an unknown token: '" + line + "'");
    }
    const auto merged_it = tokenizer->vocab_.find(left + right);
    if (merged_it == tokenizer->vocab_.end()) {
      return fail("merge at rank " + std::to_string(rank) + " has no vocabulary entry for '" + left + right + "'");
    }
    // Official tokenizers collects merges into a hash map, so a later
    // duplicate pair wins; the rank remains the later position.
    tokenizer->merges_[pair_key(left_it->second, right_it->second)] =
        Merge{static_cast<std::uint32_t>(rank), merged_it->second};
  }

  tokenizer->byte_ids_.assign(256, -1);
  for (int b = 0; b < 256; ++b) {
    char code[8];
    std::snprintf(code, sizeof(code), "<0x%02X>", static_cast<unsigned>(b));
    const auto it = tokenizer->vocab_.find(code);
    if (it == tokenizer->vocab_.end()) {
      return fail(std::string("missing byte-fallback token '") + code + "'");
    }
    tokenizer->byte_ids_[static_cast<std::size_t>(b)] = it->second;
  }
  return tokenizer;
}


std::shared_ptr<const GemmaTokenizer> GemmaTokenizer::load_from_tokenizer_json(const std::string &path,
                                                                              std::string *error) {
  auto fail = [&](const std::string &message) -> std::shared_ptr<const GemmaTokenizer> {
    if (error) *error = "'" + path + "': " + message;
    return nullptr;
  };
  std::ifstream in(path, std::ios::binary);
  if (!in) return fail("cannot open tokenizer.json");
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  try {
    const Json root = Json::parse(text);
    if (!root.is_object()) return fail("invalid tokenizer.json: root must be an object");
    const Json &model = root.at("model");
    if (!model.is_object()) return fail("invalid tokenizer.json: 'model' must be an object");
    const std::string model_type = model.at("type").as_string();
    if (model_type != "BPE") {
      return fail("unsupported tokenizer model '" + model_type + "' (expected 'BPE')");
    }
    if (!model.contains("byte_fallback") || !model.at("byte_fallback").is_bool() ||
        !model.at("byte_fallback").as_bool()) {
      return fail("unsupported tokenizer configuration: 'byte_fallback' must be true");
    }
    const Json &vocab = model.at("vocab");
    if (!vocab.is_object() || vocab.as_object().empty()) {
      return fail("missing tokenizer.json 'model.vocab'");
    }
    auto tokenizer = std::shared_ptr<GemmaTokenizer>(new GemmaTokenizer());
    std::size_t max_id = 0;
    for (const auto &entry : vocab.as_object()) {
      const long long id = entry.second.as_int64();
      if (id < 0 || id > 0x100000) return fail("token '" + entry.first + "' has an invalid id");
      max_id = std::max(max_id, static_cast<std::size_t>(id));
    }
    const std::size_t vocab_size = max_id + 1;
    tokenizer->pieces_.resize(vocab_size);
    std::vector<std::uint8_t> seen(vocab_size, 0);
    tokenizer->vocab_.reserve(vocab.as_object().size() * 2);
    for (const auto &entry : vocab.as_object()) {
      const std::size_t id = static_cast<std::size_t>(entry.second.as_int64());
      if (seen[id]) return fail("duplicate token id " + std::to_string(id) + " in tokenizer.json");
      seen[id] = 1;
      if (!utf8::is_valid(entry.first)) return fail("token " + std::to_string(id) + " is not valid UTF-8");
      tokenizer->pieces_[id] = entry.first;
      if (!tokenizer->vocab_.emplace(entry.first, static_cast<std::uint32_t>(id)).second) {
        return fail("duplicate vocabulary token '" + entry.first + "'");
      }
    }
    for (std::size_t id = 0; id < vocab_size; ++id) {
      if (!seen[id]) return fail("vocabulary ids are not contiguous: missing id " + std::to_string(id));
    }
    if (vocab_size > 0xFFFFFFFFull) return fail("vocabulary is too large");

    tokenizer->special_.assign(vocab_size, 0);
    if (!root.contains("added_tokens") || !root.at("added_tokens").is_array()) {
      return fail("missing tokenizer.json 'added_tokens' array");
    }
    for (const Json &entry : root.at("added_tokens").as_array()) {
      if (!entry.is_object()) return fail("invalid added_tokens entry in tokenizer.json");
      const long long id = entry.at("id").as_int64();
      if (id < 0 || static_cast<std::size_t>(id) >= vocab_size) {
        return fail("added token id out of range in tokenizer.json");
      }
      const std::string content = entry.at("content").as_string();
      if (!utf8::is_valid(content)) return fail("added token content is not valid UTF-8");
      if (tokenizer->pieces_[static_cast<std::size_t>(id)] != content) {
        return fail("added token '" + content + "' does not match vocabulary piece at id " +
                    std::to_string(id));
      }
      if (entry.contains("special") && entry.at("special").is_bool() && entry.at("special").as_bool()) {
        tokenizer->special_[static_cast<std::size_t>(id)] = 1;
      }
      tokenizer->added_tokens_.push_back({content, id});
    }
    std::stable_sort(tokenizer->added_tokens_.begin(), tokenizer->added_tokens_.end(),
                     [](const AddedToken &a, const AddedToken &b) { return a.content.size() > b.content.size(); });

    const Json &normalizer = root.at("normalizer");
    if (!normalizer.is_object() || normalizer.at("type").as_string() != "Replace" ||
        normalizer.at("pattern").at("String").as_string() != " " ||
        normalizer.at("content").as_string() != "\xE2\x96\x81") {
      return fail("unsupported tokenizer normalizer: expected Replace(' ' -> '▁')");
    }
    const Json &pre_tokenizer = root.at("pre_tokenizer");
    if (!pre_tokenizer.is_object() || pre_tokenizer.at("type").as_string() != "Split" ||
        pre_tokenizer.at("pattern").at("String").as_string() != " " ||
        pre_tokenizer.at("behavior").as_string() != "MergedWithPrevious" ||
        (pre_tokenizer.contains("invert") && pre_tokenizer.at("invert").as_bool())) {
      return fail("unsupported tokenizer pre_tokenizer: expected Split(' ', MergedWithPrevious)");
    }
    const Json &post = root.at("post_processor");
    if (!post.is_object() || post.at("type").as_string() != "TemplateProcessing") {
      return fail("unsupported tokenizer post_processor: expected TemplateProcessing");
    }
    const auto &single = post.at("single").as_array();
    auto special_marker = [](const Json &part) -> std::string {
      if (!part.is_object() || !part.contains("SpecialToken")) return {};
      const Json &special = part.at("SpecialToken");
      if (!special.is_object() || !special.contains("id") || !special.at("id").is_string()) return {};
      return special.at("id").as_string();
    };
    if (single.size() < 3 || special_marker(single.front()) != "<bos>" ||
        special_marker(single.back()) != "<eos>") {
      return fail("unsupported tokenizer post_processor: expected <bos> + sequence + <eos>");
    }
    const Json &decoder = root.at("decoder");
    const auto &decoders = decoder.at("decoders").as_array();
    if (!decoder.is_object() || decoder.at("type").as_string() != "Sequence" || decoders.size() != 3 ||
        decoders[0].at("type").as_string() != "Replace" ||
        decoders[0].at("pattern").at("String").as_string() != "\xE2\x96\x81" ||
        decoders[0].at("content").as_string() != " " || decoders[1].at("type").as_string() != "ByteFallback" ||
        decoders[2].at("type").as_string() != "Fuse") {
      return fail("unsupported tokenizer decoder: expected Replace + ByteFallback + Fuse");
    }

    const Json &merges = model.at("merges");
    if (!merges.is_array()) return fail("missing tokenizer.json 'model.merges'");
    tokenizer->merge_count_ = merges.as_array().size();
    tokenizer->merges_.reserve(merges.as_array().size() * 2);
    for (std::size_t rank = 0; rank < merges.as_array().size(); ++rank) {
      const Json &item = merges.as_array()[rank];
      if (!item.is_array() || item.as_array().size() != 2 || !item.as_array()[0].is_string() ||
          !item.as_array()[1].is_string()) {
        return fail("malformed merge at rank " + std::to_string(rank) + " in tokenizer.json");
      }
      const std::string left = item.as_array()[0].as_string();
      const std::string right = item.as_array()[1].as_string();
      const auto left_it = tokenizer->vocab_.find(left);
      const auto right_it = tokenizer->vocab_.find(right);
      if (left_it == tokenizer->vocab_.end() || right_it == tokenizer->vocab_.end()) {
        return fail("merge at rank " + std::to_string(rank) + " references an unknown token: '" + left + " " +
                    right + "'");
      }
      const auto merged_it = tokenizer->vocab_.find(left + right);
      if (merged_it == tokenizer->vocab_.end()) {
        return fail("merge at rank " + std::to_string(rank) + " has no vocabulary entry for '" + left + right +
                    "'");
      }
      tokenizer->merges_[pair_key(left_it->second, right_it->second)] =
          Merge{static_cast<std::uint32_t>(rank), merged_it->second};
    }

    tokenizer->byte_ids_.assign(256, -1);
    for (int b = 0; b < 256; ++b) {
      char code[8];
      std::snprintf(code, sizeof(code), "<0x%02X>", static_cast<unsigned>(b));
      const auto it = tokenizer->vocab_.find(code);
      if (it == tokenizer->vocab_.end()) {
        return fail(std::string("missing byte-fallback token '") + code + "'");
      }
      tokenizer->byte_ids_[static_cast<std::size_t>(b)] = it->second;
    }
    auto required_token = [&](const char *piece, int64_t *out) -> bool {
      const auto it = tokenizer->vocab_.find(piece);
      if (it == tokenizer->vocab_.end()) return false;
      *out = static_cast<int64_t>(it->second);
      return true;
    };
    int64_t unknown_id = -1;
    if (!required_token("<bos>", &tokenizer->bos_id_) || !required_token("<eos>", &tokenizer->eos_id_) ||
        !required_token("<unk>", &unknown_id)) {
      return fail("tokenizer.json vocabulary is missing required <bos>/<eos>/<unk> tokens");
    }
    return tokenizer;
  } catch (const JsonError &e) {
    return fail(std::string("invalid tokenizer.json: ") + e.what());
  } catch (const std::exception &e) {
    return fail(std::string("invalid tokenizer.json: ") + e.what());
  }
}

const std::string &GemmaTokenizer::piece(int64_t id) const {
  static const std::string kEmpty;
  if (id < 0 || static_cast<std::uint64_t>(id) >= pieces_.size()) return kEmpty;
  return pieces_[static_cast<std::size_t>(id)];
}

bool GemmaTokenizer::is_special(int64_t id) const {
  if (id < 0 || static_cast<std::uint64_t>(id) >= special_.size()) return false;
  return special_[static_cast<std::size_t>(id)] != 0;
}

std::vector<std::uint32_t> GemmaTokenizer::bpe_segment(std::string_view normalized) const {
  std::vector<std::uint32_t> ids;
  ids.reserve(normalized.size());
  std::size_t pos = 0;
  while (pos < normalized.size()) {
    const std::size_t start = pos;
    utf8::next_code_point(normalized, pos);
    const std::string_view character = normalized.substr(start, pos - start);
    const auto it = vocab_.find(std::string(character));
    if (it != vocab_.end()) {
      ids.push_back(it->second);
      continue;
    }
    // The loader verifies all 256 byte-fallback tokens exist, matching the
    // official tokenizer's byte_fallback=true configuration.
    for (const char raw : character) {
      ids.push_back(static_cast<std::uint32_t>(byte_ids_[static_cast<unsigned char>(raw)]));
    }
  }

  const std::size_t n = ids.size();
  if (n < 2) return ids;
  std::vector<std::int32_t> prev(n);
  std::vector<std::int32_t> next(n);
  std::vector<std::uint8_t> alive(n, 1);
  for (std::size_t i = 0; i < n; ++i) {
    prev[i] = static_cast<std::int32_t>(i) - 1;
    next[i] = (i + 1 < n) ? static_cast<std::int32_t>(i + 1) : -1;
  }
  std::priority_queue<MergeCandidate, std::vector<MergeCandidate>, MergeCandidateLater> queue;
  for (std::size_t i = 0; i + 1 < n; ++i) {
    const auto it = merges_.find(pair_key(ids[i], ids[i + 1]));
    if (it != merges_.end()) queue.push({it->second.rank, static_cast<std::uint32_t>(i), it->second.new_id});
  }
  while (!queue.empty()) {
    const MergeCandidate top = queue.top();
    queue.pop();
    const std::size_t pos = top.pos;
    if (!alive[pos] || next[pos] == -1) continue;
    const std::size_t right = static_cast<std::size_t>(next[pos]);
    if (!alive[right]) continue;
    const auto it = merges_.find(pair_key(ids[pos], ids[right]));
    if (it == merges_.end() || it->second.new_id != top.new_id) continue;

    ids[pos] = top.new_id;
    alive[right] = 0;
    next[pos] = next[right];
    if (next[right] != -1) prev[static_cast<std::size_t>(next[right])] = static_cast<std::int32_t>(pos);
    const std::int32_t p = prev[pos];
    if (p != -1) {
      const auto prev_merge = merges_.find(pair_key(ids[static_cast<std::size_t>(p)], ids[pos]));
      if (prev_merge != merges_.end()) {
        queue.push({prev_merge->second.rank, static_cast<std::uint32_t>(p), prev_merge->second.new_id});
      }
    }
    const std::int32_t q = next[pos];
    if (q != -1) {
      const auto next_merge = merges_.find(pair_key(ids[pos], ids[static_cast<std::size_t>(q)]));
      if (next_merge != merges_.end()) {
        queue.push({next_merge->second.rank, static_cast<std::uint32_t>(pos), next_merge->second.new_id});
      }
    }
  }
  std::vector<std::uint32_t> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    if (alive[i]) out.push_back(ids[i]);
  }
  return out;
}

void GemmaTokenizer::append_segment(std::vector<int64_t> *out, std::string_view buffer) const {
  if (buffer.empty()) return;
  // Official normalizer: Replace(pattern=" ", content="▁") over the segment
  // between added tokens. "▁" is U+2581 (E2 96 81).
  std::string normalized;
  normalized.reserve(buffer.size() + 8);
  for (const char c : buffer) {
    if (c == ' ') {
      normalized += "\xE2\x96\x81";
    } else {
      normalized.push_back(c);
    }
  }
  const std::vector<std::uint32_t> ids = bpe_segment(normalized);
  out->reserve(out->size() + ids.size());
  for (const std::uint32_t id : ids) out->push_back(static_cast<int64_t>(id));
}

std::vector<int64_t> GemmaTokenizer::encode(std::string_view text, const TokenizeOptions &options) const {
  std::vector<int64_t> out;
  std::string buffer;
  if (!options.parse_special) {
    append_segment(&out, text);
  } else {
    std::size_t i = 0;
    while (i < text.size()) {
      const AddedToken *matched = nullptr;
      for (const AddedToken &token : added_tokens_) {
        if (i + token.content.size() <= text.size() &&
            text.compare(i, token.content.size(), token.content) == 0) {
          matched = &token;
          break;
        }
      }
      if (matched != nullptr) {
        append_segment(&out, buffer);
        buffer.clear();
        out.push_back(matched->id);
        i += matched->content.size();
      } else {
        buffer.push_back(text[i]);
        ++i;
      }
    }
    append_segment(&out, buffer);
  }
  if (options.add_special) {
    std::vector<int64_t> with_specials;
    with_specials.reserve(out.size() + 2);
    with_specials.push_back(bos_id_);
    with_specials.insert(with_specials.end(), out.begin(), out.end());
    with_specials.push_back(eos_id_);
    return with_specials;
  }
  return out;
}

std::string GemmaTokenizer::decode(const std::vector<int64_t> &ids, const DecodeOptions &options) const {
  // Decoder chain from tokenizer.json: Sequence(Replace("▁" -> " "),
  // ByteFallback, Fuse). Streaming id by id is equivalent to the chain.
  std::string out;
  std::string pending_bytes;
  auto flush_bytes = [&]() {
    if (pending_bytes.empty()) return;
    if (utf8::is_valid(pending_bytes)) {
      out += pending_bytes;
    } else {
      for (std::size_t i = 0; i < pending_bytes.size(); ++i) out += "\xEF\xBF\xBD";
    }
    pending_bytes.clear();
  };
  for (const int64_t id : ids) {
    if (id < 0 || static_cast<std::uint64_t>(id) >= pieces_.size()) continue;
    if (options.skip_special_tokens && special_[static_cast<std::size_t>(id)] != 0) continue;
    const std::string &piece = pieces_[static_cast<std::size_t>(id)];
    std::string replaced;
    replaced.reserve(piece.size());
    for (std::size_t i = 0; i < piece.size();) {
      if (i + 3 <= piece.size() && piece.compare(i, 3, "\xE2\x96\x81") == 0) {
        replaced.push_back(' ');
        i += 3;
      } else {
        replaced.push_back(piece[i]);
        ++i;
      }
    }
    std::uint8_t byte = 0;
    if (parse_byte_token(replaced, &byte)) {
      pending_bytes.push_back(static_cast<char>(byte));
    } else {
      flush_bytes();
      out += replaced;
    }
  }
  flush_bytes();
  return out;
}

}  // namespace ghostane
