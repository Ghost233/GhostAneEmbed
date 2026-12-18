#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "gguf.h"

namespace ghostane {

struct TokenizeOptions {
  // Adds the post-processor BOS/EOS markers, like official tokenizers
  // add_special_tokens=True. The default matches official EmbeddingGemma 2.
  bool add_special = true;
  // Recognizes added/special tokens literally in the input (parse_special).
  bool parse_special = true;
};

struct DecodeOptions {
  // Omits added/special tokens from the output (official tokenizers default).
  bool skip_special_tokens = true;
};

// Native Gemma 4 / EmbeddingGemma 2 tokenizer loaded from GGUF metadata.
// Implements the same normalization (space -> U+2581), added-token split,
// byte-fallback BPE merges and decoder chain as the official tokenizer.json.
class GemmaTokenizer {
 public:
  // Builds a tokenizer from GGUF metadata previously read by gguf::read_metadata.
  static std::shared_ptr<const GemmaTokenizer> from_metadata(const gguf::Metadata &metadata,
                                                              const std::string &source_name,
                                                              std::string *error);

  // Reads tokenizer.* metadata from a GGUF file without modifying it.
  static std::shared_ptr<const GemmaTokenizer> load_from_gguf(const std::string &path,
                                                               std::string *error);

  // Loads the official EmbeddingGemma 2 tokenizer.json (BPE, byte fallback,
  // Gemma added-token splitting and <bos>/<eos> post-processing).
  static std::shared_ptr<const GemmaTokenizer> load_from_tokenizer_json(const std::string &path,
                                                                         std::string *error);

  std::vector<int64_t> encode(std::string_view text, const TokenizeOptions &options = {}) const;
  // Decodes ids; the caller validates ids are within [0, vocabulary_size()).
  std::string decode(const std::vector<int64_t> &ids, const DecodeOptions &options = {}) const;

  // Raw vocabulary piece for a token id (without decoder transforms).
  const std::string &piece(int64_t id) const;
  bool is_special(int64_t id) const;
  std::size_t vocabulary_size() const { return pieces_.size(); }
  std::size_t merge_count() const { return merge_count_; }
  std::size_t added_token_count() const { return added_tokens_.size(); }

  ~GemmaTokenizer();

 private:
  GemmaTokenizer();

  struct Merge {
    std::uint32_t rank = 0;
    std::uint32_t new_id = 0;
  };
  struct AddedToken {
    std::string content;
    int64_t id = 0;
  };

  std::vector<std::uint32_t> bpe_segment(std::string_view normalized) const;
  void append_segment(std::vector<int64_t> *out, std::string_view buffer) const;

  std::vector<std::string> pieces_;
  std::vector<std::uint8_t> special_;
  std::unordered_map<std::string, std::uint32_t> vocab_;
  std::unordered_map<std::uint64_t, Merge> merges_;
  std::vector<AddedToken> added_tokens_;  // longest first
  std::vector<int64_t> byte_ids_;         // 256 entries, -1 when absent
  std::size_t merge_count_ = 0;
  int64_t bos_id_ = -1;
  int64_t eos_id_ = -1;
};

}  // namespace ghostane
