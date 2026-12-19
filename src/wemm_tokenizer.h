#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gguf.h"

namespace ghostane {

// Native WeMM/Qwen3.5 byte-level BPE tokenizer loaded from the official
// tokenizer.json (no Python dependency). Implements the model's prompt
// template, normalizer (newline collapse + NFC), pre-tokenizer regex and
// added-token segmentation.
class WemmTokenizer {
 public:
  static WemmTokenizer load(const std::string &tokenizer_json_path);

  // T26: builds the same native Qwen3.5 byte-level BPE tokenizer directly from
  // a WeMM GGUF language pack's tokenizer.ggml.* metadata (tokens, token_type,
  // merges, eos_token_id, pre=qwen35, nfc normalizer). No tokenizer.json is
  // required for a self-contained GGUF text pack. Returns false with a
  // diagnostic naming the metadata field on failure.
  static bool from_gguf_metadata(const gguf::Metadata &metadata, WemmTokenizer *out, std::string *error);

  // Encodes raw user text the way the official processor does for a single
  // user turn: template <|im_start|>user\n + strip(text) + <|im_end|>\n plus the
  // trailing <embedding> token. Returns false with an error message on failure.
  bool encode_prompt(const std::string &text, std::vector<int> *ids, std::string *error) const;

  // Encodes an already-rendered native template (for example the T40 WeMM
  // image template with <|vision_start|>, <|image_pad|>, <|vision_end|>) using
  // the same added-token segmentation/normalizer/BPE and appends the trailing
  // <embedding> token. No text stripping or newline conversion is applied.
  bool encode_rendered_prompt(const std::string &rendered, std::vector<int> *ids,
                              std::string *error) const;

  int embedding_token_id() const { return embedding_token_id_; }
  int vocab_size() const;
  std::string token_text(int id) const;

 private:
  struct Impl;
  std::shared_ptr<const Impl> impl_;
  int embedding_token_id_ = -1;
};

}  // namespace ghostane
