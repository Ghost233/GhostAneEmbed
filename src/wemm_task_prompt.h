#pragma once

#include <map>
#include <string>

#include "embedding_http.h"

namespace ghostane {

// T25a: WeMM prompt catalog loaded from the read-only model directory's
// config_sentence_transformers.json. Only non-empty string prompt values are
// stored; an absent file or absent/null prompts field is an empty catalog.
struct WemmTaskPrompts {
  std::map<std::string, std::string> entries;  // configured prompt name -> instruction

  static WemmTaskPrompts load_from_file(const std::string &path);
  static WemmTaskPrompts load_from_model_dir(const std::string &model_dir);

  bool empty() const { return entries.empty(); }
  const std::string *find(const std::string &prompt_name) const;
};

// Python str.strip() over the Unicode whitespace set used by the official
// WeMM chat template's |trim and processing_wemm_embedding.py. Shared with the
// native tokenizer so task routing and tokenization trim identically.
std::string trim_python_whitespace(const std::string &text);

struct WemmPromptResult {
  std::string prompt_name;                  // selected configured key; empty when none
  std::string instruction;                  // selected configured template; empty when none
  std::string plain_text;                   // user content after official _plain_text()
  std::string effective_text;               // content handed to the native user-turn renderer
  bool unwrapped_native_template = false;   // input was an already-rendered user turn
  bool added_template = false;              // this call prepended a configured instruction
  bool preserved_existing_template = false; // text already began with the configured instruction
};

// Applies T25a WeMM task semantics:
//   * first unwraps an already-rendered native user turn with the official
//     processing_wemm_embedding.py _plain_text() rules (one optional trailing
//     <embedding>, closed by <|im_end|>\n or <|im_end|>);
//   * raw/omitted input_type leaves plain text unchanged unless prompt_name
//     selects a configured prompt;
//   * query/document use the configured "query"/"document" prompt when present,
//     and otherwise behave like the official SentenceTransformer empty prompt
//     catalog (native template only, no fabricated prefix);
//   * configured instructions are injected as instruction + "\n" + content
//     (the official export-mode instruction join) once, never stacking a prefix
//     already present on the content.
// Invalid conflicts, unknown/unconfigured prompt_name and malformed pre-rendered
// user turns return false with a diagnostic suitable for HTTP 400.
bool apply_wemm_task_prompt(const WemmTaskPrompts &prompts, const std::string &text, TextInputType input_type,
                            const std::string &prompt_name, WemmPromptResult *out, std::string *error);

}  // namespace ghostane

