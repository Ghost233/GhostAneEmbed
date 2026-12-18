#pragma once

#include <string>
#include <vector>

#include "embedding_http.h"

namespace ghostane {

// One official EmbeddingGemma 2 prompt from the model's
// config_sentence_transformers.json (google/embeddinggemma-2). prefix is the
// exact template string, including its trailing space.
struct GemmaTaskPrompt {
  std::string prompt_name;
  std::string prefix;
  bool is_document = false;
};

const std::vector<GemmaTaskPrompt> &gemma_official_task_prompts();

// Resolves an official prompt key (case-insensitively, and accepting common
// snake_case aliases such as search_query/search_document). Returns nullptr
// for unknown names.
const GemmaTaskPrompt *find_gemma_task_prompt(const std::string &name);

struct GemmaPromptResult {
  std::string prompt_name;       // selected official config key; empty for raw
  std::string template_prefix;   // selected official template; empty for raw
  std::string effective_text;    // text handed to the tokenizer
  bool added_template = false;   // true when this call prepended the template
  bool preserved_existing_template = false;  // input already carried an official template
};

// Applies the official EmbeddingGemma 2 task routing for one text input.
// raw applies no template. query/document select the official query/document
// prompts. prompt_name selects any official config prompt when input_type is
// raw/omitted. Inputs that already start with an official query-family or
// titled-document template are returned unchanged, so templates never stack.
// Invalid combinations return false with a diagnostic suitable for HTTP 400.
bool apply_gemma_task_prompt(const std::string &text, TextInputType input_type,
                             const std::string &prompt_name, GemmaPromptResult *out,
                             std::string *error);

}  // namespace ghostane
