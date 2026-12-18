#include "gemma_task_prompt.h"

#include <algorithm>
#include <cctype>

namespace ghostane {
namespace {

bool starts_with(const std::string &text, const std::string &prefix) {
  return text.size() >= prefix.size() && text.compare(0, prefix.size(), prefix) == 0;
}

std::string canonical_prompt_key(const std::string &name) {
  std::string out;
  out.reserve(name.size());
  for (const unsigned char ch : name) {
    if (std::isalnum(ch)) out.push_back(static_cast<char>(std::tolower(ch)));
  }
  return out;
}

// Official Document template: "title: <title> | text: <content>" with a real
// non-blank title, or the exact "title: none | text: " untitled form.
bool has_official_document_template(const std::string &text) {
  const std::string title_key = "title:";
  if (!starts_with(text, title_key)) return false;
  const std::size_t separator = text.find(" | text:", title_key.size());
  if (separator == std::string::npos) return false;
  for (std::size_t i = title_key.size(); i < separator; ++i) {
    if (!std::isspace(static_cast<unsigned char>(text[i]))) return true;
  }
  return false;
}

bool has_official_task_template(const std::string &text) {
  for (const GemmaTaskPrompt &prompt : gemma_official_task_prompts()) {
    if (prompt.is_document) {
      if (has_official_document_template(text)) return true;
    } else if (starts_with(text, prompt.prefix)) {
      return true;
    }
  }
  return false;
}

bool fail(std::string *error, const std::string &message) {
  if (error != nullptr) *error = message;
  return false;
}

}  // namespace

const std::vector<GemmaTaskPrompt> &gemma_official_task_prompts() {
  static const std::vector<GemmaTaskPrompt> prompts = {
      {"BitextMining", "task: search result | query: ", false},
      {"Classification", "task: classification | query: ", false},
      {"Clustering", "task: clustering | query: ", false},
      {"CodeRetrieval", "task: code retrieval | query: ", false},
      {"Document", "title: none | text: ", true},
      {"FactChecking", "task: fact checking | query: ", false},
      {"InstructionRetrieval", "task: code retrieval | query: ", false},
      {"MultilabelClassification", "task: classification | query: ", false},
      {"PairClassification", "task: sentence similarity | query: ", false},
      {"QuestionAnswering", "task: question answering | query: ", false},
      {"Reranking", "task: search result | query: ", false},
      {"Retrieval", "task: search result | query: ", false},
      {"Retrieval-document", "title: none | text: ", true},
      {"Retrieval-query", "task: search result | query: ", false},
      {"STS", "task: sentence similarity | query: ", false},
      {"SearchQuery", "task: search result | query: ", false},
      {"SentenceSimilarity", "task: sentence similarity | query: ", false},
      {"Summarization", "task: sentence similarity | query: ", false},
      {"document", "title: none | text: ", true},
      {"query", "task: search result | query: ", false},
  };
  return prompts;
}

const GemmaTaskPrompt *find_gemma_task_prompt(const std::string &name) {
  if (name.empty()) return nullptr;
  const auto &prompts = gemma_official_task_prompts();
  for (const GemmaTaskPrompt &prompt : prompts) {
    if (prompt.prompt_name == name) return &prompt;
  }
  const std::string canonical = canonical_prompt_key(name);
  if (canonical.empty()) return nullptr;
  if (canonical == "searchdocument") {
    for (const GemmaTaskPrompt &prompt : prompts) {
      if (prompt.prompt_name == "Document") return &prompt;
    }
  }
  for (const GemmaTaskPrompt &prompt : prompts) {
    if (canonical_prompt_key(prompt.prompt_name) == canonical) return &prompt;
  }
  return nullptr;
}

bool apply_gemma_task_prompt(const std::string &text, TextInputType input_type,
                             const std::string &prompt_name, GemmaPromptResult *out,
                             std::string *error) {
  if (!prompt_name.empty() && input_type != TextInputType::kRaw) {
    return fail(error, "'prompt_name' '" + prompt_name + "' cannot be combined with 'input_type' '" +
                          text_input_type_name(input_type) +
                         "'; omit 'input_type' (default raw) when selecting an official prompt_name");
  }
  const GemmaTaskPrompt *selected = nullptr;
  if (!prompt_name.empty()) {
    selected = find_gemma_task_prompt(prompt_name);
    if (selected == nullptr) {
      return fail(error, "unknown 'prompt_name' '" + prompt_name +
                            "'; supported official EmbeddingGemma 2 prompt names are BitextMining, Classification, "
                            "Clustering, CodeRetrieval, Document, FactChecking, InstructionRetrieval, "
                            "MultilabelClassification, PairClassification, QuestionAnswering, Reranking, Retrieval, "
                            "Retrieval-document, Retrieval-query, STS, SearchQuery, SentenceSimilarity, Summarization, "
                            "document and query");
    }
  } else if (input_type == TextInputType::kQuery) {
    selected = find_gemma_task_prompt("query");
  } else if (input_type == TextInputType::kDocument) {
    selected = find_gemma_task_prompt("document");
  }
  if (selected == nullptr) {
    // raw: no task template is selected or added.
    if (out != nullptr) {
      out->prompt_name.clear();
      out->template_prefix.clear();
      out->effective_text = text;
      out->added_template = false;
      out->preserved_existing_template = false;
    }
    return true;
  }
  if (out != nullptr) {
    out->prompt_name = selected->prompt_name;
    out->template_prefix = selected->prefix;
  }
  if (has_official_task_template(text)) {
    if (out != nullptr) {
      out->effective_text = text;
      out->added_template = false;
      out->preserved_existing_template = true;
    }
    return true;
  }
  if (out != nullptr) {
    out->effective_text = selected->prefix + text;
    out->added_template = true;
    out->preserved_existing_template = false;
  }
  return true;
}

}  // namespace ghostane
