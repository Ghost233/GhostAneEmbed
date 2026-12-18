// Unit tests for EmbeddingGemma 2 official task prompt routing (T05a).
// The expected templates are pinned to the official
// config_sentence_transformers.json of google/embeddinggemma-2.

#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "gemma_task_prompt.h"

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

const std::map<std::string, std::string> kOfficialPrompts = {
    {"BitextMining", "task: search result | query: "},
    {"Classification", "task: classification | query: "},
    {"Clustering", "task: clustering | query: "},
    {"CodeRetrieval", "task: code retrieval | query: "},
    {"Document", "title: none | text: "},
    {"FactChecking", "task: fact checking | query: "},
    {"InstructionRetrieval", "task: code retrieval | query: "},
    {"MultilabelClassification", "task: classification | query: "},
    {"PairClassification", "task: sentence similarity | query: "},
    {"QuestionAnswering", "task: question answering | query: "},
    {"Reranking", "task: search result | query: "},
    {"Retrieval", "task: search result | query: "},
    {"Retrieval-document", "title: none | text: "},
    {"Retrieval-query", "task: search result | query: "},
    {"STS", "task: sentence similarity | query: "},
    {"SearchQuery", "task: search result | query: "},
    {"SentenceSimilarity", "task: sentence similarity | query: "},
    {"Summarization", "task: sentence similarity | query: "},
    {"document", "title: none | text: "},
    {"query", "task: search result | query: "},
};

const ghostane::GemmaTaskPrompt *find_official(const std::string &name) {
  const auto &table = ghostane::gemma_official_task_prompts();
  for (const auto &entry : table) {
    if (entry.prompt_name == name) return &entry;
  }
  return nullptr;
}

void test_official_prompt_table() {
  std::printf("\n[official EmbeddingGemma 2 prompt table]\n");
  const auto &table = ghostane::gemma_official_task_prompts();
  check(table.size() == kOfficialPrompts.size(), "prompt table has all 20 official config entries");
  for (const auto &entry : kOfficialPrompts) {
    const ghostane::GemmaTaskPrompt *found = find_official(entry.first);
    check(found != nullptr && found->prefix == entry.second,
          "official prompt " + entry.first + " -> " + entry.second);
  }
  const auto *resolved = ghostane::find_gemma_task_prompt("SearchQuery");
  check(resolved != nullptr && resolved->prompt_name == "SearchQuery" &&
            resolved->prefix == "task: search result | query: " && resolved->is_document == false,
        "SearchQuery resolves to the official search result query template");
  const auto *doc = ghostane::find_gemma_task_prompt("Document");
  check(doc != nullptr && doc->prompt_name == "Document" && doc->prefix == "title: none | text: " &&
            doc->is_document == true,
        "Document resolves to the official untitled document template");
  check(ghostane::find_gemma_task_prompt("search_query") != nullptr &&
            ghostane::find_gemma_task_prompt("search_query")->prompt_name == "SearchQuery",
        "search_query alias resolves to official SearchQuery");
  check(ghostane::find_gemma_task_prompt("search_document") != nullptr &&
            ghostane::find_gemma_task_prompt("search_document")->prompt_name == "Document",
        "search_document alias resolves to official Document");
  check(ghostane::find_gemma_task_prompt("clustering") != nullptr &&
            ghostane::find_gemma_task_prompt("clustering")->prompt_name == "Clustering",
        "case-insensitive clustering resolves to official Clustering");
  check(ghostane::find_gemma_task_prompt("Classification") != nullptr &&
            ghostane::find_gemma_task_prompt("Classification")->prefix == "task: classification | query: ",
        "Classification resolves to the official classification template");
  check(ghostane::find_gemma_task_prompt("STS") != nullptr &&
            ghostane::find_gemma_task_prompt("STS")->prefix == "task: sentence similarity | query: ",
        "STS resolves to the official sentence similarity template");
}

void test_input_type_routing() {
  std::printf("\n[input_type routing: raw default, query and document]\n");
  ghostane::GemmaPromptResult result;
  std::string error;
  check(ghostane::apply_gemma_task_prompt("hello world", ghostane::TextInputType::kRaw, "", &result, &error),
        "raw routing succeeds");
  check(result.effective_text == "hello world" && result.prompt_name.empty() && result.template_prefix.empty() &&
            !result.added_template && !result.preserved_existing_template,
        "raw leaves text untouched and selects no task template");

  check(ghostane::apply_gemma_task_prompt("What causes the northern lights?", ghostane::TextInputType::kQuery, "",
                                         &result, &error),
        "query routing succeeds");
  check(result.effective_text == "task: search result | query: What causes the northern lights?" &&
            result.template_prefix == "task: search result | query: " && result.prompt_name == "query" &&
            result.added_template && !result.preserved_existing_template,
        "query prepends the official SearchQuery template exactly once");

  check(ghostane::apply_gemma_task_prompt("The northern lights are caused by charged particles.",
                                         ghostane::TextInputType::kDocument, "", &result, &error),
        "document routing succeeds");
  check(result.effective_text == "title: none | text: The northern lights are caused by charged particles." &&
            result.template_prefix == "title: none | text: " && result.prompt_name == "document" &&
            result.added_template && !result.preserved_existing_template,
        "document prepends the official untitled Document template exactly once");

  check(ghostane::apply_gemma_task_prompt("cat", ghostane::TextInputType::kRaw, "Classification", &result, &error),
        "prompt_name Classification routing succeeds");
  check(result.effective_text == "task: classification | query: cat" && result.prompt_name == "Classification" &&
            result.added_template,
        "Classification prompt_name applies the official classification template");
  check(ghostane::apply_gemma_task_prompt("cat", ghostane::TextInputType::kRaw, "Clustering", &result, &error) &&
            result.effective_text == "task: clustering | query: cat",
        "Clustering prompt_name applies the official clustering template");
  check(ghostane::apply_gemma_task_prompt("cat", ghostane::TextInputType::kRaw, "STS", &result, &error) &&
            result.effective_text == "task: sentence similarity | query: cat",
        "STS prompt_name applies the official sentence similarity template");

  check(!ghostane::apply_gemma_task_prompt("cat", ghostane::TextInputType::kQuery, "Clustering", &result, &error) &&
            error.find("prompt_name") != std::string::npos && error.find("input_type") != std::string::npos,
        "prompt_name combined with non-raw input_type is rejected with a conflict diagnostic");
  error.clear();
  check(!ghostane::apply_gemma_task_prompt("cat", ghostane::TextInputType::kRaw, "NoSuchTask", &result, &error) &&
            error.find("NoSuchTask") != std::string::npos && error.find("prompt_name") != std::string::npos,
        "unknown prompt_name is rejected with the offending name");
  error.clear();
  check(ghostane::apply_gemma_task_prompt("cat", ghostane::TextInputType::kRaw, "", &result, &error) &&
            result.effective_text == "cat" && !result.added_template,
        "raw without prompt_name is accepted unchanged");
}

void test_no_duplicate_and_markers() {
  std::printf("\n[no duplicate templates and preserved markers]\n");
  ghostane::GemmaPromptResult result;
  std::string error;
  const std::string prefixed_query = "task: search result | query: What causes the northern lights?";
  check(ghostane::apply_gemma_task_prompt(prefixed_query, ghostane::TextInputType::kQuery, "", &result, &error),
        "already query-prefixed input is accepted");
  check(result.effective_text == prefixed_query && !result.added_template && result.preserved_existing_template &&
            result.prompt_name == "query",
        "query input already carrying the official SearchQuery template is not prefixed again");

  const std::string classification_prefixed = "task: classification | query: cat";
  check(ghostane::apply_gemma_task_prompt(classification_prefixed, ghostane::TextInputType::kQuery, "", &result,
                                         &error),
        "input with another official query template is accepted");
  check(result.effective_text == classification_prefixed && !result.added_template &&
            result.preserved_existing_template,
        "existing official task template is preserved without stacking a second one");

  const std::string classification = "task: classification | query: cat";
  check(ghostane::apply_gemma_task_prompt(classification, ghostane::TextInputType::kRaw, "Classification", &result,
                                         &error) && result.effective_text == classification &&
            !result.added_template && result.preserved_existing_template,
        "Classification prompt_name does not duplicate its existing official prefix");

  const std::string doc_none = "title: none | text: The northern lights are caused by charged particles.";
  check(ghostane::apply_gemma_task_prompt(doc_none, ghostane::TextInputType::kDocument, "", &result, &error),
        "already formatted untitled document is accepted");
  check(result.effective_text == doc_none && !result.added_template && result.preserved_existing_template,
        "document input already carrying title: none | text: is not prefixed again");

  const std::string doc_titled = "title: Northern Lights | text: Charged particles from the sun cause them.";
  check(ghostane::apply_gemma_task_prompt(doc_titled, ghostane::TextInputType::kDocument, "", &result, &error) &&
            result.effective_text == doc_titled && !result.added_template && result.preserved_existing_template,
        "manually titled official document is preserved and not duplicated");

  check(ghostane::apply_gemma_task_prompt("title: not a document template", ghostane::TextInputType::kDocument, "",
                                         &result, &error) &&
            result.effective_text == "title: none | text: title: not a document template" && result.added_template,
        "title text without the official | text: separator still receives the document template");

  const std::string blank_title = "title:  | text: body";
  check(ghostane::apply_gemma_task_prompt(blank_title, ghostane::TextInputType::kDocument, "", &result, &error) &&
            result.effective_text == "title: none | text: " + blank_title && result.added_template,
        "blank title without a real title is not mistaken for an official document");

  ghostane::GemmaPromptResult first;
  ghostane::GemmaPromptResult second;
  check(ghostane::apply_gemma_task_prompt("hello", ghostane::TextInputType::kQuery, "", &first, &error) &&
            ghostane::apply_gemma_task_prompt(first.effective_text, ghostane::TextInputType::kQuery, "", &second,
                                              &error) &&
            second.effective_text == first.effective_text && !second.added_template &&
            second.preserved_existing_template,
        "applying query routing twice is idempotent");

  check(ghostane::apply_gemma_task_prompt("hello", ghostane::TextInputType::kDocument, "", &first, &error) &&
            ghostane::apply_gemma_task_prompt(first.effective_text, ghostane::TextInputType::kDocument, "", &second,
                                              &error) &&
            second.effective_text == first.effective_text && !second.added_template &&
            second.preserved_existing_template,
        "applying document routing twice is idempotent");

  const std::string literal = "task: search result | query: literal text <bos> keep <eos>";
  check(ghostane::apply_gemma_task_prompt(literal, ghostane::TextInputType::kRaw, "", &result, &error) &&
            result.effective_text == literal && !result.added_template,
        "raw keeps literal task-prefix text and special-token markers unchanged");
  const std::string special = "keep <bos> and <eos> markers";
  check(ghostane::apply_gemma_task_prompt(special, ghostane::TextInputType::kQuery, "", &result, &error) &&
            result.effective_text == "task: search result | query: keep <bos> and <eos> markers",
        "query template addition preserves literal special-token markers in the input");

  check(ghostane::apply_gemma_task_prompt("", ghostane::TextInputType::kQuery, "", &result, &error) &&
            result.effective_text == "task: search result | query: " && result.added_template,
        "empty query content still receives exactly the official template");

  check(ghostane::apply_gemma_task_prompt("x", ghostane::TextInputType::kRaw, "Document", &result, &error) &&
            result.effective_text == "title: none | text: x" && result.prompt_name == "Document",
        "prompt_name Document is accepted with default raw input_type");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_official_prompt_table();
  test_input_type_routing();
  test_no_duplicate_and_markers();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}