// Unit tests for T25a WeMM input task semantics.
//
// Verifies data-driven prompts from config_sentence_transformers.json, the
// official _plain_text() pre-rendered user-turn unwrapping, idempotent task
// template application, conflict/unknown rejections, and exact token IDs
// against official processor fixtures.

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

#include "json_dom.h"
#include "wemm_task_prompt.h"
#include "wemm_tokenizer.h"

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

bool has(const std::string &text, const std::string &needle) {
  return text.find(needle) != std::string::npos;
}

std::string read_text(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

void write_text(const std::string &path, const std::string &text) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << text;
}

std::filesystem::path temp_dir() {
  const char *tmpdir = std::getenv("TMPDIR");
  return std::filesystem::path(tmpdir ? tmpdir : "/tmp") /
         ("ghostane-t25a-task-" + std::to_string(::getpid()));
}

std::string temp_path(const std::string &name) {
  const std::filesystem::path dir = temp_dir();
  std::filesystem::create_directories(dir);
  return (dir / name).string();
}

ghostane::TextInputType input_type_from_name(const std::string &name) {
  if (name == "query") return ghostane::TextInputType::kQuery;
  if (name == "document") return ghostane::TextInputType::kDocument;
  return ghostane::TextInputType::kRaw;
}

std::size_t count_id(const std::vector<int> &ids, int wanted) {
  std::size_t count = 0;
  for (const int id : ids) if (id == wanted) ++count;
  return count;
}

std::string join_ids(const std::vector<int> &ids) {
  std::string out;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (i) out += ",";
    out += std::to_string(ids[i]);
  }
  return out;
}

}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc != 3) {
    std::fprintf(stderr, "usage: wemm_task_prompt_tests <wemm_task_prompt_cases.json> <tokenizer.json>\n");
    return 2;
  }
  const std::string fixture_path = argv[1];
  const std::string tokenizer_path = argv[2];
  if (!std::ifstream(fixture_path).good() || !std::ifstream(tokenizer_path).good()) {
    std::printf("SKIP WeMM fixture/tokenizer not available\n");
    return 77;
  }
  const ghostane::Json fixture = ghostane::Json::parse(read_text(fixture_path));
  const ghostane::Json &official_prompts = fixture.at("official_prompts");
  check(official_prompts.is_object() && official_prompts.as_object().empty(),
        "official WeMM-Embedding-Omni-0.9B config declares prompts={}");

  // -------------------------------------------------------------------------
  std::printf("\n[config_sentence_transformers.json prompt loading]\n");
  const std::filesystem::path tokenizer_file(tokenizer_path);
  const std::string official_model_dir = tokenizer_file.parent_path().string();
  const ghostane::WemmTaskPrompts official = ghostane::WemmTaskPrompts::load_from_model_dir(official_model_dir);
  check(official.empty(), "official model directory loads with zero configured prompts");
  check(ghostane::WemmTaskPrompts::load_from_file(official_model_dir + "/no-such-file.json").empty(),
        "missing config_sentence_transformers.json is treated as an empty prompt map");

  const std::string config_path = temp_path("config_sentence_transformers.json");
  {
    ghostane::Json config = ghostane::Json::object();
    config.set("model_type", ghostane::Json("SentenceTransformer"));
    config.set("prompts", fixture.at("test_prompts"));
    write_text(config_path, config.dump());
  }
  const ghostane::WemmTaskPrompts configured = ghostane::WemmTaskPrompts::load_from_file(config_path);
  const std::string query_prompt = fixture.at("test_prompts").at("query").as_string();
  const std::string document_prompt = fixture.at("test_prompts").at("document").as_string();
  const std::string classify_prompt = fixture.at("test_prompts").at("Classification").as_string();
  check(!configured.empty() && configured.find("query") != nullptr &&
            *configured.find("query") == query_prompt && configured.find("document") != nullptr &&
            *configured.find("document") == document_prompt,
        "data-driven prompts load query/document/arbitrary prompt keys verbatim");

  const std::string absent_prompts_path = temp_path("no_prompts.json");
  write_text(absent_prompts_path, "{\"model_type\":\"SentenceTransformer\"}");
  check(ghostane::WemmTaskPrompts::load_from_file(absent_prompts_path).empty(),
        "config without a prompts field is treated as an empty prompt map");
  const std::string blank_prompts_path = temp_path("blank_prompts.json");
  write_text(blank_prompts_path, "{\"prompts\":{\"query\":\"\",\"document\":\"doc\"}}");
  const ghostane::WemmTaskPrompts blank = ghostane::WemmTaskPrompts::load_from_file(blank_prompts_path);
  check(blank.find("query") == nullptr && blank.find("document") != nullptr &&
            *blank.find("document") == "doc",
        "empty prompt templates are ignored while non-empty sibling prompts remain available");
  check(blank.find("missing") == nullptr, "unconfigured prompt lookup returns nullptr");
  for (const auto &bad : std::vector<std::pair<std::string, std::string>>{
           {"array", "{\"prompts\":[]}"},
           {"number", "{\"prompts\":28}"},
           {"nonstring_value", "{\"prompts\":{\"query\":7}}"},
           {"malformed", "{not json"}}) {
    const std::string bad_path = temp_path("bad_" + bad.first + ".json");
    write_text(bad_path, bad.second);
    bool threw = false;
    try {
      (void)ghostane::WemmTaskPrompts::load_from_file(bad_path);
    } catch (const std::exception &) {
      threw = true;
    }
    check(threw, "invalid config prompts (" + bad.first + ") fail loading explicitly");
  }

  // -------------------------------------------------------------------------
  std::printf("\n[official prompts={} : raw/query/document fallback]\n");
  for (ghostane::TextInputType type :
       {ghostane::TextInputType::kRaw, ghostane::TextInputType::kQuery, ghostane::TextInputType::kDocument}) {
    ghostane::WemmPromptResult result;
    std::string error;
    const bool ok = ghostane::apply_wemm_task_prompt(official, "hello world", type, "", &result, &error);
    const std::string label = ghostane::text_input_type_name(type);
    check(ok && result.effective_text == "hello world" && result.plain_text == "hello world" &&
              !result.added_template && !result.preserved_existing_template && !result.unwrapped_native_template &&
              result.prompt_name.empty() && result.instruction.empty(),
          std::string("official prompts={} leaves ") + label + " input unchanged without fabricating a prefix");
  }
  {
    ghostane::WemmPromptResult result;
    std::string error;
    const bool ok = ghostane::apply_wemm_task_prompt(official, "hi", ghostane::TextInputType::kRaw, "query", &result, &error);
    check(!ok && has(error, "prompt_name") && has(error, "query") && has(error, "no non-empty prompts"),
          "prompt_name on official prompts={} is rejected as unconfigured, naming the value");
  }

  // -------------------------------------------------------------------------
  std::printf("\n[configured prompts: raw/query/document/prompt_name]\n");
  {
    ghostane::WemmPromptResult result;
    std::string error;
    check(ghostane::apply_wemm_task_prompt(configured, "hello world", ghostane::TextInputType::kRaw, "", &result, &error) &&
              result.effective_text == "hello world" && !result.added_template && result.prompt_name.empty() &&
              result.instruction.empty(),
          "raw ignores configured query/document prompts and adds nothing");
  }
  {
    ghostane::WemmPromptResult result;
    std::string error;
    check(ghostane::apply_wemm_task_prompt(configured, "hello world", ghostane::TextInputType::kQuery, "", &result, &error) &&
              result.prompt_name == "query" && result.instruction == query_prompt && result.added_template &&
              !result.preserved_existing_template && result.effective_text == query_prompt + "\nhello world",
          "query injects the configured query instruction plus the official newline separator");
  }
  {
    ghostane::WemmPromptResult result;
    std::string error;
    check(ghostane::apply_wemm_task_prompt(configured, "hello world", ghostane::TextInputType::kDocument, "", &result, &error) &&
              result.prompt_name == "document" && result.instruction == document_prompt && result.added_template &&
              result.effective_text == document_prompt + "\nhello world",
          "document injects the configured document instruction plus the official newline separator");
  }
  {
    ghostane::WemmPromptResult result;
    std::string error;
    check(ghostane::apply_wemm_task_prompt(configured, "hello world", ghostane::TextInputType::kRaw, "Classification",
                                           &result, &error) &&
              result.prompt_name == "Classification" && result.instruction == classify_prompt && result.added_template &&
              result.effective_text == classify_prompt + "\nhello world",
          "prompt_name selects an arbitrary configured prompt key when input_type is raw/omitted");
  }
  {
    ghostane::WemmPromptResult result;
    std::string error;
    const bool ok = ghostane::apply_wemm_task_prompt(configured, "hello", ghostane::TextInputType::kRaw, "NoSuchTask",
                                                     &result, &error);
    check(!ok && has(error, "prompt_name") && has(error, "NoSuchTask") && has(error, "Classification") &&
              has(error, "query") && has(error, "document"),
          "unknown prompt_name is rejected with 400 diagnostic naming value and configured keys");
  }
  {
    ghostane::WemmPromptResult result;
    std::string error;
    const bool ok = ghostane::apply_wemm_task_prompt(configured, "hello", ghostane::TextInputType::kQuery,
                                                     "Classification", &result, &error);
    check(!ok && has(error, "prompt_name") && has(error, "input_type") && has(error, "query") &&
              has(error, "Classification") && has(error, "cannot be combined"),
          "configured prompt_name combined with non-raw input_type is rejected as a conflict");
  }
  {
    const std::string only_document_path = temp_path("only_document.json");
    write_text(only_document_path, "{\"prompts\":{\"document\":\"Doc instruction.\"}}");
    const ghostane::WemmTaskPrompts only_document = ghostane::WemmTaskPrompts::load_from_file(only_document_path);
    ghostane::WemmPromptResult query_result;
    ghostane::WemmPromptResult doc_result;
    std::string error;
    check(ghostane::apply_wemm_task_prompt(only_document, "hello", ghostane::TextInputType::kQuery, "", &query_result, &error) &&
              query_result.effective_text == "hello" && !query_result.added_template,
          "query falls back to no prefix when the config has no query prompt");
    check(ghostane::apply_wemm_task_prompt(only_document, "hello", ghostane::TextInputType::kDocument, "", &doc_result, &error) &&
              doc_result.effective_text == "Doc instruction.\nhello" && doc_result.added_template,
          "document still applies when only its configured prompt exists");
  }

  // -------------------------------------------------------------------------
  std::printf("\n[idempotence: never stack a task prefix already present]\n");
  for (const auto &entry : std::vector<std::pair<ghostane::TextInputType, std::string>>{
           {ghostane::TextInputType::kQuery, query_prompt},
           {ghostane::TextInputType::kDocument, document_prompt}}) {
    const std::string already = entry.second + "\nhello world";
    ghostane::WemmPromptResult result;
    std::string error;
    const bool ok = ghostane::apply_wemm_task_prompt(configured, already, entry.first, "", &result, &error);
    check(ok && result.effective_text == already && !result.added_template && result.preserved_existing_template &&
              result.instruction == entry.second &&
              result.effective_text.rfind(entry.second, 0) == 0 &&
              result.effective_text.find(entry.second, 1) == std::string::npos,
          std::string("already prefixed ") + ghostane::text_input_type_name(entry.first) +
              " text is preserved with exactly one prefix");
  }
  {
    const std::string padded = "  " + query_prompt + "\nhello world";
    ghostane::WemmPromptResult result;
    std::string error;
    check(ghostane::apply_wemm_task_prompt(configured, padded, ghostane::TextInputType::kQuery, "", &result, &error) &&
              result.preserved_existing_template && !result.added_template && result.effective_text == padded &&
              ghostane::trim_python_whitespace(result.effective_text).rfind(query_prompt, 0) == 0,
          "leading whitespace before an existing configured prompt does not cause a duplicate prefix");
  }
  {
    ghostane::WemmPromptResult raw_result;
    std::string error;
    const std::string already = query_prompt + "\nhello world";
    check(ghostane::apply_wemm_task_prompt(configured, already, ghostane::TextInputType::kRaw, "", &raw_result, &error) &&
              raw_result.effective_text == already && !raw_result.added_template &&
              !raw_result.preserved_existing_template,
          "raw never rewrites or claims a task prefix even when text resembles one");
  }
  {
    const std::string trailing = *configured.find("TrailingSpace");
    ghostane::WemmPromptResult result;
    std::string error;
    check(ghostane::apply_wemm_task_prompt(configured, trailing + "hello world", ghostane::TextInputType::kRaw,
                                           "TrailingSpace", &result, &error) &&
              result.preserved_existing_template && result.effective_text == trailing + "hello world",
          "configured prompt strings are matched verbatim, including trailing whitespace");
  }

  // -------------------------------------------------------------------------
  std::printf("\n[official _plain_text() pre-rendered user turn unwrapping]\n");
  const std::string rendered = "\n\n<|im_start|>user\nhello world<|im_end|>\n<embedding>";
  for (const auto &input : std::vector<std::pair<std::string, std::string>>{
           {rendered, "chat-template output with leading newlines, closing newline and trailing <embedding>"},
           {"<|im_start|>user\nhello world<|im_end|>\n", "pre-rendered user turn without trailing <embedding>"},
           {"<|im_start|>user\nhello world<|im_end|>", "pre-rendered user turn closed without trailing newline"}}) {
    ghostane::WemmPromptResult result;
    std::string error;
    check(ghostane::apply_wemm_task_prompt(configured, input.first, ghostane::TextInputType::kRaw, "", &result, &error) &&
              result.unwrapped_native_template && result.plain_text == "hello world" &&
              result.effective_text == "hello world" && !result.added_template,
          input.second + " unwraps once to plain user content");
  }
  for (const std::string &malformed : {"<|im_start|>user\nhello world", "<|im_start|>user\nhello world<|im_end|>\nextra",
                                       "<|im_start|>user\nhello world<|embedding>"}) {
    ghostane::WemmPromptResult result;
    std::string error;
    const bool ok = ghostane::apply_wemm_task_prompt(configured, malformed, ghostane::TextInputType::kRaw, "", &result, &error);
    check(!ok && has(error, "Embedding chat requires one user turn without a generation prompt"),
          "malformed pre-rendered user turn is rejected with the official diagnostic");
  }
  {
    const std::string plain = "prefix\n<|im_start|>user\nhello<|im_end|>";
    ghostane::WemmPromptResult result;
    std::string error;
    check(ghostane::apply_wemm_task_prompt(configured, plain, ghostane::TextInputType::kRaw, "", &result, &error) &&
              !result.unwrapped_native_template && result.effective_text == plain,
          "native-looking text not starting with the user-turn template is left to raw text handling");
  }
  {
    const std::string spaced = "  <|im_start|>user\nhello<|im_end|>";
    ghostane::WemmPromptResult result;
    std::string error;
    check(ghostane::apply_wemm_task_prompt(configured, spaced, ghostane::TextInputType::kRaw, "", &result, &error) &&
              !result.unwrapped_native_template && result.effective_text == spaced,
          "_plain_text only lstrips newlines, matching the official helper");
  }
  {
    const std::string wrapped_plain = rendered;
    ghostane::WemmPromptResult result;
    std::string error;
    check(ghostane::apply_wemm_task_prompt(configured, wrapped_plain, ghostane::TextInputType::kQuery, "", &result, &error) &&
              result.unwrapped_native_template && result.added_template && !result.preserved_existing_template &&
              result.effective_text == query_prompt + "\nhello world",
          "pre-rendered raw user turn receives the configured query task prompt after unwrapping");
    const std::string wrapped_prefixed = "\n<|im_start|>user\n" + query_prompt + "\nhello world<|im_end|>\n<embedding>";
    check(ghostane::apply_wemm_task_prompt(configured, wrapped_prefixed, ghostane::TextInputType::kQuery, "", &result, &error) &&
              result.unwrapped_native_template && !result.added_template && result.preserved_existing_template &&
              result.effective_text == query_prompt + "\nhello world",
          "pre-rendered user turn that already carries the configured prompt retains one prefix");
  }

  // -------------------------------------------------------------------------
  std::printf("\n[exact token IDs vs official processor fixtures]\n");
  const ghostane::WemmTokenizer tokenizer = ghostane::WemmTokenizer::load(tokenizer_path);
  for (const ghostane::Json &entry : fixture.at("cases").as_array()) {
    const std::string id = entry.at("id").as_string();
    ghostane::WemmPromptResult result;
    std::string error;
    const ghostane::TextInputType type = input_type_from_name(entry.at("input_type").as_string());
    const std::string prompt_name = entry.at("prompt_name").as_string();
    const bool routed = ghostane::apply_wemm_task_prompt(configured, entry.at("text").as_string(), type, prompt_name,
                                                         &result, &error);
    std::vector<int> actual;
    std::string tokenize_error;
    const bool tokenized = routed && tokenizer.encode_prompt(result.effective_text, &actual, &tokenize_error);
    const std::vector<int> expected = entry.at("input_ids").as_int_vector();
    check(tokenized && actual == expected,
          id + ": routed user content tokenizes exactly like the official processor fixture");
    check(actual == expected && actual.back() == 248077 && count_id(actual, 248077) == 1 &&
              count_id(actual, 248045) == 1 && count_id(actual, 248046) == 1,
          id + ": ends with exactly one <embedding> (248077) and one native user-turn wrapper pair");
    if (actual != expected) {
      std::printf("     expected: %s\n     actual:   %s\n", join_ids(expected).c_str(), join_ids(actual).c_str());
    }
  }
  {
    const std::vector<int> official_raw = fixture.at("cases").as_array()[0].at("input_ids").as_int_vector();
    for (ghostane::TextInputType type :
         {ghostane::TextInputType::kRaw, ghostane::TextInputType::kQuery, ghostane::TextInputType::kDocument}) {
      ghostane::WemmPromptResult result;
      std::string error;
      std::vector<int> ids;
      const bool ok = ghostane::apply_wemm_task_prompt(official, "hello world", type, "", &result, &error) &&
                      tokenizer.encode_prompt(result.effective_text, &ids, &error);
      check(ok && ids == official_raw,
            std::string("official prompts={} ") + ghostane::text_input_type_name(type) +
                " token IDs equal the official raw fixture");
    }
  }
  for (const auto &prompt_case : std::vector<std::pair<std::string, std::string>>{
           {"query", query_prompt}, {"document", document_prompt}, {"raw", classify_prompt}}) {
    const std::string raw_case_id = prompt_case.first == "query"   ? "query-hello"
                                    : prompt_case.first == "document" ? "document-hello"
                                                                     : "raw-Classification";
    const ghostane::Json *expected_entry = nullptr;
    for (const ghostane::Json &entry : fixture.at("cases").as_array()) {
      if (entry.at("id").as_string() == raw_case_id) expected_entry = &entry;
    }
    if (expected_entry == nullptr) {
      check(false, "fixture contains " + raw_case_id);
      continue;
    }
    const std::vector<int> expected = expected_entry->at("input_ids").as_int_vector();
    const std::string prefixed = prompt_case.second + "\nhello world";
    const std::string already_rendered = "\n<|im_start|>user\n" + prefixed + "<|im_end|>\n<embedding>";
    for (const auto &variant : std::vector<std::pair<std::string, std::string>>{
             {"already-prefixed text", prefixed}, {"pre-rendered prefixed user turn", already_rendered}}) {
      ghostane::WemmPromptResult result;
      std::string error;
      std::string tokenize_error;
      std::vector<int> actual;
      const ghostane::TextInputType type = prompt_case.first == "query"   ? ghostane::TextInputType::kQuery
                                           : prompt_case.first == "document" ? ghostane::TextInputType::kDocument
                                                                             : ghostane::TextInputType::kRaw;
      const std::string prompt_name = prompt_case.first == "raw" ? "Classification" : "";
      const bool ok = ghostane::apply_wemm_task_prompt(configured, variant.second, type, prompt_name, &result, &error) &&
                      tokenizer.encode_prompt(result.effective_text, &actual, &tokenize_error);
      check(ok && actual == expected && count_id(actual, 248077) == 1 && count_id(actual, 248045) == 1 &&
                count_id(actual, 248046) == 1,
            raw_case_id + " " + variant.first + ": idempotent routing yields official single-prefix/single-marker IDs");
    }
  }
  {
    // The native pre-rendered round-trip for every whitespace fixture is covered
    // by the raw official-equivalent case above; encode_prompt itself is tested
    // by wemm_tokenizer_tests without changing T23 tokenization.
    const std::string leading = "\n\n<|im_start|>user\n  hello world  <|im_end|>\n<embedding>";
    ghostane::WemmPromptResult result;
    std::string error;
    std::vector<int> ids;
    const std::vector<int> expected = fixture.at("cases").as_array()[2].at("input_ids").as_int_vector();
    check(ghostane::apply_wemm_task_prompt(configured, leading, ghostane::TextInputType::kRaw, "", &result, &error) &&
              result.effective_text == "  hello world  " &&
              tokenizer.encode_prompt(result.effective_text, &ids, &error) && ids == expected,
          "pre-rendered whitespace user content is trimmed exactly like the official raw fixture");
  }

  std::filesystem::remove_all(temp_dir());
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
