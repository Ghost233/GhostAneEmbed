#include "wemm_task_prompt.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <utility>
#include <vector>

#include "json_dom.h"

namespace ghostane {
namespace {

constexpr const char *kUserTurnPrefix = "<|im_start|>user\n";
constexpr const char *kEmbeddingToken = "<embedding>";
constexpr const char *kTurnSuffixNewline = "<|im_end|>\n";
constexpr const char *kTurnSuffix = "<|im_end|>";

bool starts_with(const std::string &text, const std::string &prefix) {
  return text.size() >= prefix.size() && text.compare(0, prefix.size(), prefix) == 0;
}

bool ends_with(const std::string &text, const std::string &suffix) {
  return text.size() >= suffix.size() &&
         text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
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

// Decodes UTF-8 into code points; invalid bytes are passed through as U+FFFD.
// Same decoder used by the tokenizer before the trim helper was shared.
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

bool fail(std::string *error, const std::string &message) {
  if (error != nullptr) *error = message;
  return false;
}

std::string read_file_text(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// Official processing_wemm_embedding.py _plain_text(): a rendered userturn
// optionally followed by the appended <embedding> token is unwrapped once.
// Inputs not beginning with the user-turn prefix are plain text and unchanged.
bool unwrap_native_user_turn(const std::string &text, std::string *plain, bool *unwrapped, std::string *error) {
  std::size_t start = 0;
  while (start < text.size() && text[start] == '\n') ++start;
  const std::string ltrimmed = text.substr(start);
  if (!starts_with(ltrimmed, kUserTurnPrefix)) {
    *plain = text;
    *unwrapped = false;
    return true;
  }
  std::string body = ltrimmed;
  if (ends_with(body, kEmbeddingToken)) body.resize(body.size() - std::string(kEmbeddingToken).size());
  body.erase(0, std::string(kUserTurnPrefix).size());
  if (ends_with(body, kTurnSuffixNewline)) {
    body.resize(body.size() - std::string(kTurnSuffixNewline).size());
  } else if (ends_with(body, kTurnSuffix)) {
    body.resize(body.size() - std::string(kTurnSuffix).size());
  } else {
    return fail(error,
                "invalid pre-rendered WeMM input: Embedding chat requires one user turn without a generation prompt");
  }
  *plain = std::move(body);
  *unwrapped = true;
  return true;
}

std::string prompt_name_list(const WemmTaskPrompts &prompts) {
  std::string names;
  for (const auto &entry : prompts.entries) {
    if (!names.empty()) names += ", ";
    names += entry.first;
  }
  return names;
}

}  // namespace

std::string trim_python_whitespace(const std::string &text) {
  const std::vector<char32_t> points = decode_utf8(text);
  std::size_t begin = 0;
  std::size_t end = points.size();
  while (begin < end && is_python_space(points[begin])) ++begin;
  while (end > begin && is_python_space(points[end - 1])) --end;
  std::string out;
  for (std::size_t i = begin; i < end; ++i) append_utf8(out, points[i]);
  return out;
}

WemmTaskPrompts WemmTaskPrompts::load_from_file(const std::string &path) {
  std::error_code ec;
  const bool exists = std::filesystem::exists(path, ec);
  if (ec) throw std::runtime_error("cannot inspect " + path + ": " + ec.message());
  if (!exists) return {};
  const Json root = Json::parse(read_file_text(path));
  if (!root.is_object()) {
    throw std::runtime_error("config_sentence_transformers.json must contain a JSON object");
  }
  const Json *prompts = root.find("prompts");
  if (prompts == nullptr || prompts->is_null()) return {};
  if (!prompts->is_object()) {
    throw std::runtime_error("config_sentence_transformers.json 'prompts' must be an object mapping names to strings");
  }
  WemmTaskPrompts result;
  for (const auto &entry : prompts->as_object()) {
    if (!entry.second.is_string()) {
      throw std::runtime_error("config_sentence_transformers.json prompt '" + entry.first +
                               "' must be a string");
    }
    if (entry.first.empty() || entry.second.as_string().empty()) continue;
    result.entries.emplace(entry.first, entry.second.as_string());
  }
  return result;
}

WemmTaskPrompts WemmTaskPrompts::load_from_model_dir(const std::string &model_dir) {
  return load_from_file(model_dir + "/config_sentence_transformers.json");
}

const std::string *WemmTaskPrompts::find(const std::string &prompt_name) const {
  const auto it = entries.find(prompt_name);
  return it == entries.end() ? nullptr : &it->second;
}

bool apply_wemm_task_prompt(const WemmTaskPrompts &prompts, const std::string &text, TextInputType input_type,
                            const std::string &prompt_name, WemmPromptResult *out, std::string *error) {
  if (!prompt_name.empty() && input_type != TextInputType::kRaw) {
    return fail(error, "'prompt_name' '" + prompt_name + "' cannot be combined with 'input_type' '" +
                           text_input_type_name(input_type) +
                           "'; omit 'input_type' (default raw) when selecting a configured WeMM prompt_name");
  }
  std::string selected_name;
  const std::string *selected_instruction = nullptr;
  if (!prompt_name.empty()) {
    selected_instruction = prompts.find(prompt_name);
    if (selected_instruction == nullptr) {
      std::string message = "unknown or unconfigured 'prompt_name' '" + prompt_name + "' for WeMM";
      if (prompts.empty()) {
        message += "; this model's config_sentence_transformers.json defines no non-empty prompts";
      } else {
        message += "; configured prompt names are " + prompt_name_list(prompts);
      }
      return fail(error, message);
    }
    selected_name = prompt_name;
  } else if (input_type == TextInputType::kQuery || input_type == TextInputType::kDocument) {
    // Official SentenceTransformer encode_query/encode_document use the
    // configured "query"/"document" prompt when present and otherwise encode
    // with no task prefix. Never fabricate one for an empty catalog.
    const std::string key = input_type == TextInputType::kQuery ? "query" : "document";
    selected_instruction = prompts.find(key);
    if (selected_instruction != nullptr) selected_name = key;
  }

  std::string plain;
  bool unwrapped = false;
  std::string unwrap_error;
  if (!unwrap_native_user_turn(text, &plain, &unwrapped, &unwrap_error)) {
    return fail(error, unwrap_error);
  }
  if (out != nullptr) {
    out->prompt_name.clear();
    out->instruction.clear();
    out->plain_text = plain;
    out->effective_text = plain;
    out->unwrapped_native_template = unwrapped;
    out->added_template = false;
    out->preserved_existing_template = false;
  }
  if (selected_instruction == nullptr) return true;

  const std::string &instruction = *selected_instruction;
  const bool already_prefixed =
      starts_with(plain, instruction) || starts_with(trim_python_whitespace(plain), instruction);
  if (out != nullptr) {
    out->prompt_name = selected_name;
    out->instruction = instruction;
    if (already_prefixed) {
      out->preserved_existing_template = true;
    } else {
      // processing_wemm_embedding.py prepare(): instruction + "\n" + text for
      // export-mode samples; the native renderer later applies its outer trim.
      out->effective_text = instruction + "\n" + plain;
      out->added_template = true;
    }
  }
  return true;
}

}  // namespace ghostane

