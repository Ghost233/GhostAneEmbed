#include "tokenizer_http.h"

#include <string>
#include <vector>

#include "json.h"

namespace ghostane {
namespace {

HttpResponse json_error(int status, const std::string &message) {
  return {status, "application/json", "{\"error\":" + json::quote(message) + "}"};
}

bool read_optional_bool(const json::Value &body, const char *key, bool default_value, bool *out,
                        std::string *error) {
  const json::Value *value = body.find(key);
  if (value == nullptr) {
    *out = default_value;
    return true;
  }
  if (value->type != json::Value::Type::Boolean) {
    *error = std::string("'") + key + "' must be a boolean";
    return false;
  }
  *out = value->boolean;
  return true;
}

bool reject_unknown_fields(const json::Value &body, const std::vector<const char *> &allowed,
                           std::string *error) {
  for (const auto &member : body.object) {
    bool known = false;
    for (const char *name : allowed) {
      if (member.first == name) {
        known = true;
        break;
      }
    }
    if (!known) {
      *error = "unknown field '" + member.first + "'";
      return false;
    }
  }
  return true;
}

HttpResponse handle_tokenize(const std::string &raw_body, const GemmaTokenizer &tokenizer) {
  std::string error;
  const std::optional<json::Value> parsed = json::parse(raw_body, &error);
  if (!parsed.has_value()) return json_error(400, "invalid JSON: " + error);
  if (parsed->type != json::Value::Type::Object) return json_error(400, "request body must be a JSON object");
  if (!reject_unknown_fields(*parsed, {"content", "add_special", "parse_special", "with_pieces"}, &error)) {
    return json_error(400, error);
  }
  const json::Value *content = parsed->find("content");
  if (content == nullptr) return json_error(400, "'content' is required and must be a string");
  if (content->type != json::Value::Type::String) return json_error(400, "'content' must be a string");

  TokenizeOptions options;
  if (!read_optional_bool(*parsed, "add_special", true, &options.add_special, &error)) {
    return json_error(400, error);
  }
  if (!read_optional_bool(*parsed, "parse_special", true, &options.parse_special, &error)) {
    return json_error(400, error);
  }
  bool with_pieces = false;
  if (!read_optional_bool(*parsed, "with_pieces", false, &with_pieces, &error)) {
    return json_error(400, error);
  }

  const std::vector<int64_t> ids = tokenizer.encode(content->string, options);
  std::string body = "{\"tokens\":[";
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (i != 0) body += ",";
    if (with_pieces) {
      body += "{\"id\":" + std::to_string(ids[i]) + ",\"piece\":" + json::quote(tokenizer.piece(ids[i])) + "}";
    } else {
      body += std::to_string(ids[i]);
    }
  }
  body += "]}";
  return {200, "application/json", body};
}

HttpResponse handle_detokenize(const std::string &raw_body, const GemmaTokenizer &tokenizer) {
  std::string error;
  const std::optional<json::Value> parsed = json::parse(raw_body, &error);
  if (!parsed.has_value()) return json_error(400, "invalid JSON: " + error);
  if (parsed->type != json::Value::Type::Object) return json_error(400, "request body must be a JSON object");
  if (!reject_unknown_fields(*parsed, {"tokens", "skip_special_tokens"}, &error)) {
    return json_error(400, error);
  }
  const json::Value *tokens = parsed->find("tokens");
  if (tokens == nullptr) return json_error(400, "'tokens' is required and must be an array of token ids");
  if (tokens->type != json::Value::Type::Array) return json_error(400, "'tokens' must be an array of token ids");

  DecodeOptions options;
  if (!read_optional_bool(*parsed, "skip_special_tokens", true, &options.skip_special_tokens, &error)) {
    return json_error(400, error);
  }
  std::vector<int64_t> ids;
  ids.reserve(tokens->array.size());
  for (std::size_t i = 0; i < tokens->array.size(); ++i) {
    const json::Value &item = tokens->array[i];
    if (item.type != json::Value::Type::Number || !item.number_is_integer) {
      return json_error(400, "'tokens[" + std::to_string(i) + "]' must be an integer token id");
    }
    if (item.integer < 0 || static_cast<std::uint64_t>(item.integer) >= tokenizer.vocabulary_size()) {
      return json_error(400, "'tokens[" + std::to_string(i) + "]' is out of range: " +
                                 std::to_string(item.integer) + " (vocabulary size " +
                                 std::to_string(tokenizer.vocabulary_size()) + ")");
    }
    ids.push_back(item.integer);
  }
  const std::string text = tokenizer.decode(ids, options);
  return {200, "application/json", "{\"content\":" + json::quote(text) + "}"};
}

}  // namespace

std::optional<HttpResponse> handle_tokenizer_request(const HttpRequest &request,
                                                     const GemmaTokenizer *tokenizer) {
  const std::string path = request.path();
  if (path != "/tokenize" && path != "/detokenize") return std::nullopt;
  if (request.method != "POST") {
    return json_error(405, "method not allowed: use POST " + path);
  }
  if (tokenizer == nullptr) {
    return json_error(503, "tokenizer not loaded: start the service with -m <model.gguf>");
  }
  if (path == "/tokenize") return handle_tokenize(request.body, *tokenizer);
  return handle_detokenize(request.body, *tokenizer);
}

}  // namespace ghostane
