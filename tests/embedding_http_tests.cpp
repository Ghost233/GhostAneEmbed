// Unit tests for the /v1/embeddings HTTP contract (T03).
// A fake backend drives request validation and response formatting; real
// Core ML inference and official-reference comparison are covered by
// embedding_blackbox_tests against the live service process.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "embedding_http.h"
#include "json.h"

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

ghostane::ModelMetadata fake_metadata();

class FakeBackend final : public ghostane::EmbeddingBackend {
 public:
  const std::string &model_name() const override { return name; }
  const ghostane::ModelMetadata &metadata() const override { return metadata_; }
  ghostane::EmbedResultKind embed_raw_text(const std::string &text, ghostane::EmbeddingVector *out,
                                           std::string *error) const override {
    ++calls;
    last_text = text;
    last_input_type = ghostane::TextInputType::kRaw;
    last_prompt_name.clear();
    last_dimensions = metadata_.default_dimensions;
    seen_texts.push_back(text);
    if (!reject_on_text.empty() && text == reject_on_text) {
      if (error) *error = reject_on_error;
      return ghostane::EmbedResultKind::kRejected;
    }
    return respond(text, out, error);
  }
  ghostane::EmbedResultKind embed_text(const ghostane::TextRequest &request, ghostane::EmbeddingVector *out,
                                       std::string *error) const override {
    if (request.input_type == ghostane::TextInputType::kRaw && request.prompt_name.empty()) {
      last_dimensions = request.dimensions;
      if (bf16_prefix_pooled) {
        // A bf16_prefix backend (WeMM) receives the requested MRL dimension
        // and returns the already-prefix-pooled vector of exactly that size.
        ++calls;
        last_text = request.text;
        last_input_type = request.input_type;
        last_prompt_name = request.prompt_name;
        seen_texts.push_back(request.text);
        if (!reject_on_text.empty() && request.text == reject_on_text) {
          if (error) *error = reject_on_error;
          return ghostane::EmbedResultKind::kRejected;
        }
        return respond(request.text, out, error);
      }
      return embed_raw_text(request.text, out, error);
    }
    ++calls;
    last_text = request.text;
    last_input_type = request.input_type;
    last_prompt_name = request.prompt_name;
    seen_texts.push_back(request.text);
    if (!reject_on_text.empty() && request.text == reject_on_text) {
      if (error) *error = reject_on_error;
      return ghostane::EmbedResultKind::kRejected;
    }
    if (!supports_task_routing) {
      if (error) {
        *error = request.input_type == ghostane::TextInputType::kRaw
                     ? "'prompt_name' is not supported by this backend; only 'raw' is supported"
                     : "'input_type' '" + std::string(ghostane::text_input_type_name(request.input_type)) +
                               "' is not supported by this backend; only 'raw' is supported";
      }
      return ghostane::EmbedResultKind::kRejected;
    }
    return respond(request.text, out, error);
  }
  ghostane::EmbedResultKind respond(const std::string &text, ghostane::EmbeddingVector *out,
                                    std::string *error) const {
    if (error) *error = error_message;
    if (kind != ghostane::EmbedResultKind::kOk) return kind;
    if (vary_by_text) {
      std::uint64_t hash = 1469598103934665603ull;
      for (const unsigned char c : text) hash = (hash ^ c) * 1099511628211ull;
      // T25c: a bf16_prefix backend (WeMM) pools natively at the requested
      // dimension, so the fake's per-text vector has the requested width.
      const std::size_t width = (bf16_prefix_pooled && last_dimensions >= 3) ? last_dimensions : 768;
      out->values.assign(width, 0.0f);
      out->values[0] = -0.6f;
      out->values[1] = 0.8f;
      out->values[2 + static_cast<std::size_t>(hash % (width - 2))] =
          static_cast<float>(hash % 13) * 0.01f + 0.05f;
      out->token_count = 1 + text.size();
    } else {
      out->values = values;
      out->token_count = token_count;
    }
    out->original_token_count = original_token_count;
    out->truncated = truncated;
    out->function_name = function_name;
    out->bucket_tokens = bucket_tokens;
    out->chunk_count = chunk_count;
    if (wemm_text_execution) {
      // T24 fake long-context backend: original token count is the tokenized
      // length (1 + text bytes when vary_by_text), truncate_text is explicitly
      // capped at truncate_limit with the real original count preserved.
      const std::size_t original = out->token_count;
      const bool item_truncated = !truncate_text.empty() && text == truncate_text;
      out->original_token_count = original;
      out->truncated = item_truncated;
      if (item_truncated) out->token_count = truncate_limit;
      out->function_name = "wemm_ane_24l_64";
      out->bucket_tokens = 64;
      out->chunk_count = (out->token_count + 63) / 64;
    }
    return kind;
  }
  bool supports_text_batches() const override { return supports_batch; }

  std::string name = "embeddinggemma-2";
  ghostane::ModelMetadata metadata_ = fake_metadata();
  std::vector<float> values = [] {
    std::vector<float> v(768, 0.0f);
    v[0] = -0.6f;
    v[1] = 0.8f;
    return v;
  }();
  std::size_t token_count = 6;
  std::size_t original_token_count = 0;
  bool truncated = false;
  std::string function_name;
  std::size_t bucket_tokens = 0;
  ghostane::EmbedResultKind kind = ghostane::EmbedResultKind::kOk;
  std::string error_message = "rejected by backend";
  std::string reject_on_text;
  std::string reject_on_error = "rejected by backend";
  bool supports_batch = true;
  bool vary_by_text = false;
  bool supports_task_routing = true;
  bool bf16_prefix_pooled = false;
  bool wemm_text_execution = false;
  std::string truncate_text;
  std::size_t truncate_limit = 0;
  std::size_t chunk_count = 0;
  mutable int calls = 0;
  mutable std::size_t last_dimensions = 0;
  mutable std::string last_text;
  mutable std::vector<std::string> seen_texts;
  mutable ghostane::TextInputType last_input_type = ghostane::TextInputType::kRaw;
  mutable std::string last_prompt_name;
};

ghostane::HttpResponse post(const std::string &body, const ghostane::EmbeddingBackend *backend,
                            ghostane::ReadinessState state = ghostane::ReadinessState::kReady) {
  ghostane::HttpRequest request;
  request.method = "POST";
  request.target = "/v1/embeddings";
  request.body = body;
  auto response = ghostane::handle_embedding_request(request, backend, state);
  return response.value_or(ghostane::HttpResponse{0, "", ""});
}

bool contains(const std::string &text, const std::string &needle) {
  return text.find(needle) != std::string::npos;
}

bool parses_with_error(const ghostane::HttpResponse &response, std::string *error) {
  const auto parsed = ghostane::json::parse(response.body, error);
  return parsed.has_value() && parsed->find("error") != nullptr &&
         parsed->find("error")->type == ghostane::json::Value::Type::String;
}

// T25d: a task-routing WeMM-shaped fake that records the task batch seam.
class TaskBatchFakeBackend final : public ghostane::EmbeddingBackend {
 public:
  TaskBatchFakeBackend() {
    metadata_.model = "wemm-embedding-omni-0.9b";
    metadata_.default_dimensions = 1024;
    metadata_.mrl_dimensions = {64, 128, 256, 512, 1024};
    metadata_.normalization = "bf16_prefix";
    metadata_.pooling = "last";
    metadata_.pooling_normalization = "bf16_prefix";
    metadata_.pooling_marker = "<embedding>";
    metadata_.pooling_marker_token_id = 248077;
    metadata_.weight_source_sha256 = "e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8";
    metadata_.profile = "ane-fp16+cpu-fp32";
    metadata_.effective_profile = "ane-fp16+cpu-fp32";
    metadata_.compute_units = "privateANE+CPU";
    metadata_.requested_quant = "original";
    metadata_.source_dtype = "bf16-safetensors";
  }
  const std::string &model_name() const override { return metadata_.model; }
  const ghostane::ModelMetadata &metadata() const override { return metadata_; }
  ghostane::EmbedResultKind embed_raw_text(const std::string &text, ghostane::EmbeddingVector *out,
                                           std::string *error) const override {
    ghostane::TextRequest request;
    request.text = text;
    return embed_text(request, out, error);
  }
  ghostane::EmbedResultKind embed_text(const ghostane::TextRequest &request, ghostane::EmbeddingVector *out,
                                        std::string *error) const override {
    ++single_calls;
    single_requests.push_back(request);
    return respond(request, out, error);
  }
  ghostane::EmbedResultKind embed_text_batch(const std::vector<ghostane::TextRequest> &requests,
                                              std::vector<ghostane::EmbeddingVector> *out,
                                              std::string *error) const override {
    ++batch_calls;
    last_batch = requests;
    out->clear();
    if (requests.empty()) return ghostane::EmbedResultKind::kOk;
    for (std::size_t i = 0; i < requests.size(); ++i) {
      if (!reject_on_text.empty() && requests[i].text == reject_on_text) {
        if (error) *error = "batch element at index " + std::to_string(i) + ": rejected by task-batch backend";
        return ghostane::EmbedResultKind::kRejected;
      }
    }
    out->reserve(requests.size());
    for (std::size_t i = 0; i < requests.size(); ++i) {
      ghostane::EmbeddingVector item;
      std::string item_error;
      const ghostane::EmbedResultKind kind = respond(requests[i], &item, &item_error);
      if (kind != ghostane::EmbedResultKind::kOk) {
        out->clear();
        if (error) *error = "batch element at index " + std::to_string(i) + ": " + item_error;
        return kind;
      }
      out->push_back(std::move(item));
    }
    return ghostane::EmbedResultKind::kOk;
  }
  bool supports_text_batches() const override { return true; }
  ghostane::EmbedResultKind respond(const ghostane::TextRequest &request, ghostane::EmbeddingVector *out,
                                     std::string *error) const {
    if (!reject_on_text.empty() && request.text == reject_on_text) {
      if (error) *error = "rejected by task-batch item";
      return ghostane::EmbedResultKind::kRejected;
    }
    const std::size_t width = request.dimensions == 0 ? metadata_.default_dimensions : request.dimensions;
    std::uint64_t hash = 1469598103934665603ull;
    const std::string identity = request.text + "|" + ghostane::text_input_type_name(request.input_type) + "|" +
                                 request.prompt_name;
    for (const unsigned char c : identity) hash = (hash ^ c) * 1099511628211ull;
    out->values.assign(width, 0.0f);
    out->values[0] = -0.6f;
    out->values[1] = 0.8f;
    out->values[2 + static_cast<std::size_t>(hash % (width - 2))] =
        static_cast<float>(hash % 13) * 0.01f + 0.05f;
    std::size_t tokens = 7;
    if (request.input_type == ghostane::TextInputType::kQuery) tokens += 9;
    else if (request.input_type == ghostane::TextInputType::kDocument) tokens += 7;
    if (!request.prompt_name.empty()) tokens += 7 + request.prompt_name.size();
    out->token_count = tokens;
    if (!wrong_width_text.empty() && request.text == wrong_width_text && !out->values.empty()) out->values.pop_back();
    if (!nonfinite_text.empty() && request.text == nonfinite_text && out->values.size() > 2) out->values[2] = std::nanf("");
    return ghostane::EmbedResultKind::kOk;
  }
  ghostane::ModelMetadata metadata_;
  mutable int single_calls = 0;
  mutable int batch_calls = 0;
  mutable std::vector<ghostane::TextRequest> single_requests;
  mutable std::vector<ghostane::TextRequest> last_batch;
  std::string reject_on_text;
  std::string wrong_width_text;
  std::string nonfinite_text;
};

const ghostane::json::Value *data0(const ghostane::json::Value &root) {
  const auto *data = root.find("data");
  if (data == nullptr || data->type != ghostane::json::Value::Type::Array || data->array.empty()) return nullptr;
  return &data->array[0];
}

std::vector<double> entry_vector(const ghostane::json::Value &entry) {
  const auto *embedding = entry.find("embedding");
  if (embedding == nullptr || embedding->type != ghostane::json::Value::Type::Array) return {};
  std::vector<double> out;
  out.reserve(embedding->array.size());
  for (const auto &item : embedding->array) {
    if (item.type != ghostane::json::Value::Type::Number) return {};
    out.push_back(item.number);
  }
  return out;
}

std::vector<double> response_vector(const ghostane::HttpResponse &response) {
  std::string error;
  const auto root = response.status == 200 ? ghostane::json::parse(response.body, &error) : std::nullopt;
  if (!root.has_value()) return {};
  const auto *entry = data0(*root);
  return entry != nullptr ? entry_vector(*entry) : std::vector<double>{};
}

bool integer_is(const ghostane::json::Value *value, int64_t expected) {
  return value != nullptr && value->type == ghostane::json::Value::Type::Number && value->number_is_integer &&
         value->integer == expected;
}

bool string_is(const ghostane::json::Value *value, const std::string &expected) {
  return value != nullptr && value->type == ghostane::json::Value::Type::String && value->string == expected;
}

bool all_finite(const ghostane::json::Value *embedding) {
  if (embedding == nullptr || embedding->type != ghostane::json::Value::Type::Array) return false;
  for (const auto &item : embedding->array) {
    if (item.type != ghostane::json::Value::Type::Number || !std::isfinite(item.number)) return false;
  }
  return true;
}

ghostane::ModelMetadata fake_metadata() {
  ghostane::ModelMetadata metadata;
  metadata.weight_source_sha256 =
      "e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8";
  return metadata;
}

std::string expected_signature(std::size_t dimensions) {
  switch (dimensions) {
    case 128:
      return "93a595e10a0ba34e6344c224b94ba49ba4147af820e54d54bee076ebbc04c283";
    case 256:
      return "0f3ccfc4796c80d2cd9bdebb68a8f8d3c1ae8d24ae4d9fa8fa1105c45bcd39fc";
    case 512:
      return "d9e55ece003da4ef35c77ea73645245ded04516d8b77d048898743cf1ba88859";
    case 768:
      return "0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403";
    default:
      return "";
  }
}

std::vector<double> expected_mrl(const std::vector<float> &raw, std::size_t dimensions) {
  double norm_squared = 0.0;
  for (std::size_t i = 0; i < dimensions; ++i) {
    norm_squared += static_cast<double>(raw[i]) * static_cast<double>(raw[i]);
  }
  const double norm = std::sqrt(norm_squared);
  std::vector<double> out;
  out.reserve(dimensions);
  for (std::size_t i = 0; i < dimensions; ++i) out.push_back(static_cast<double>(raw[i]) / norm);
  return out;
}

std::vector<float> patterned_native_vector() {
  std::vector<float> values(768, 0.0f);
  for (std::size_t i = 0; i < values.size(); ++i) {
    const float magnitude = static_cast<float>(1 + (i % 9)) * 0.125f;
    values[i] = (i % 3 == 0) ? -magnitude : magnitude;
  }
  return values;
}

void test_routing_and_readiness() {
  std::printf("\n[routing and readiness]\n");
  FakeBackend backend;
  ghostane::HttpRequest other;
  other.method = "POST";
  other.target = "/tokenize";
  check(!ghostane::handle_embedding_request(other, &backend, ghostane::ReadinessState::kReady).has_value(),
        "non-embedding paths are left to other handlers");

  ghostane::HttpRequest get;
  get.method = "GET";
  get.target = "/v1/embeddings";
  auto get_response = ghostane::handle_embedding_request(get, &backend, ghostane::ReadinessState::kReady);
  check(get_response.has_value() && get_response->status == 405, "GET /v1/embeddings is 405");

  const auto loading = post(R"({"input":"hello"})", nullptr, ghostane::ReadinessState::kLoading);
  check(loading.status == 503 && contains(loading.body, "loading"), "loading backend returns 503 loading");
  const auto unloaded = post(R"({"input":"hello"})", nullptr, ghostane::ReadinessState::kNotLoaded);
  check(unloaded.status == 503 && contains(unloaded.body, "not loaded"),
        "unloaded backend returns 503 not loaded");
  const auto no_backend_ready = post(R"({"input":"hello"})", nullptr, ghostane::ReadinessState::kReady);
  check(no_backend_ready.status == 503, "missing backend never reports embedding success");
  check(backend.calls == 0, "unready requests never call the backend");
}

void test_success_shape() {
  std::printf("\n[success response shape]\n");
  FakeBackend backend;
  backend.values[0] = -0.125f;
  backend.values[1] = 0.33333334f;
  backend.token_count = 7;
  const auto response = post(R"({"input":"hello world"})", &backend);
  check(response.status == 200, "valid raw input returns 200");
  check(backend.calls == 1 && backend.last_text == "hello world", "backend receives the raw text unchanged");
  std::string error;
  const auto root = ghostane::json::parse(response.body, &error);
  check(root.has_value(), "response is strict JSON: " + error);
  if (!root.has_value()) return;
  const auto *model = root->find("model");
  check(model && model->type == ghostane::json::Value::Type::String && model->string == "embeddinggemma-2",
        "response model defaults to the model id");
  const auto *object = root->find("object");
  check(object && object->string == "list", "response object is 'list'");
  const auto *usage = root->find("usage");
  check(usage && usage->type == ghostane::json::Value::Type::Object, "response has usage object");
  if (usage) {
    const auto *prompt = usage->find("prompt_tokens");
    const auto *total = usage->find("total_tokens");
    check(prompt && prompt->number_is_integer && prompt->integer == 7, "usage.prompt_tokens is the evaluated token count");
    check(total && total->number_is_integer && total->integer == 7, "usage.total_tokens equals prompt_tokens");
  }
  const auto *data = root->find("data");
  check(data && data->type == ghostane::json::Value::Type::Array && data->array.size() == 1,
        "single input returns exactly one data entry");
  const auto *entry = data0(*root);
  check(entry != nullptr, "data[0] exists");
  if (entry == nullptr) return;
  const auto *index = entry->find("index");
  check(index && index->number_is_integer && index->integer == 0, "data[0].index is 0");
  const auto *obj = entry->find("object");
  check(obj && obj->string == "embedding", "data[0].object is 'embedding'");
  check(entry->find("encoding_format") == nullptr, "float response does not add a nonstandard encoding_format field");
  const auto *embedding = entry->find("embedding");
  check(all_finite(embedding) && embedding->array.size() == 768, "embedding has 768 finite numbers");
  const auto *dimensions = root->find("dimensions");
  check(dimensions && dimensions->number_is_integer && dimensions->integer == 768,
        "omitted dimensions defaults to 768 in the response");
  const auto *normalization = root->find("normalization");
  check(normalization && normalization->type == ghostane::json::Value::Type::String &&
            normalization->string == "l2",
        "response reports the l2 normalization protocol");
  const auto *signature = root->find("index_signature");
  check(signature && signature->type == ghostane::json::Value::Type::String &&
            signature->string == expected_signature(768),
        "response carries the 768-dimension index signature");
  if (embedding && embedding->array.size() == 768) {
    const std::vector<double> expected = expected_mrl(backend.values, 768);
    check(std::fabs(embedding->array[0].number - expected[0]) < 1e-7,
          "embedding[0] is the re-normalized leading dimension");
    check(std::fabs(embedding->array[1].number - expected[1]) < 2e-7,
          "embedding[1] round-trips float32 after host normalization");
  }
}

void test_request_options() {
  std::printf("\n[request options]\n");
  FakeBackend backend;
  const auto explicit_ok = post(
      R"({"input":"hi","model":"embeddinggemma-2","encoding_format":"float","input_type":"raw"})", &backend);
  check(explicit_ok.status == 200, "explicit model, encoding_format=float and input_type=raw are accepted");
  {
    std::string error;
    const auto root = ghostane::json::parse(explicit_ok.body, &error);
    check(root.has_value() && root->find("model") && root->find("model")->string == "embeddinggemma-2",
          "matching request model reports the instance-bound model id");
  }
  const auto mismatched = post(R"({"input":"hi","model":"my-index-model"})", &backend);
  check(mismatched.status == 400 && contains(mismatched.body, "only serves") &&
            contains(mismatched.body, "embeddinggemma-2"),
        "non-matching request model is explicitly rejected, never echoed or hot-switched");
  const auto nullable = post(R"({"input":"hi","model":null})", &backend);
  check(nullable.status == 400, "model must be a string when present");
  const auto empty_model = post(R"({"input":"hi","model":""})", &backend);
  check(empty_model.status == 400, "empty model is rejected");
  const auto query_ok = post(R"({"input":"hi","input_type":"query"})", &backend);
  check(query_ok.status == 200 && backend.last_text == "hi" &&
            backend.last_input_type == ghostane::TextInputType::kQuery && backend.last_prompt_name.empty(),
        "input_type=query is routed to the backend with the unchanged text");
  const auto document_ok = post(R"({"input":"hi","input_type":"document"})", &backend);
  check(document_ok.status == 200 && backend.last_text == "hi" &&
            backend.last_input_type == ghostane::TextInputType::kDocument && backend.last_prompt_name.empty(),
        "input_type=document is routed to the backend with the unchanged text");
  const int calls_before_bad_type = backend.calls;
  for (const std::string literal :
       {std::string(R"("Query")"), std::string(R"("search_query")"), std::string(R"("clustering")"),
        std::string(R"("raw ")"), std::string(R"("")"), std::string("null"), std::string("true"),
        std::string("1"), std::string(R"(["query"])")}) {
    const auto bad = post(std::string(R"({"input":"hi","input_type":)") + literal + "}", &backend);
    check(bad.status == 400 && contains(bad.body, "input_type") && contains(bad.body, "raw") &&
              contains(bad.body, "query") && contains(bad.body, "document"),
          "invalid input_type literal " + literal +
              " is rejected with 400 listing raw, query and document");
  }
  check(backend.calls == calls_before_bad_type, "invalid input_type values never reach the backend");
  const auto prompt_ok = post(R"({"input":"hi","prompt_name":"Classification"})", &backend);
  check(prompt_ok.status == 200 && backend.last_input_type == ghostane::TextInputType::kRaw &&
            backend.last_prompt_name == "Classification" && backend.last_text == "hi",
        "prompt_name is routed to the backend while omitted input_type remains raw");
  const auto prompt_with_raw = post(R"({"input":"hi","input_type":"raw","prompt_name":"STS"})", &backend);
  check(prompt_with_raw.status == 200 && backend.last_prompt_name == "STS",
        "prompt_name with explicit input_type=raw is accepted");
  const auto prompt_conflict =
      post(R"({"input":"hi","input_type":"query","prompt_name":"STS"})", &backend);
  check(prompt_conflict.status == 400 && contains(prompt_conflict.body, "prompt_name") &&
            contains(prompt_conflict.body, "input_type"),
        "prompt_name combined with non-raw input_type is rejected with 400");
  for (const std::string literal : {std::string("null"), std::string("true"), std::string("1"),
                                    std::string(R"(["STS"])"), std::string(R"({"name":"STS"})")}) {
    const auto bad = post(std::string(R"({"input":"hi","prompt_name":)") + literal + "}", &backend);
    check(bad.status == 400 && contains(bad.body, "prompt_name"),
          "non-string prompt_name literal " + literal + " is rejected with 400");
  }
  const auto empty_prompt = post(R"({"input":"hi","prompt_name":""})", &backend);
  check(empty_prompt.status == 400 && contains(empty_prompt.body, "prompt_name"),
        "empty prompt_name is rejected with 400");
}

void test_rejections() {
  std::printf("\n[request rejections]\n");
  FakeBackend backend;
  struct Case {
    std::string body;
    int expected_status;
    const char *needle;
    const char *label;
  };
  const std::vector<Case> cases = {
      {"", 400, "invalid JSON", "empty body"},
      {"{not json", 400, "invalid JSON", "malformed JSON"},
      {"[]", 400, "JSON object", "non-object body"},
      {R"({"model":"x"})", 400, "input", "missing input"},

      {R"({"input":42})", 400, "string", "numeric input rejected"},
      {R"({"input":"a","encoding_format":"base64"})", 400, "only 'float'", "base64 encoding rejected"},
      {R"({"input":"a","encoding_format":"hex"})", 400, "encoding_format", "unknown encoding rejected"},
      {R"({"input":"a","encoding_format":1})", 400, "string", "non-string encoding_format rejected"},
      {R"({"input":"a","dimensions":384})", 400, "dimensions", "unsupported MRL dimensions rejected"},
      {R"({"input":"a","bogus":true})", 400, "unknown field", "unknown field rejected"},
  };
  for (const Case &c : cases) {
    const auto response = post(c.body, &backend);
    std::string parse_error;
    const bool ok = response.status == c.expected_status && parses_with_error(response, &parse_error) &&
                    contains(response.body, c.needle);
    check(ok, std::string(c.label) + " -> " + std::to_string(c.expected_status) + " error mentioning '" +
                  c.needle + "' (got " + std::to_string(response.status) + " " + response.body.substr(0, 160) + ")");
  }
  check(backend.calls == 0, "rejected requests never reach the backend");
}

void test_task_routing_and_flat_objects() {
  std::printf("\n[text task routing, omitted input_type and flat objects]\n");
  FakeBackend backend;
  const auto omitted = post(R"({"input":"hello world"})", &backend);
  check(omitted.status == 200 && backend.last_input_type == ghostane::TextInputType::kRaw &&
            backend.last_prompt_name.empty() && backend.last_text == "hello world",
        "omitted input_type routes to the backend as raw");
  const auto explicit_raw = post(R"({"input":"hello world","input_type":"raw"})", &backend);
  check(explicit_raw.status == 200 && explicit_raw.body == omitted.body &&
            backend.last_input_type == ghostane::TextInputType::kRaw,
        "explicit input_type=raw is indistinguishable from omission");

  // A backend without task routing (such as WeMM before T25a) keeps rejecting
  // non-raw semantics explicitly and still serves raw afterwards.
  FakeBackend legacy;
  legacy.supports_task_routing = false;
  const auto legacy_raw = post(R"({"input":"hello"})", &legacy);
  check(legacy_raw.status == 200, "backend without task routing still serves raw");
  const auto legacy_query = post(R"({"input":"hello","input_type":"query"})", &legacy);
  check(legacy_query.status == 400 && contains(legacy_query.body, "raw") && contains(legacy_query.body, "query"),
        "non-raw input_type on a legacy backend is rejected with 400 naming raw");
  const auto legacy_document = post(R"({"input":"hello","input_type":"document"})", &legacy);
  check(legacy_document.status == 400 && contains(legacy_document.body, "raw"),
        "document input_type on a legacy backend is rejected with 400 naming raw");
  const auto legacy_prompt = post(R"({"input":"hello","prompt_name":"STS"})", &legacy);
  check(legacy_prompt.status == 400 && contains(legacy_prompt.body, "prompt_name") &&
            contains(legacy_prompt.body, "raw"),
        "prompt_name on a legacy backend is rejected with 400 naming raw");
  const auto legacy_recovery = post(R"({"input":"hello"})", &legacy);
  check(legacy_recovery.status == 200, "legacy backend serves raw again after task rejections");

  // Flat text-only objects may carry input_type per object or inherit top-level.
  const auto flat_query =
      post(R"({"input":{"text":"hello","input_type":"query"}})", &backend);
  check(flat_query.status == 200 && backend.last_text == "hello" &&
            backend.last_input_type == ghostane::TextInputType::kQuery,
        "flat text-only object input_type=query is routed as query");
  const auto flat_doc =
      post(R"({"input":{"text":"hello","input_type":"document"}})", &backend);
  check(flat_doc.status == 200 && backend.last_input_type == ghostane::TextInputType::kDocument,
        "flat text-only object input_type=document is routed as document");
  const auto flat_agree =
      post(R"({"input":{"text":"hello","input_type":"query"},"input_type":"query"})", &backend);
  check(flat_agree.status == 200 && backend.last_input_type == ghostane::TextInputType::kQuery,
        "agreeing top-level and flat-object input_type are accepted");
  const auto flat_conflict =
      post(R"({"input":{"text":"hello","input_type":"query"},"input_type":"document"})", &backend);
  check(flat_conflict.status == 400 && contains(flat_conflict.body, "input_type"),
        "conflicting top-level and flat-object input_type are rejected with 400");
  const auto flat_bad =
      post(R"({"input":{"text":"hello","input_type":"clustering"}})", &backend);
  check(flat_bad.status == 400 && contains(flat_bad.body, "input_type"),
        "unsupported input_type inside a flat object is rejected with 400");
  const auto flat_prompt =
      post(R"({"input":{"text":"hello"},"prompt_name":"Classification"})", &backend);
  check(flat_prompt.status == 200 && backend.last_prompt_name == "Classification" &&
            backend.last_input_type == ghostane::TextInputType::kRaw && backend.last_text == "hello",
        "top-level prompt_name applies to a flat text-only object");

  // Task templates are text-only; image requests must not silently ignore them.
  const int calls_before_multimodal = backend.calls;
  const auto image_query = post(
      R"({"input":{"text":"cat","image":"/tmp/cat.png","input_type":"query"}})", &backend);
  check(image_query.status == 400 && contains(image_query.body, "text-only"),
        "image object with non-raw input_type is rejected with a text-only diagnostic");
  const auto top_image_query =
      post(R"({"input":{"text":"cat","image":"/tmp/cat.png"},"input_type":"document"})", &backend);
  check(top_image_query.status == 400 && contains(top_image_query.body, "text-only"),
        "top-level non-raw input_type with an image object is rejected with a text-only diagnostic");
  const auto image_prompt =
      post(R"({"input":{"text":"cat","image":"/tmp/cat.png"},"prompt_name":"STS"})", &backend);
  check(image_prompt.status == 400 && contains(image_prompt.body, "text-only"),
        "prompt_name with an image object is rejected with a text-only diagnostic");
  const auto ordered_image_query = post(
      R"({"input":[{"text":"before","input_type":"query"},{"image":"/tmp/cat.png"}]})", &backend);
  check(ordered_image_query.status == 400 && contains(ordered_image_query.body, "text-only"),
        "ordered image parts with non-raw input_type are rejected with a text-only diagnostic");
  check(backend.calls == calls_before_multimodal,
        "rejected multimodal task-prefix requests never reach the backend");
  const auto after_image_reject = post(R"({"input":"hello","input_type":"query"})", &backend);
  check(after_image_reject.status == 200 && backend.last_input_type == ghostane::TextInputType::kQuery,
        "valid query request recovers after multimodal task-prefix rejections");
}

void test_mrl_dimensions() {
  std::printf("\n[MRL dimensions and signatures]\n");
  FakeBackend backend;
  backend.values = patterned_native_vector();
  const std::vector<float> raw = backend.values;
  for (const std::size_t dimensions : {std::size_t{128}, std::size_t{256}, std::size_t{512}, std::size_t{768}}) {
    const std::string body =
        std::string(R"({"input":"hello world","dimensions":)") + std::to_string(dimensions) + "}";
    const auto response = post(body, &backend);
    const std::string label = "dimensions=" + std::to_string(dimensions);
    check(response.status == 200, label + ": explicit dimensions returns 200");
    std::string error;
    const auto root = ghostane::json::parse(response.body, &error);
    if (!root.has_value()) {
      check(false, label + ": response is strict JSON: " + error);
      continue;
    }
    const auto *entry = data0(*root);
    const auto *embedding = entry ? entry->find("embedding") : nullptr;
    check(embedding && embedding->type == ghostane::json::Value::Type::Array &&
              embedding->array.size() == dimensions,
          label + ": embedding has exactly " + std::to_string(dimensions) + " numbers");
    if (!embedding || embedding->array.size() != dimensions) continue;
    const std::vector<double> expected = expected_mrl(raw, dimensions);
    double max_diff = 0.0;
    double norm_squared = 0.0;
    for (std::size_t i = 0; i < dimensions; ++i) {
      const auto &value = embedding->array[i];
      if (value.type != ghostane::json::Value::Type::Number || !std::isfinite(value.number)) {
        max_diff = 1e9;
        break;
      }
      max_diff = std::max(max_diff, std::fabs(value.number - expected[i]));
      norm_squared += value.number * value.number;
    }
    check(max_diff < 1e-6, label + ": keeps leading dimensions and L2-normalizes again (max diff " +
                               std::to_string(max_diff) + ")");
    check(std::fabs(std::sqrt(norm_squared) - 1.0) < 1e-6, label + ": returned vector has unit L2 norm");
    const auto *dims_field = root->find("dimensions");
    check(dims_field && dims_field->number_is_integer && dims_field->integer == static_cast<int64_t>(dimensions),
          label + ": response dimensions echoes " + std::to_string(dimensions));
    const auto *normalization = root->find("normalization");
    check(normalization && normalization->type == ghostane::json::Value::Type::String &&
              normalization->string == "l2",
          label + ": response normalization is l2");
    const auto *signature = root->find("index_signature");
    check(signature && signature->type == ghostane::json::Value::Type::String &&
              signature->string == expected_signature(dimensions),
          label + ": response carries the dimension-specific index signature");
    const auto *model = root->find("model");
    check(model && model->string == "embeddinggemma-2", label + ": model id is unchanged");
    const auto *usage = root->find("usage");
    const auto *prompt = usage ? usage->find("prompt_tokens") : nullptr;
    check(prompt && prompt->number_is_integer && prompt->integer == 6, label + ": usage reports real token count");
  }
  {
    const auto omitted = post(R"({"input":"hello world"})", &backend);
    const auto explicit768 = post(R"({"input":"hello world","dimensions":768})", &backend);
    std::string error;
    const auto omitted_root = ghostane::json::parse(omitted.body, &error);
    const auto explicit_root = ghostane::json::parse(explicit768.body, &error);
    const auto *omitted_entry = omitted_root ? data0(*omitted_root) : nullptr;
    const auto *explicit_entry = explicit_root ? data0(*explicit_root) : nullptr;
    const auto *a = omitted_entry ? omitted_entry->find("embedding") : nullptr;
    const auto *b = explicit_entry ? explicit_entry->find("embedding") : nullptr;
    bool equal = a != nullptr && b != nullptr && a->array.size() == 768 && b->array.size() == 768;
    if (equal) {
      for (std::size_t i = 0; i < 768; ++i) {
        if (a->array[i].number != b->array[i].number) {
          equal = false;
          break;
        }
      }
    }
    check(omitted.status == 200 && explicit768.status == 200 && equal,
          "omitted dimensions defaults to 768 and matches explicit dimensions=768 exactly");
  }
  {
    backend.metadata_.weight_source_sha256 =
        "0000000000000000000000000000000000000000000000000000000000000000";
    const auto response = post(R"({"input":"hello world","dimensions":128})", &backend);
    std::string error;
    const auto root = ghostane::json::parse(response.body, &error);
    const auto *signature = root ? root->find("index_signature") : nullptr;
    check(response.status == 200 && signature && signature->string != expected_signature(128),
          "response signature follows the backend source fingerprint");
  }
}

void test_invalid_dimensions() {
  std::printf("\n[invalid dimensions]\n");
  FakeBackend backend;
  backend.values = patterned_native_vector();
  const auto baseline = post(R"({"input":"hello world","dimensions":128})", &backend);
  check(baseline.status == 200, "valid dimensions=128 baseline succeeds");
  check(backend.calls == 1, "baseline request reached the backend once");
  struct Case {
    const char *dimensions_json;
    const char *label;
  };
  const std::vector<Case> cases = {
      {"0", "zero"}, {"-1", "negative -1"}, {"-128", "negative -128"}, {"64", "below range 64"},
      {"127", "between 64 and 128"}, {"257", "between 256 and 512"}, {"384", "unsupported 384"},
      {"513", "above 512"}, {"1024", "beyond native 1024"}, {"128.0", "float literal 128.0"},
      {"256.5", "fractional 256.5"}, {R"("256")", "string 256"}, {"true", "boolean true"},
      {"false", "boolean false"}, {"null", "null"}, {"[256]", "array [256]"},
      {R"({"value":256})", "object"}, {"1e20", "very large integer"}, {"18446744073709551616", "int64 overflow"},
  };
  for (const Case &c : cases) {
    const std::string body = std::string(R"({"input":"hello world","dimensions":)") + c.dimensions_json + "}";
    const auto response = post(body, &backend);
    check(response.status == 400 && contains(response.body, "dimensions") &&
              contains(response.body, R"("error")"),
          std::string("dimensions=") + c.label + " is rejected with HTTP 400 naming dimensions");
  }
  check(backend.calls == 1, "all invalid dimensions are rejected before calling the backend");
  const auto after = post(R"({"input":"hello world","dimensions":128})", &backend);
  check(after.status == 200 && after.body == baseline.body,
        "valid request recovers exactly after dimension rejections");
}

void test_backend_failures() {
  std::printf("\n[backend failures]\n");
  FakeBackend backend;
  backend.kind = ghostane::EmbedResultKind::kRejected;
  backend.error_message = "input is too long: 65 tokens exceeds the 64-token short bucket";
  const auto rejected = post(R"({"input":"long"})", &backend);
  check(rejected.status == 400 && contains(rejected.body, "too long"),
        "backend token-limit rejection becomes HTTP 400 with the diagnostic");
  backend.kind = ghostane::EmbedResultKind::kInternalError;
  backend.error_message = "inference failed";
  const auto internal = post(R"({"input":"x"})", &backend);
  check(internal.status == 500 && contains(internal.body, "inference failed"),
        "backend inference failure becomes HTTP 500");
  backend.kind = ghostane::EmbedResultKind::kOk;
  backend.values[10] = std::nanf("");
  const auto nonfinite = post(R"({"input":"x"})", &backend);
  check(nonfinite.status == 500 && contains(nonfinite.body, "non-finite"),
        "non-finite model output is rejected instead of emitting invalid JSON");
  backend.values.assign(10, 0.1f);
  const auto short_vector = post(R"({"input":"x"})", &backend);
  check(short_vector.status == 500, "non-768 embedding is rejected");
  backend.values.assign(768, 0.0f);
  const auto zero_norm = post(R"({"input":"x","dimensions":128})", &backend);
  check(zero_norm.status == 500 && contains(zero_norm.body, "zero"),
        "zero-norm native output cannot be L2-normalized and returns 500");
  backend.values = patterned_native_vector();
  backend.values[5] = std::nanf("");
  const auto nonfinite_mrl = post(R"({"input":"x","dimensions":128})", &backend);
  check(nonfinite_mrl.status == 500 && contains(nonfinite_mrl.body, "non-finite"),
        "non-finite native output is rejected before MRL truncation");
}

void test_weMM_backend_dimension() {
  std::printf("\n[WeMM MRL bf16_prefix backend contract]\n");
  FakeBackend backend;
  backend.name = "wemm-embedding-omni-0.9b";
  backend.metadata_.model = "wemm-embedding-omni-0.9b";
  backend.metadata_.default_dimensions = 1024;
  backend.metadata_.mrl_dimensions = {64, 128, 256, 512, 1024};
  backend.metadata_.normalization = "bf16_prefix";
  backend.bf16_prefix_pooled = true;
  // Deliberately not unit norm: HTTP must pass the bf16_prefix backend's
  // already pooled vector through without a second FP64 re-normalization.
  backend.values.assign(1024, 0.0f);
  backend.values[0] = 0.5f;
  backend.values[1] = 0.5f;
  backend.token_count = 7;
  const auto ok = post(R"({"input":"hello world"})", &backend);
  check(ok.status == 200, "1024-dimension WeMM backend returns 200");
  check(backend.last_dimensions == 1024,
        "omitted dimensions passes the native default 1024 to the bf16_prefix backend");
  std::string error;
  const auto root = ghostane::json::parse(ok.body, &error);
  check(root.has_value() && root->find("model") && root->find("model")->string == "wemm-embedding-omni-0.9b",
        "WeMM response model defaults to wemm-embedding-omni-0.9b");
  check(root.has_value() && data0(*root) && all_finite(data0(*root)->find("embedding")) &&
            data0(*root)->find("embedding")->array.size() == 1024,
        "WeMM response embeds 1024 finite values");
  bool pass_through = root.has_value() && data0(*root) != nullptr;
  if (pass_through) {
    const auto *embedding = data0(*root)->find("embedding");
    pass_through = embedding->array.size() == 1024 && embedding->array[0].number == 0.5 &&
                   embedding->array[1].number == 0.5 && embedding->array[2].number == 0.0;
  }
  check(pass_through,
        "bf16_prefix native output is returned as-is (no extra HTTP-side renormalization)");
  check(root.has_value() && root->find("dimensions") && root->find("dimensions")->integer == 1024 &&
            root->find("normalization") && root->find("normalization")->string == "bf16_prefix" &&
            root->find("index_signature") && root->find("index_signature")->string ==
                ghostane::compute_index_signature(backend.metadata_, 1024),
        "WeMM 1024 response reports dimensions, bf16_prefix and the 1024 index signature");
  // Explicit MRL dimensions are forwarded to the backend and echoed.
  for (const std::size_t dimension : {std::size_t{64}, std::size_t{128}, std::size_t{256},
                                       std::size_t{512}, std::size_t{1024}}) {
    backend.values.assign(dimension, 0.0f);
    if (dimension >= 2) {
      backend.values[0] = 0.5f;
      backend.values[1] = 0.5f;
    } else {
      backend.values[0] = 1.0f;
    }
    const auto reply = post(
        std::string(R"({"input":"hello world","dimensions":)") + std::to_string(dimension) + "}",
        &backend);
    const std::string label = "WeMM dimensions=" + std::to_string(dimension);
    const auto parsed = ghostane::json::parse(reply.body, &error);
    check(backend.last_dimensions == dimension,
          label + ": requested MRL dimension is forwarded to the bf16_prefix backend");
    check(reply.status == 200 && parsed.has_value() && data0(*parsed) != nullptr &&
              data0(*parsed)->find("embedding")->array.size() == dimension &&
              all_finite(data0(*parsed)->find("embedding")),
          label + ": 200 with exactly " + std::to_string(dimension) + " finite values");
    check(parsed.has_value() && parsed->find("dimensions") && parsed->find("dimensions")->integer ==
                static_cast<int64_t>(dimension) &&
              parsed->find("normalization") && parsed->find("normalization")->string == "bf16_prefix" &&
              parsed->find("index_signature") && parsed->find("index_signature")->string ==
                  ghostane::compute_index_signature(backend.metadata_, dimension),
          label + ": response echoes dimensions, bf16_prefix and the dimension signature");
    if (dimension >= 2 && parsed.has_value()) {
      check(data0(*parsed)->find("embedding")->array[0].number == 0.5,
            label + ": backend pooled values pass through without HTTP renormalization");
    }
  }
  // Unsupported MRL dimensions are rejected before the backend is called.
  const int calls_before = backend.calls;
  for (const char *literal : {"0", "-1", "32", "63", "65", "2048", "4096", "1024.0",
                               "\"64\"", "true", "null"}) {
    const auto rejected = post(std::string(R"({"input":"hello world","dimensions":)") + literal + "}", &backend);
    check(rejected.status == 400 && contains(rejected.body, "dimensions") && parses_with_error(rejected, &error),
          std::string("WeMM invalid dimensions=") + literal + " is rejected with HTTP 400 naming dimensions");
  }
  check(backend.calls == calls_before, "all invalid WeMM dimensions are rejected before calling the backend");
  // A bf16_prefix backend returning the wrong width is a server error.
  backend.values.assign(1024, 0.03125f);
  const auto wrong_width = post(R"({"input":"hello world","dimensions":64})", &backend);
  check(wrong_width.status == 500 && contains(wrong_width.body, "expected 64"),
        "bf16_prefix backend returning 1024 values for dimensions=64 is rejected with 500 expected 64");
  backend.values.assign(1024, 0.03125f);
  backend.bf16_prefix_pooled = false;
  backend.metadata_.default_dimensions = 768;
  backend.metadata_.mrl_dimensions = {128, 256, 512, 768};
  backend.metadata_.normalization = "l2";
  const auto wrong = post(R"({"input":"hello world"})", &backend);
  check(wrong.status == 500 && contains(wrong.body, "expected 768"),
        "768-dimension l2 response is checked against the metadata default width");
  backend.metadata_.default_dimensions = 1024;
  backend.metadata_.mrl_dimensions = {64, 128, 256, 512, 1024};
  backend.metadata_.normalization = "bf16_prefix";
  backend.bf16_prefix_pooled = true;
  backend.values.assign(1024, 0.03125f);
  backend.kind = ghostane::EmbedResultKind::kRejected;
  backend.error_message = "input is too long: 85 tokens exceeds the 64-token short-text bucket";
  const auto overlong = post(R"({"input":"long"})", &backend);
  check(overlong.status == 400 && contains(overlong.body, "too long") && contains(overlong.body, "64"),
        "WeMM backend overlong rejection maps to HTTP 400 with real token count and bucket");
}


void test_t07_observed_bucket_and_truncation_fields() {
  std::printf("\n[T07: observed function/bucket/truncation fields in embedding response]\n");
  FakeBackend backend;
  backend.token_count = 128;
  backend.original_token_count = 129;
  backend.truncated = true;
  backend.function_name = "embed_128";
  backend.bucket_tokens = 128;
  const auto response = post(R"({"input":"long text"})", &backend);
  check(response.status == 200, "truncated Gemma backend response returns 200");
  std::string error;
  const auto root = ghostane::json::parse(response.body, &error);
  check(root.has_value(), "truncation response is strict JSON: " + error);
  if (!root.has_value()) return;
  const auto *usage = root->find("usage");
  check(usage && usage->find("prompt_tokens") && usage->find("prompt_tokens")->integer == 128 &&
            usage->find("total_tokens")->integer == 128,
        "usage.prompt_tokens/total_tokens report the actual evaluated (truncated) token count 128");
  check(root->find("function") && root->find("function")->string == "embed_128" &&
            root->find("bucket_tokens") && root->find("bucket_tokens")->integer == 128,
        "response records the actually executed function and bucket");
  check(root->find("truncated") && root->find("truncated")->type == ghostane::json::Value::Type::Boolean &&
            root->find("truncated")->boolean,
        "response explicitly marks truncated=true");
  check(root->find("original_tokens") && root->find("original_tokens")->integer == 129,
        "response records original_tokens=129 alongside evaluated usage=128");
  FakeBackend wemm_bucket;
  wemm_bucket.name = "wemm-embedding-omni-0.9b";
  wemm_bucket.metadata_.model = "wemm-embedding-omni-0.9b";
  wemm_bucket.metadata_.default_dimensions = 1024;
  wemm_bucket.metadata_.normalization = "bf16_prefix";
  wemm_bucket.metadata_.mrl_dimensions = {};
  wemm_bucket.values.assign(1024, 0.03125f);
  const auto wemm_bucket_resp = post(R"({"input":"hello world"})", &wemm_bucket);
  check(wemm_bucket_resp.status == 200 && !contains(wemm_bucket_resp.body, "\"function\""),
        "backends that do not report a selected bucket omit the Gemma bucket fields");
}

void test_t24_wemm_long_context_response_fields() {
  std::printf("\n[T24: WeMM long-context limit and truncation fields in /v1/embeddings]\n");
  FakeBackend backend;
  backend.name = "wemm-embedding-omni-0.9b";
  backend.metadata_.model = "wemm-embedding-omni-0.9b";
  backend.metadata_.default_dimensions = 1024;
  backend.metadata_.mrl_dimensions = {64, 128, 256, 512, 1024};
  backend.metadata_.normalization = "bf16_prefix";
  backend.metadata_.context_length = 2048;
  backend.metadata_.max_context_length = 32768;
  backend.metadata_.allow_truncate = false;
  backend.metadata_.function_name = "wemm_ane_24l_64";
  backend.metadata_.bucket_tokens = 64;
  backend.values.assign(1024, 0.03125f);
  backend.token_count = 65;
  backend.wemm_text_execution = true;
  std::string error;
  {
    const auto within = post(R"({"input":"long but inside"})", &backend);
    check(within.status == 200, "WeMM long-context within-limit response is 200");
    const auto root = ghostane::json::parse(within.body, &error);
    check(root.has_value(), "WeMM long-context response is strict JSON: " + error);
    if (root.has_value()) {
      check(root->find("context_length") && root->find("context_length")->integer == 2048 &&
                root->find("max_context_length") && root->find("max_context_length")->integer == 32768 &&
                root->find("allow_truncate") && root->find("allow_truncate")->type == ghostane::json::Value::Type::Boolean &&
                !root->find("allow_truncate")->boolean &&
                root->find("truncation_policy") && root->find("truncation_policy")->string == "reject-overlong",
            "response exposes effective context 2048, model max 32768 and reject-overlong policy");
      check(root->find("truncated") && !root->find("truncated")->boolean &&
                root->find("original_tokens") && root->find("original_tokens")->integer == 65 &&
                root->find("function") && root->find("function")->string == "wemm_ane_24l_64" &&
                root->find("bucket_tokens") && root->find("bucket_tokens")->integer == 64 &&
                root->find("usage")->find("prompt_tokens")->integer == 65,
            "within-limit response marks truncated=false, original/evaluated tokens 65 and 64-token chunks");
      const auto *data = root->find("data");
      const auto *item = data && data->type == ghostane::json::Value::Type::Array && data->array.size() == 1
                             ? &data->array[0] : nullptr;
      check(item && item->find("truncated") && !item->find("truncated")->boolean &&
                item->find("original_tokens") && item->find("original_tokens")->integer == 65 &&
                item->find("evaluated_tokens") && item->find("evaluated_tokens")->integer == 65 &&
                item->find("chunks") && item->find("chunks")->integer == 2,
            "single response data[0] exposes evaluated_tokens=65 and chunks=2");
    }
  }
  backend.metadata_.allow_truncate = true;
  backend.token_count = 8192;
  backend.truncate_text = "overlong";
  backend.truncate_limit = 2048;
  {
    const auto truncated = post(R"({"input":"overlong"})", &backend);
    check(truncated.status == 200, "WeMM explicit truncation response is 200");
    const auto root = ghostane::json::parse(truncated.body, &error);
    if (root.has_value()) {
      check(root->find("truncated") && root->find("truncated")->boolean &&
                root->find("original_tokens") && root->find("original_tokens")->integer == 8192 &&
                root->find("usage")->find("prompt_tokens")->integer == 2048 &&
                root->find("usage")->find("total_tokens")->integer == 2048 &&
                root->find("allow_truncate") && root->find("allow_truncate")->boolean &&
                root->find("truncation_policy") &&
                root->find("truncation_policy")->string == "explicit-truncate-to-context-limit",
            "truncated response reports original 8192, evaluated usage 2048 and explicit-truncate policy");
      const auto *data = root->find("data");
      const auto *item = data && data->type == ghostane::json::Value::Type::Array && data->array.size() == 1
                             ? &data->array[0] : nullptr;
      check(item && item->find("truncated") && item->find("truncated")->boolean &&
                item->find("original_tokens") && item->find("original_tokens")->integer == 8192 &&
                item->find("evaluated_tokens") && item->find("evaluated_tokens")->integer == 2048 &&
                item->find("chunks") && item->find("chunks")->integer == 32,
            "truncated data[0] exposes original_tokens=8192, evaluated_tokens=2048 and chunks=32");
    }
  }
  // Batch: per-item truncation state is independent, not one aggregate flag.
  backend.bf16_prefix_pooled = true;
  backend.vary_by_text = true;
  backend.truncate_text = "long item";
  backend.truncate_limit = 300;
  {
    const auto batch = post(R"({"input":["short","long item"]})", &backend);
    check(batch.status == 200, "WeMM mixed truncation batch is 200");
    const auto root = ghostane::json::parse(batch.body, &error);
    const auto *data = root ? root->find("data") : nullptr;
    const bool shape = data && data->type == ghostane::json::Value::Type::Array && data->array.size() == 2;
    check(shape, "WeMM batch response has two ordered data items");
    if (shape) {
      const auto &first = data->array[0];
      const auto &second = data->array[1];
      check(first.find("truncated") && !first.find("truncated")->boolean &&
                first.find("original_tokens")->integer == 6 && first.find("evaluated_tokens")->integer == 6 &&
                first.find("chunks")->integer == 1,
            "batch data[0] is untouched: truncated=false, original/evaluated 6, chunks=1");
      check(second.find("truncated") && second.find("truncated")->boolean &&
                second.find("original_tokens")->integer == 10 && second.find("evaluated_tokens")->integer == 300 &&
                second.find("chunks")->integer == 5,
            "batch data[1] is truncated: original 10 (fake byte-count), evaluated 300, chunks=5");
      check(root->find("usage")->find("prompt_tokens")->integer == 306 &&
                root->find("context_length")->integer == 2048 &&
                root->find("max_context_length")->integer == 32768 &&
                root->find("allow_truncate")->boolean,
            "batch usage sums evaluated tokens only (306) and carries context limit/policy");
    }
  }
  // One-element batch stays byte-identical to the single-string request.
  backend.vary_by_text = false;
  backend.token_count = 65;
  backend.truncate_text.clear();
  const auto single = post(R"({"input":"same sample"})", &backend);
  const auto one = post(R"({"input":["same sample"]})", &backend);
  check(single.status == 200 && one.status == 200 && single.body == one.body,
        "WeMM one-element batch response is byte-identical to the single-string response with T24 fields");
}

void test_native_pooling_overrides() {
  std::printf("\n[native pooling constraints at HTTP]\n");
  FakeBackend backend;
  const auto baseline = post(R"({"input":"hello world","encoding_format":"float"})", &backend);
  check(baseline.status == 200 && backend.calls == 1,
        "Gemma baseline request without pooling succeeds exactly once");
  {
    const auto response = post(R"({"input":"hello world","encoding_format":"float","pooling":"mean"})", &backend);
    check(response.status == 200 && response.body == baseline.body && backend.calls == 2,
          "Gemma explicit pooling=mean matches omitted pooling: HTTP 200 body byte-identical to baseline");
    std::string error;
    const auto root = ghostane::json::parse(response.body, &error);
    const auto *data = root ? root->find("data") : nullptr;
    check(root.has_value() && root->find("pooling") == nullptr && data &&
              data->type == ghostane::json::Value::Type::Array && data->array.size() == 1 &&
              data->array[0].find("index") && data->array[0].find("index")->integer == 0,
          "matching pooling keeps exactly one vector for the one input (data[0].index=0)");
  }
  const int calls_before_rejections = backend.calls;
  struct PoolingCase {
    const char *json;
    const char *label;
  };
  const std::vector<PoolingCase> bad_strings = {
      {R"("last")", "last"}, {R"("cls")", "cls"}, {R"("none")", "none"}, {R"("rank")", "rank"},
      {R"("bogus")", "bogus"}, {R"("MEAN")", "MEAN"}, {R"("")", "empty string"}};
  for (const auto &c : bad_strings) {
    const std::string body = std::string(R"({"input":"hello world","pooling":)") + c.json + "}";
    const auto response = post(body, &backend);
    const bool names_value = std::string(c.label) == "empty string" || contains(response.body, c.label);
    check(response.status == 400 && contains(response.body, "pooling") &&
              contains(response.body, "native") && contains(response.body, "'mean'") &&
              contains(response.body, "rejected") && names_value && contains(response.body, R"("error")"),
          std::string("Gemma pooling=") + c.label + " is rejected with HTTP 400 naming native mean pooling");
  }
  for (const char *json_value : {"null", "1", "true", "false", "[]", "{}"}) {
    const std::string body = std::string(R"({"input":"hello world","pooling":)") + json_value + "}";
    const auto response = post(body, &backend);
    check(response.status == 400 && contains(response.body, "'pooling' must be a string"),
          std::string("non-string pooling value ") + json_value + " is rejected with HTTP 400");
  }
  check(backend.calls == calls_before_rejections,
        "all rejected pooling overrides are refused before reaching the backend");
  const auto recovered = post(R"({"input":"hello world","encoding_format":"float"})", &backend);
  check(recovered.status == 200 && recovered.body == baseline.body && backend.calls == calls_before_rejections + 1,
        "valid request recovers exactly after pooling rejections");
  FakeBackend wemm;
  wemm.name = "wemm-embedding-omni-0.9b";
  wemm.metadata_.model = "wemm-embedding-omni-0.9b";
  wemm.metadata_.default_dimensions = 1024;
  wemm.metadata_.mrl_dimensions = {};
  wemm.metadata_.normalization = "bf16_prefix";
  wemm.metadata_.pooling = "last";
  wemm.metadata_.pooling_normalization = "bf16_prefix";
  wemm.metadata_.pooling_marker = "<embedding>";
  wemm.metadata_.pooling_marker_token_id = 248077;
  wemm.values.assign(1024, 0.03125f);
  wemm.token_count = 7;
  const auto wemm_baseline = post(R"({"input":"hello world"})", &wemm);
  check(wemm_baseline.status == 200 && wemm.calls == 1, "WeMM baseline request without pooling succeeds");
  {
    const auto response = post(R"({"input":"hello world","pooling":"last"})", &wemm);
    check(response.status == 200 && response.body == wemm_baseline.body && wemm.calls == 2,
          "WeMM explicit pooling=last matches omitted pooling: HTTP 200 body byte-identical to baseline");
    std::string error;
    const auto root = ghostane::json::parse(response.body, &error);
    const auto *data = root ? root->find("data") : nullptr;
    check(root.has_value() && data && data->type == ghostane::json::Value::Type::Array &&
              data->array.size() == 1 && data->array[0].find("embedding") &&
              data->array[0].find("embedding")->array.size() == 1024,
          "WeMM matching pooling still returns exactly one 1024-d vector for one input");
  }
  for (const char *value : {"mean", "cls", "none", "rank", "bogus"}) {
    const std::string body = std::string(R"({"input":"hello world","pooling":")") + value + R"("})";
    const auto response = post(body, &wemm);
    check(response.status == 400 && contains(response.body, "pooling") &&
              contains(response.body, value) && contains(response.body, "native") &&
              contains(response.body, "'last'") && contains(response.body, "<embedding>") &&
              contains(response.body, "248077"),
          std::string("WeMM pooling=") + value + " is rejected with HTTP 400 naming native last over <embedding>");
  }
  check(wemm.calls == 2, "rejected WeMM pooling overrides never reach the backend");
  const auto wemm_recovered = post(R"({"input":"hello world"})", &wemm);
  check(wemm_recovered.status == 200 && wemm_recovered.body == wemm_baseline.body && wemm.calls == 3,
        "WeMM valid request recovers exactly after pooling rejections");
}

void test_text_batch_order_and_usage() {
  std::printf("\n[text batch: order, index and summed usage]\n");
  FakeBackend backend;
  backend.vary_by_text = true;
  auto single = [&](const std::string &text) {
    const auto response = post("{\"input\":" + ghostane::json::quote(text) + "}", &backend);
    std::string error;
    const auto root = response.status == 200 ? ghostane::json::parse(response.body, &error) : std::nullopt;
    const auto *entry = root ? data0(*root) : nullptr;
    const auto *embedding = entry ? entry->find("embedding") : nullptr;
    return embedding ? embedding->array : std::vector<ghostane::json::Value>{};
  };
  const auto alpha_single = single("alpha");
  const auto beta_single = single("beta");
  backend.seen_texts.clear();
  const auto response = post(R"({"input":["alpha","beta"]})", &backend);
  check(response.status == 200, "string array input returns HTTP 200");
  check(backend.seen_texts == std::vector<std::string>({"alpha", "beta"}),
        "backend evaluates every batch element once in input order");
  std::string error;
  const auto root = ghostane::json::parse(response.body, &error);
  check(root.has_value(), "batch response is strict JSON: " + error);
  if (!root.has_value()) return;
  const auto *data = root->find("data");
  const auto *usage = root->find("usage");
  const auto *prompt = usage ? usage->find("prompt_tokens") : nullptr;
  const auto *total = usage ? usage->find("total_tokens") : nullptr;
  check(data && data->type == ghostane::json::Value::Type::Array && data->array.size() == 2,
        "batch response has one data entry per input string");
  check(prompt && prompt->number_is_integer && prompt->integer == 11 && total && total->number_is_integer &&
            total->integer == 11,
        "batch usage sums the evaluated tokens of every element (6 + 5 = 11)");
  if (!data || data->array.size() != 2) return;
  for (std::size_t i = 0; i < data->array.size(); ++i) {
    const auto &entry = data->array[i];
    check(integer_is(entry.find("index"), static_cast<int64_t>(i)), "data[" + std::to_string(i) + "].index is " + std::to_string(i));
    check(string_is(entry.find("object"), "embedding"), "data[" + std::to_string(i) + "].object is embedding");
  }
  const auto *first = data->array[0].find("embedding");
  const auto *second = data->array[1].find("embedding");
  bool first_matches = first && first->array.size() == 768;
  bool second_matches = second && second->array.size() == 768;
  bool distinct = first && second && first->array.size() == 768 && second->array.size() == 768;
  bool identical = false;
  for (std::size_t i = 0; i < 768; ++i) {
    if (first_matches && first->array[i].number != alpha_single[i].number) first_matches = false;
    if (second_matches && second->array[i].number != beta_single[i].number) second_matches = false;
    if (distinct && first->array[i].number != second->array[i].number) identical = false;
  }
  distinct = distinct && !identical;
  check(first_matches, "batch data[0] equals the single-request embedding for alpha");
  check(second_matches, "batch data[1] equals the single-request embedding for beta");
  check(distinct, "different batch elements produce distinct vectors");
}

void test_text_batch_validation_and_recovery() {
  std::printf("\n[text batch: whole-request rejection and recovery]\n");
  FakeBackend backend;
  backend.vary_by_text = true;
  const auto baseline = post(R"({"input":["alpha","beta"]})", &backend);
  check(baseline.status == 200, "valid two-element batch establishes baseline");
  backend.seen_texts.clear();

  auto rejected = [&](const std::string &body, const std::string &needle) {
    const auto response = post(body, &backend);
    std::string error;
    const auto root = ghostane::json::parse(response.body, &error);
    const auto *error_field = root ? root->find("error") : nullptr;
    const bool ok = response.status == 400 && root.has_value() && error_field &&
                    error_field->type == ghostane::json::Value::Type::String && contains(error_field->string, needle);
    check(ok, "batch request '" + needle + "' diagnostic: " + response.body.substr(0, 180));
    return response;
  };
  rejected(R"({"input":[]})", "empty");
  rejected(R"({"input":["alpha",42]})", "index 1");
  rejected(R"({"input":["alpha",null]})", "index 1");
  rejected(R"({"input":["alpha",true]})", "index 1");
  rejected(R"({"input":[42]})", "input");
  check(backend.seen_texts.empty(), "empty and malformed batches are rejected before any backend evaluation");

  backend.reject_on_text = "too long beta";
  backend.reject_on_error = "input is too long: 77 tokens exceeds the 64-token short bucket supported by this build";
  backend.seen_texts.clear();
  const auto overlong = rejected(R"({"input":["alpha","too long beta","gamma"]})", "index 1");
  check(contains(overlong.body, "too long") && contains(overlong.body, "77") && contains(overlong.body, "64"),
        "overlong batch element keeps the real token count and bucket limit in the error");
  const bool no_data = !overlong.body.empty() && overlong.body.find("\"data\"") == std::string::npos;
  check(no_data, "overlong batch element returns an error only, never partial data");
  check(backend.seen_texts == std::vector<std::string>({"alpha", "too long beta"}),
        "evaluation stops at the first rejected batch element");

  backend.reject_on_text.clear();
  backend.kind = ghostane::EmbedResultKind::kInternalError;
  backend.error_message = "inference failed";
  const auto internal = post(R"({"input":["alpha","beta"]})", &backend);
  check(internal.status == 500 && contains(internal.body, "index 0") && contains(internal.body, "inference failed"),
        "batch backend internal failure keeps HTTP 500 and identifies the failing index");
  backend.kind = ghostane::EmbedResultKind::kOk;
  backend.seen_texts.clear();
  const auto recovered = post(R"({"input":["alpha","beta"]})", &backend);
  check(recovered.status == 200 && recovered.body == baseline.body,
        "valid batch recovers byte-identically after rejected and failed batches");
  check(backend.seen_texts == std::vector<std::string>({"alpha", "beta"}),
        "backend receives both samples again after recovery");
}

void test_text_batch_duplicates_isolation_and_options() {
  std::printf("\n[text batch: duplicates, mixed lengths, isolation and options]\n");
  FakeBackend backend;
  backend.vary_by_text = true;
  auto embed_single = [&](const std::string &text, int dimensions) {
    const std::string body = "{\"input\":" + ghostane::json::quote(text) +
                             ",\"dimensions\":" + std::to_string(dimensions) + "}";
    const auto response = post(body, &backend);
    std::string error;
    const auto root = response.status == 200 ? ghostane::json::parse(response.body, &error) : std::nullopt;
    const auto *entry = root ? data0(*root) : nullptr;
    const auto *embedding = entry ? entry->find("embedding") : nullptr;
    return embedding ? embedding->array : std::vector<ghostane::json::Value>{};
  };
  auto vectors_equal = [](const std::vector<ghostane::json::Value> &a, const std::vector<ghostane::json::Value> &b) {
    if (a.empty() || a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
      if (a[i].type != ghostane::json::Value::Type::Number || b[i].type != ghostane::json::Value::Type::Number ||
          a[i].number != b[i].number) {
        return false;
      }
    }
    return true;
  };
  const std::string repeated = "alpha";
  const std::string other = "beta";
  const std::string longest = "gamma long";
  const auto alpha128 = embed_single(repeated, 128);
  const auto beta128 = embed_single(other, 128);
  const auto longest128 = embed_single(longest, 128);
  check(alpha128.size() == 128 && beta128.size() == 128 && longest128.size() == 128,
        "single-request 128-dimension baselines exist for three different lengths");

  backend.seen_texts.clear();
  const auto batch = post("{\"input\":[\"alpha\",\"beta\",\"alpha\",\"gamma long\"],"
                          "\"dimensions\":128,\"model\":\"embeddinggemma-2\",\"encoding_format\":\"float\","
                          "\"input_type\":\"raw\"}", &backend);
  std::string error;
  const auto root = ghostane::json::parse(batch.body, &error);
  check(batch.status == 200 && root.has_value(), "mixed-length batch with request options returns 200 strict JSON");
  if (!root.has_value()) return;
  const auto *data = root->find("data");
  check(data && data->type == ghostane::json::Value::Type::Array && data->array.size() == 4,
        "duplicate inputs produce four data entries");
  if (!data || data->array.size() != 4) return;
  auto batch_vector = [&](std::size_t i) {
    const auto *embedding = data->array[i].find("embedding");
    return embedding ? embedding->array : std::vector<ghostane::json::Value>{};
  };
  const auto first = batch_vector(0);
  const auto second = batch_vector(1);
  const auto duplicate = batch_vector(2);
  const auto third = batch_vector(3);
  check(integer_is(data->array[0].find("index"), 0) && integer_is(data->array[1].find("index"), 1) &&
            integer_is(data->array[2].find("index"), 2) && integer_is(data->array[3].find("index"), 3),
        "batch data indices are 0, 1, 2, 3 in input order");
  check(vectors_equal(first, alpha128) && vectors_equal(second, beta128) && vectors_equal(third, longest128),
        "every batch vector matches its same-length single-request 128-dimension vector");
  check(vectors_equal(first, duplicate), "duplicate batch inputs at indices 0 and 2 return identical vectors");
  check(vectors_equal(first, alpha128) && !vectors_equal(second, alpha128),
        "distinct inputs in the same batch keep distinct vectors");
  const auto *usage = root->find("usage");
  check(usage && integer_is(usage->find("prompt_tokens"), 28) && integer_is(usage->find("total_tokens"), 28),
        "usage sums all four evaluations (6 + 5 + 6 + 11 = 28)");
  check(string_is(root->find("model"), "embeddinggemma-2") && string_is(root->find("normalization"), "l2") &&
            integer_is(root->find("dimensions"), 128) && string_is(root->find("index_signature"), expected_signature(128)),
        "batch response echoes model, dimensions, normalization and signature");
  bool all_unit = true;
  for (const auto *vector : {&first, &second, &duplicate, &third}) {
    double norm_squared = 0.0;
    for (const auto &value : *vector) {
      if (value.type != ghostane::json::Value::Type::Number || !std::isfinite(value.number)) all_unit = false;
      else norm_squared += value.number * value.number;
    }
    if ((*vector).size() != 128 || std::fabs(std::sqrt(norm_squared) - 1.0) > 1e-6) all_unit = false;
  }
  check(all_unit, "every batch vector has 128 finite values with unit L2 norm");

  // Replacing or reordering the other samples must not change a target vector.
  const auto with_beta = post(R"({"input":["alpha","beta"],"dimensions":128})", &backend);
  const auto with_long = post(R"({"input":["gamma long","alpha"],"dimensions":128})", &backend);
  const auto at_end = post(R"({"input":["beta","gamma long","alpha"],"dimensions":128})", &backend);
  auto first_vector = [&](const ghostane::HttpResponse &response) {
    std::string parse_error;
    const auto parsed = ghostane::json::parse(response.body, &parse_error);
    const auto *entry = parsed ? data0(*parsed) : nullptr;
    const auto *embedding = entry ? entry->find("embedding") : nullptr;
    return embedding ? embedding->array : std::vector<ghostane::json::Value>{};
  };
  auto last_vector = [&](const ghostane::HttpResponse &response) {
    std::string parse_error;
    const auto parsed = ghostane::json::parse(response.body, &parse_error);
    const auto *entries = parsed ? parsed->find("data") : nullptr;
    const auto *embedding = entries && !entries->array.empty() ? entries->array.back().find("embedding") : nullptr;
    return embedding ? embedding->array : std::vector<ghostane::json::Value>{};
  };
  check(with_beta.status == 200 && with_long.status == 200 && at_end.status == 200,
        "companion-replacement and reordered batches succeed");
  check(vectors_equal(first_vector(with_beta), alpha128) && vectors_equal(first_vector(with_long), alpha128),
        "alpha remains identical when its companion is replaced or when it moves to a later index");
  check(vectors_equal(last_vector(at_end), alpha128), "alpha remains identical as the last item of another batch");

  backend.seen_texts.clear();
  const auto invalid_dims = post(R"({"input":["alpha","beta"],"dimensions":384})", &backend);
  const auto invalid_type = post(R"({"input":["alpha"],"input_type":"unknown"})", &backend);
  const auto invalid_format = post(R"({"input":["alpha"],"encoding_format":"base64"})", &backend);
  check(invalid_dims.status == 400 && contains(invalid_dims.body, "dimensions") &&
            invalid_type.status == 400 && contains(invalid_type.body, "raw") &&
            invalid_format.status == 400 && contains(invalid_format.body, "only 'float'"),
        "invalid dimensions, input_type and encoding_format reject batches before evaluation");
  check(backend.seen_texts.empty(), "rejected batch options never reach the backend");

  const auto unspecified = post(R"({"input":["alpha"]})", &backend);
  const auto single = post(R"({"input":"alpha"})", &backend);
  check(unspecified.status == 200 && single.status == 200 && unspecified.body == single.body,
        "a one-element string array produces the same response as the equivalent single string");

  const int calls_before_nonfinite = backend.calls;
  backend.vary_by_text = false;
  backend.values[10] = std::nanf("");
  backend.kind = ghostane::EmbedResultKind::kOk;
  const auto nonfinite = post(R"({"input":["alpha","beta","gamma"]})", &backend);
  check(nonfinite.status == 500 && contains(nonfinite.body, "index 0") &&
            contains(nonfinite.body, "non-finite") && backend.calls == calls_before_nonfinite + 3,
        "a non-finite vector in a batch rejects the whole response at its index");

  FakeBackend single_backend;
  single_backend.supports_batch = false;
  const auto unsupported = post(R"({"input":["alpha","beta"]})", &single_backend);
  const auto unsupported_empty = post(R"({"input":[]})", &single_backend);
  check(unsupported.status == 400 && contains(unsupported.body, "single string") &&
            unsupported_empty.status == 400 && contains(unsupported_empty.body, "single string") &&
            single_backend.calls == 0,
        "backends without batch capability reject string arrays and empty arrays without evaluation");
}

void test_wemm_bf16_prefix_batch_isolation_and_options() {
  std::printf("\n[WeMM bf16_prefix batch: MRL dimensions, duplicates, neighbours and whole-batch rejection]\n");
  FakeBackend backend;
  backend.name = "wemm-embedding-omni-0.9b";
  backend.metadata_.model = "wemm-embedding-omni-0.9b";
  backend.metadata_.default_dimensions = 1024;
  backend.metadata_.mrl_dimensions = {64, 128, 256, 512, 1024};
  backend.metadata_.normalization = "bf16_prefix";
  backend.bf16_prefix_pooled = true;
  backend.supports_task_routing = false;
  backend.vary_by_text = true;
  auto vectors_equal = [](const std::vector<ghostane::json::Value> &a, const std::vector<ghostane::json::Value> &b) {
    if (a.empty() || a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
      if (a[i].type != ghostane::json::Value::Type::Number || b[i].type != ghostane::json::Value::Type::Number ||
          a[i].number != b[i].number) {
        return false;
      }
    }
    return true;
  };
  auto embed_single = [&](const std::string &text, int dimensions) {
    const std::string body = "{\"input\":" + ghostane::json::quote(text) +
                             ",\"dimensions\":" + std::to_string(dimensions) + "}";
    const auto response = post(body, &backend);
    std::string error;
    const auto root = response.status == 200 ? ghostane::json::parse(response.body, &error) : std::nullopt;
    const auto *entry = root ? data0(*root) : nullptr;
    const auto *embedding = entry ? entry->find("embedding") : nullptr;
    return embedding ? embedding->array : std::vector<ghostane::json::Value>{};
  };
  auto batch_body = [](const std::vector<std::string> &texts, int dimensions, bool include_dimensions) {
    std::string body = "{\"input\":[";
    for (std::size_t i = 0; i < texts.size(); ++i) {
      if (i != 0) body += ',';
      body += ghostane::json::quote(texts[i]);
    }
    body += ']';
    if (include_dimensions) body += ",\"dimensions\":" + std::to_string(dimensions);
    body += '}';
    return body;
  };
  for (const int dim : {64, 128, 256, 512, 1024}) {
    const std::string label = "WeMM bf16_prefix batch dimensions=" + std::to_string(dim);
    const std::vector<std::string> texts = {"alpha", "较长的中文输入", "alpha", "gamma long"};
    const auto alpha = embed_single("alpha", dim);
    const auto other = embed_single("较长的中文输入", dim);
    const auto longest = embed_single("gamma long", dim);
    check(alpha.size() == static_cast<std::size_t>(dim) && other.size() == static_cast<std::size_t>(dim) &&
              longest.size() == static_cast<std::size_t>(dim),
          label + ": single-request baselines have the pooled width");
    const auto response = post(batch_body(texts, dim, true), &backend);
    std::string error;
    const auto root = ghostane::json::parse(response.body, &error);
    check(response.status == 200 && root.has_value(), label + ": HTTP 200 strict JSON");
    if (!root.has_value()) continue;
    const auto *data = root->find("data");
    check(data && data->type == ghostane::json::Value::Type::Array && data->array.size() == texts.size(),
          label + ": one data entry per input string");
    if (!data || data->type != ghostane::json::Value::Type::Array || data->array.size() != texts.size()) continue;
    const std::vector<std::vector<ghostane::json::Value>> singles = {alpha, other, alpha, longest};
    bool indices = true, matches = true, finite = true, entry_shape = true;
    for (std::size_t i = 0; i < data->array.size(); ++i) {
      const auto &entry = data->array[i];
      if (!integer_is(entry.find("index"), static_cast<int64_t>(i))) indices = false;
      if (!string_is(entry.find("object"), "embedding")) entry_shape = false;
      const auto *embedding = entry.find("embedding");
      if (!embedding || embedding->type != ghostane::json::Value::Type::Array ||
          embedding->array.size() != static_cast<std::size_t>(dim)) {
        entry_shape = false;
        matches = false;
        finite = false;
        continue;
      }
      if (!all_finite(embedding)) finite = false;
      if (!vectors_equal(embedding->array, singles[i])) matches = false;
    }
    check(indices, label + ": data[i].index equals input position i");
    check(entry_shape, label + ": every entry is an embedding vector of exactly d finite-width values");
    check(matches, label + ": every batch vector equals its same-dimension single-request vector");
    check(finite, label + ": every value is finite");
    check(vectors_equal(data->array[0].find("embedding")->array, data->array[2].find("embedding")->array),
          label + ": duplicate inputs at indices 0 and 2 return identical vectors");
    const int64_t expected_tokens = static_cast<int64_t>(1 + texts[0].size()) +
                                    static_cast<int64_t>(1 + texts[1].size()) +
                                    static_cast<int64_t>(1 + texts[2].size()) +
                                    static_cast<int64_t>(1 + texts[3].size());
    const auto *usage = root->find("usage");
    check(usage && integer_is(usage->find("prompt_tokens"), expected_tokens) &&
              integer_is(usage->find("total_tokens"), expected_tokens),
          label + ": usage sums every element's real evaluated token count");
    check(integer_is(root->find("dimensions"), dim) && string_is(root->find("normalization"), "bf16_prefix") &&
              string_is(root->find("model"), "wemm-embedding-omni-0.9b") &&
              string_is(root->find("index_signature"), ghostane::compute_index_signature(backend.metadata_, dim)),
          label + ": response echoes model, dimensions, bf16_prefix and dimension signature");
  }

  const auto explicit_1024 = post(batch_body({"alpha", "beta"}, 1024, true), &backend);
  const auto omitted = post(batch_body({"alpha", "beta"}, 1024, false), &backend);
  check(explicit_1024.status == 200 && omitted.status == 200 && explicit_1024.body == omitted.body,
        "WeMM batch with omitted dimensions equals explicit dimensions=1024 byte-for-byte");

  const auto alpha64 = embed_single("alpha", 64);
  const auto beta64 = embed_single("beta", 64);
  const auto long64 = embed_single("gamma long", 64);
  struct NeighbourCase {
    std::vector<std::string> texts;
    std::size_t alpha_index;
  };
  const std::vector<NeighbourCase> neighbours = {
      {{"alpha", "beta"}, 0},
      {{"beta", "alpha"}, 1},
      {{"gamma long", "alpha", "beta"}, 1},
      {{"beta", "alpha", "gamma long"}, 1},
      {{"gamma long", "beta", "alpha"}, 2},
  };
  bool neighbours_equal = true;
  for (const NeighbourCase &nc : neighbours) {
    const auto response = post(batch_body(nc.texts, 64, true), &backend);
    std::string error;
    const auto root = response.status == 200 ? ghostane::json::parse(response.body, &error) : std::nullopt;
    const auto *data = root ? root->find("data") : nullptr;
    if (response.status != 200 || !root.has_value() || !data || data->array.size() != nc.texts.size() ||
        nc.alpha_index >= data->array.size()) {
      neighbours_equal = false;
      continue;
    }
    const auto *embedding = data->array[nc.alpha_index].find("embedding");
    if (!embedding || !vectors_equal(embedding->array, alpha64)) neighbours_equal = false;
    for (std::size_t i = 0; i < data->array.size(); ++i) {
      if (i == nc.alpha_index) continue;
      const auto *other_embedding = data->array[i].find("embedding");
      const auto &expected = nc.texts[i] == "beta" ? beta64 : long64;
      if (!other_embedding || !vectors_equal(other_embedding->array, expected)) neighbours_equal = false;
    }
  }
  check(neighbours_equal,
        "alpha is identical when duplicates, removed/replaced neighbours and reorders change its batch position");

  const std::string baseline_body = batch_body({"alpha", "beta", "gamma long"}, 64, true);
  const auto baseline = post(baseline_body, &backend);
  check(baseline.status == 200, "valid three-element bf16_prefix batch establishes a baseline");
  bool whole_batch_reject = true, recovery_ok = true;
  for (std::size_t index = 0; index < 3; ++index) {
    const std::vector<std::string> texts = {"alpha", "beta", "gamma long"};
    backend.reject_on_text = texts[index];
    backend.reject_on_error =
        "input is too long: 77 tokens exceeds the 64-token short-text bucket; long-context chunked serving is "
        "not implemented in this build (no silent truncation)";
    backend.seen_texts.clear();
    const auto rejected = post(baseline_body, &backend);
    std::string error;
    const auto root = ghostane::json::parse(rejected.body, &error);
    const auto *error_field = root ? root->find("error") : nullptr;
    const bool ok = rejected.status == 400 && root.has_value() && error_field &&
                    error_field->type == ghostane::json::Value::Type::String &&
                    contains(error_field->string, "batch element at index " + std::to_string(index)) &&
                    contains(error_field->string, "too long") && contains(error_field->string, "77") &&
                    contains(error_field->string, "64");
    if (!ok) whole_batch_reject = false;
    check(ok, "overlong item at index " + std::to_string(index) + " rejects the whole batch with HTTP 400 naming that index");
    check(rejected.body.find("\"data\"") == std::string::npos,
          "overlong item at index " + std::to_string(index) + " returns no partial data");
    const std::vector<std::string> expected_seen(texts.begin(), texts.begin() + static_cast<std::ptrdiff_t>(index + 1));
    check(backend.seen_texts == expected_seen,
          "evaluation stops at rejected batch index " + std::to_string(index));
    backend.reject_on_text.clear();
    backend.seen_texts.clear();
    const auto recovered = post(baseline_body, &backend);
    if (recovered.status != 200 || recovered.body != baseline.body || backend.seen_texts != texts) recovery_ok = false;
  }
  check(whole_batch_reject, "every overlong batch position (0, 1, 2) is rejected as a whole with its index");
  check(recovery_ok, "a valid bf16_prefix batch recovers byte-identically after every rejected batch");

  backend.seen_texts.clear();
  struct MalformedBatch { const char *body; const char *needle; };
  const std::vector<MalformedBatch> malformed = {
      {R"({"input":["alpha",42],"dimensions":64})", "string batch element at index 1"},
      {R"({"input":["alpha","beta",null],"dimensions":64})", "string batch element at index 2"},
      {R"({"input":["alpha",true],"dimensions":64})", "string batch element at index 1"},
  };
  for (const MalformedBatch &mb : malformed) {
    const auto rejected = post(mb.body, &backend);
    check(rejected.status == 400 && contains(rejected.body, mb.needle) &&
              rejected.body.find("\"data\"") == std::string::npos,
          std::string("malformed batch rejected with HTTP 400 mentioning '") + mb.needle + "' and no data");
  }
  const auto empty = post(R"({"input":[],"dimensions":64})", &backend);
  check(empty.status == 400 && contains(empty.body, "empty array") && backend.seen_texts.empty(),
        "empty array with dimensions is rejected before evaluation");
  check(backend.seen_texts.empty(), "non-string batch elements never reach the backend");

  backend.seen_texts.clear();
  const auto invalid_dims = post(R"({"input":["alpha","beta"],"dimensions":384})", &backend);
  check(invalid_dims.status == 400 && contains(invalid_dims.body, "dimensions") &&
            invalid_dims.body.find("\"data\"") == std::string::npos && backend.seen_texts.empty(),
        "invalid batch dimensions are rejected before evaluation with no data");
  const auto invalid_format = post(R"({"input":["alpha"],"encoding_format":"base64"})", &backend);
  check(invalid_format.status == 400 && contains(invalid_format.body, "only 'float'") && backend.seen_texts.empty(),
        "invalid batch encoding_format is rejected before evaluation");
  backend.seen_texts.clear();
  const auto invalid_type = post(R"({"input":["alpha","beta"],"input_type":"query","dimensions":64})", &backend);
  check(invalid_type.status == 400 && contains(invalid_type.body, "batch element at index 0") &&
            contains(invalid_type.body, "raw") && invalid_type.body.find("\"data\"") == std::string::npos &&
            backend.seen_texts.size() == 1 && backend.seen_texts[0] == "alpha",
        "non-raw input_type batch is rejected at index 0 without evaluating later elements or returning data");
  backend.seen_texts.clear();
  const auto prompt_name = post(R"({"input":["alpha","beta"],"prompt_name":"query","dimensions":64})", &backend);
  check(prompt_name.status == 400 && contains(prompt_name.body, "batch element at index 0") &&
            contains(prompt_name.body, "prompt_name") && prompt_name.body.find("\"data\"") == std::string::npos &&
            backend.seen_texts.size() == 1 && backend.seen_texts[0] == "alpha",
        "prompt_name batch is rejected at index 0 without evaluating later elements or returning data");
  backend.seen_texts.clear();
  const auto recovered = post(baseline_body, &backend);
  check(recovered.status == 200 && recovered.body == baseline.body &&
            backend.seen_texts == std::vector<std::string>({"alpha", "beta", "gamma long"}),
        "valid batch recovers byte-identically after malformed and option rejections");
}

void test_messages_single_group_and_exclusion() {
  std::printf("\n[ordered messages: single group and input exclusion]\n");
  FakeBackend backend;
  backend.vary_by_text = true;
  const auto raw_baseline = post(R"({"input":"hello world"})", &backend);
  check(raw_baseline.status == 200, "raw input baseline returns 200");

  backend.seen_texts.clear();
  const auto single = post(R"({"messages":[{"role":"user","content":"hello world"}]})", &backend);
  check(single.status == 200 && single.body == raw_baseline.body,
        "single message group with string content returns the exact baseline embedding response");
  check(backend.seen_texts == std::vector<std::string>({"hello world"}),
        "single message group is evaluated once with its ordered text");
  {
    std::string error;
    const auto root = ghostane::json::parse(single.body, &error);
    const auto *data = root ? root->find("data") : nullptr;
    const auto *usage = root ? root->find("usage") : nullptr;
    const auto *prompt = usage ? usage->find("prompt_tokens") : nullptr;
    check(root.has_value() && data && data->type == ghostane::json::Value::Type::Array && data->array.size() == 1 &&
              integer_is(data->array[0].find("index"), 0) &&
              string_is(data->array[0].find("object"), "embedding") &&
              prompt && prompt->number_is_integer && prompt->integer == 12,
          "single message group yields one data entry (index 0) and the joined text's evaluated token usage");
  }

  backend.seen_texts.clear();
  const auto parts = post(
      R"({"messages":[{"role":"user","content":[{"type":"text","text":"alpha"},{"type":"text","text":"beta"}]},{"role":"assistant","content":"gamma"}]})",
      &backend);
  check(parts.status == 200 && backend.seen_texts == std::vector<std::string>({"alpha beta gamma"}),
        "multiple messages and ordered content parts in one group join in order into a single sample");
  {
    std::string error;
    const auto root = ghostane::json::parse(parts.body, &error);
    const auto *data = root ? root->find("data") : nullptr;
    check(root.has_value() && data && data->type == ghostane::json::Value::Type::Array && data->array.size() == 1,
          "three text segments in one message group still produce exactly one vector, not three");
  }

  const int calls_before_mix = backend.calls;
  const auto mixed = post(R"({"input":"hello world","messages":[{"role":"user","content":"hello world"}]})", &backend);
  check(mixed.status == 400 && contains(mixed.body, "input") && contains(mixed.body, "messages") &&
            contains(mixed.body, "mutually exclusive") && !contains(mixed.body, "\"data\""),
        "input and messages in the same request are rejected with HTTP 400 naming both and no data");
  const auto neither = post(R"({"model":"embeddinggemma-2"})", &backend);
  check(neither.status == 400 && contains(neither.body, "input") && contains(neither.body, "messages"),
        "a request with neither input nor messages is rejected with HTTP 400 naming both");
  check(backend.calls == calls_before_mix, "mutually exclusive and missing-field requests never reach the backend");

  const auto recovered = post(R"({"messages":[{"role":"user","content":"hello world"}]})", &backend);
  check(recovered.status == 200 && recovered.body == single.body,
        "valid messages request recovers byte-identically after input/messages exclusion errors");
}

void test_messages_nested_batches_and_options() {
  std::printf("\n[ordered messages: nested batches, order, isolation and options]\n");
  FakeBackend backend;
  backend.vary_by_text = true;
  const std::string m_alpha = R"({"role":"user","content":"alpha"})";
  const std::string m_parts =
      R"({"role":"user","content":[{"type":"text","text":"beta"},{"type":"text","text":"gamma"}]})";
  const std::string m_two =
      R"({"role":"system","content":"delta"},{"role":"assistant","content":"epsilon"})";
  auto single_body = [](const std::string &messages, const std::string &extra = "") {
    return std::string("{\"messages\":[") + messages + "]" + extra + "}";
  };
  auto batch_body = [](const std::vector<std::string> &groups, const std::string &extra = "") {
    std::string body = "{\"messages\":[";
    for (std::size_t i = 0; i < groups.size(); ++i) {
      if (i != 0) body.push_back(',');
      body += "[" + groups[i] + "]";
    }
    return body + "]" + extra + "}";
  };

  const auto alpha_single = post(single_body(m_alpha), &backend);
  const auto parts_single = post(single_body(m_parts), &backend);
  const auto two_single = post(single_body(m_two), &backend);
  check(alpha_single.status == 200 && parts_single.status == 200 && two_single.status == 200,
        "single-group message requests for each baseline succeed");
  const auto alpha_vec = response_vector(alpha_single);
  const auto parts_vec = response_vector(parts_single);
  const auto two_vec = response_vector(two_single);
  check(alpha_vec.size() == 768 && parts_vec.size() == 768 && two_vec.size() == 768 && alpha_vec != parts_vec &&
            parts_vec != two_vec,
        "distinct message groups produce distinct 768-d vectors");

  backend.seen_texts.clear();
  const int calls_before_batch = backend.calls;
  const auto batch = post(batch_body({m_alpha, m_parts, m_two, m_alpha}), &backend);
  check(batch.status == 200, "nested message-group batch returns HTTP 200");
  check(backend.seen_texts == std::vector<std::string>({"alpha", "beta gamma", "delta epsilon", "alpha"}),
        "nested batch evaluates each group exactly once in input order with its joined ordered text");
  check(backend.calls == calls_before_batch + 4,
        "nested batch of four groups makes four backend sample evaluations (not one per message/segment)");
  {
    std::string error;
    const auto root = ghostane::json::parse(batch.body, &error);
    const auto *data = root ? root->find("data") : nullptr;
    const auto *usage = root ? root->find("usage") : nullptr;
    const auto *prompt = usage ? usage->find("prompt_tokens") : nullptr;
    const auto *total = usage ? usage->find("total_tokens") : nullptr;
    check(root.has_value() && data && data->type == ghostane::json::Value::Type::Array && data->array.size() == 4,
          "nested batch returns one data entry per message group");
    check(prompt && prompt->number_is_integer && prompt->integer == 37 && total && total->number_is_integer &&
              total->integer == 37,
          "nested batch usage sums the evaluated tokens of the joined texts (6 + 11 + 14 + 6 = 37)");
    if (data && data->array.size() == 4) {
      for (std::size_t i = 0; i < 4; ++i) {
        check(integer_is(data->array[i].find("index"), static_cast<int64_t>(i)) &&
                  string_is(data->array[i].find("object"), "embedding"),
              "messages data[" + std::to_string(i) + "].index is " + std::to_string(i) + " and object is embedding");
      }
      check(entry_vector(data->array[0]) == alpha_vec && entry_vector(data->array[1]) == parts_vec &&
                entry_vector(data->array[2]) == two_vec && entry_vector(data->array[3]) == alpha_vec,
            "every nested batch vector matches its own single-group request vector exactly in order");
    }
  }

  const auto one_nested = post(batch_body({m_alpha}), &backend);
  check(one_nested.status == 200 && one_nested.body == alpha_single.body,
        "a one-group nested batch produces the exact same response as the single-group request");

  const auto reordered = post(batch_body({m_two, m_alpha, m_parts}), &backend);
  check(reordered.status == 200, "reordered nested batch succeeds");
  {
    std::string error;
    const auto root = ghostane::json::parse(reordered.body, &error);
    const auto *data = root ? root->find("data") : nullptr;
    check(root.has_value() && data && data->array.size() == 3 && entry_vector(data->array[0]) == two_vec &&
              entry_vector(data->array[1]) == alpha_vec && entry_vector(data->array[2]) == parts_vec,
          "reordered batch maps each vector to its new index without changing target vectors");
  }
  const auto companions = post(batch_body({m_two, m_parts, m_alpha}), &backend);
  {
    std::string error;
    const auto root = ghostane::json::parse(companions.body, &error);
    const auto *data = root ? root->find("data") : nullptr;
    check(root.has_value() && data && data->array.size() == 3 && entry_vector(data->array[1]) == parts_vec,
          "moving or replacing companion groups leaves the target group vector identical to its single request");
  }

  const auto alpha_128 = post(single_body(m_alpha, R"(,"dimensions":128)"), &backend);
  const auto parts_128 = post(single_body(m_parts, R"(,"dimensions":128)"), &backend);
  const auto mrl_batch = post(batch_body({m_alpha, m_parts}, R"(,"dimensions":128)"), &backend);
  check(alpha_128.status == 200 && parts_128.status == 200 && mrl_batch.status == 200,
        "messages requests with dimensions=128 succeed");
  {
    std::string error;
    const auto root = ghostane::json::parse(mrl_batch.body, &error);
    const auto *data = root ? root->find("data") : nullptr;
    const auto *dims = root ? root->find("dimensions") : nullptr;
    const auto *signature = root ? root->find("index_signature") : nullptr;
    const auto *usage = root ? root->find("usage") : nullptr;
    const bool shape_ok = root.has_value() && data && data->array.size() == 2 &&
                          entry_vector(data->array[0]).size() == 128 &&
                          entry_vector(data->array[1]).size() == 128 &&
                          entry_vector(data->array[0]) == response_vector(alpha_128) &&
                          entry_vector(data->array[1]) == response_vector(parts_128);
    check(shape_ok && dims && dims->number_is_integer && dims->integer == 128 && signature &&
              signature->type == ghostane::json::Value::Type::String && signature->string == expected_signature(128) &&
              usage && usage->find("prompt_tokens") && usage->find("prompt_tokens")->integer == 17,
          "dimensions=128 gives 128-d vectors matching single-group 128-d requests, summed usage 17 and the 128 signature");
  }

  const auto query = post(single_body(m_parts, R"(,"input_type":"query")"), &backend);
  check(query.status == 200 && backend.last_text == "beta gamma" &&
            backend.last_input_type == ghostane::TextInputType::kQuery && backend.last_prompt_name.empty(),
        "top-level input_type=query routes the joined message text as one query sample");
  backend.seen_texts.clear();
  const auto document_batch =
      post(batch_body({m_alpha, m_two}, R"(,"input_type":"document")"), &backend);
  check(document_batch.status == 200 && backend.last_input_type == ghostane::TextInputType::kDocument &&
            backend.seen_texts == std::vector<std::string>({"alpha", "delta epsilon"}),
        "nested batch input_type=document applies document routing to every group in order");
  const auto prompt_name = post(single_body(m_alpha, R"(,"prompt_name":"STS")"), &backend);
  check(prompt_name.status == 200 && backend.last_prompt_name == "STS" &&
            backend.last_input_type == ghostane::TextInputType::kRaw,
        "top-level prompt_name applies to raw messages");
  const int calls_before_conflict = backend.calls;
  const auto conflict =
      post(single_body(m_alpha, R"(,"input_type":"query","prompt_name":"STS")"), &backend);
  check(conflict.status == 400 && contains(conflict.body, "prompt_name") && contains(conflict.body, "input_type") &&
            backend.calls == calls_before_conflict,
        "messages with conflicting input_type and prompt_name are rejected with 400 before backend evaluation");
  const auto bad_model = post(single_body(m_alpha, R"(,"model":"other-model")"), &backend);
  check(bad_model.status == 400 && contains(bad_model.body, "only serves") && backend.calls == calls_before_conflict,
        "messages request naming a different model is rejected before backend evaluation");

  FakeBackend single_only;
  single_only.supports_batch = false;
  single_only.vary_by_text = true;
  single_only.seen_texts.clear();
  const auto nested_single_only = post(batch_body({m_alpha, m_parts}), &single_only);
  check(nested_single_only.status == 200 &&
            single_only.seen_texts == std::vector<std::string>({"alpha", "beta gamma"}) && single_only.calls == 2,
        "nested messages batch runs on backends without raw string-array batch capability, one isolated sample per group");
}

void test_messages_rejections_and_recovery() {
  std::printf("\n[ordered messages: malformed payloads, unsupported parts and recovery]\n");
  FakeBackend backend;
  backend.vary_by_text = true;
  const std::string single_body = R"({"messages":[{"role":"user","content":"alpha"}]})";
  const auto baseline_single = post(single_body, &backend);
  const auto baseline_other = post(R"({"messages":[{"role":"user","content":"beta"}]})", &backend);
  check(baseline_single.status == 200 && baseline_other.status == 200 && baseline_single.body != baseline_other.body,
        "valid single-group baselines succeed before malformed payload checks");

  struct Case {
    std::string body;
    std::string needle;
    std::string label;
  };
  const std::vector<Case> cases = {
      {R"({"messages":null})", "messages", "messages null"},
      {R"({"messages":"hello"})", "messages", "messages string"},
      {R"({"messages":{"role":"user","content":"hi"}})", "messages", "messages object instead of array"},
      {R"({"messages":[]})", "empty", "empty messages array"},
      {R"({"messages":["hello"]})", "messages", "array of strings instead of messages"},
      {R"({"messages":[42]})", "messages", "array of numbers instead of messages"},
      {R"({"messages":[[]]})", "group 0", "nested batch with empty group 0"},
      {R"({"messages":[[{"role":"user","content":"hi"}],[]]})", "group 1", "nested batch with empty group 1"},
      {R"({"messages":[{"role":"user","content":"hi"},[{"role":"user","content":"x"}]]})", "mix",
       "single group mixed with a nested group"},
      {R"({"messages":[[{"role":"user","content":"hi"}],{"role":"user","content":"x"}]})", "mix",
       "nested batch mixed with a bare message object"},
      {R"({"messages":[[[{"role":"user","content":"hi"}]]]})", "group 0", "triple-nested messages rejected"},
      {R"({"messages":[{"content":"hi"}]})", "role", "message missing role"},
      {R"({"messages":[{"role":null,"content":"hi"}]})", "role", "null role"},
      {R"({"messages":[{"role":42,"content":"hi"}]})", "role", "numeric role"},
      {R"({"messages":[{"role":"","content":"hi"}]})", "role", "empty role"},
      {R"({"messages":[{"role":"wizard","content":"hi"}]})", "wizard", "unsupported role"},
      {R"({"messages":[{"role":"user"}]})", "content", "message missing content"},
      {R"({"messages":[{"role":"user","content":42}]})", "content", "numeric content"},
      {R"({"messages":[{"role":"user","content":null}]})", "content", "null content"},
      {R"({"messages":[{"role":"user","content":{"type":"text","text":"hi"}}]})", "content",
       "object content instead of string or parts array"},
      {R"({"messages":[{"role":"user","content":[]}]})", "empty", "empty content parts array"},
      {R"({"messages":[{"role":"user","content":["hi"]}]})", "content part 0", "string inside content parts"},
      {R"({"messages":[{"role":"user","content":[{"text":"hi"}]}]})", "type", "content part missing type"},
      {R"({"messages":[{"role":"user","content":[{"type":42,"text":"hi"}]}]})", "type", "numeric content part type"},
      {R"({"messages":[{"role":"user","content":[{"type":"","text":"hi"}]}]})", "type", "empty content part type"},
      {R"({"messages":[{"role":"user","content":[{"type":"text"}]}]})", "'text'", "text part missing text"},
      {R"({"messages":[{"role":"user","content":[{"type":"text","text":42}]}]})", "'text'",
       "text part with numeric text"},
      {R"({"messages":[{"role":"user","content":[{"type":"text","text":"hi","image":"x.png"}]}]})", "unknown field",
       "text part with extra field"},
      {R"({"messages":[{"role":"user","content":[{"type":"text","text":""}]}]})", "non-empty text",
       "text part with empty string"},
      {R"({"messages":[{"role":"user","content":""}]})", "non-empty text", "empty string content"},
      {R"({"messages":[{"role":"user","content":"hi","name":"bob"}]})", "unknown field",
       "message object with unknown name field"},
      {R"({"messages":[{"role":"user","content":"hi","input_type":"query"}]})", "unknown field",
       "message object with input_type field"},
      {R"({"messages":[{"role":"user","content":"hi","content":"again"}]})", "duplicate",
       "duplicate content key in message object"},
      {R"({"messages":[{"role":"user","content":[{"type":"image"}]}]})", "image",
       "image content part missing source rejected"},
      {R"({"messages":[{"role":"user","content":[{"type":"image","image":42}]}]})", "image",
       "image content part with non-string source rejected"},
      {R"({"messages":[{"role":"user","content":[{"type":"image","image":"/tmp/a.png","extra":1}]}]})",
       "unknown field", "image content part with unknown field rejected"},
      {R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{}}]}]})", "image_url",
       "image_url content part missing url rejected"},
      {R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":42}]}]})", "image_url",
       "image_url content part with malformed shape rejected"},
      {R"({"messages":[{"role":"user","content":[{"type":"audio","audio":"/tmp/a.wav"}]}]})", "audio",
       "audio content part rejected"},
      {R"({"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"AA==","format":"wav"}}]}]})",
       "input_audio", "input_audio content part rejected"},
      {R"({"messages":[{"role":"user","content":[{"type":"video","video":"/tmp/a.mp4"}]}]})", "video",
       "video content part rejected"},
      {R"({"messages":[{"role":"user","content":[{"type":"file","file":"/tmp/a.pdf"}]}]})", "file",
       "file content part rejected"},
      {R"({"messages":[{"role":"user","content":"hi"}],"input":null})", "mutually exclusive",
       "input present as null together with messages"},
      {R"({"input":"hi","messages":"broken"})", "mutually exclusive", "input plus malformed messages"},
      {R"({"messages":[{"role":"user","content":"hi"}],"bogus":1})", "unknown field", "unknown top-level field"},
      {R"({"messages":[{"role":"user","content":"hi"}],"encoding_format":"base64"})", "only 'float'",
       "messages with base64 encoding_format"},
      {R"({"messages":[{"role":"user","content":"hi"}],"dimensions":384})", "dimensions",
       "messages with unsupported MRL dimension"},
      {R"({"messages":[{"role":"user","content":"hi"}],"input_type":"bogus"})", "input_type",
       "messages with unsupported input_type"},
      {R"({"messages":[{"role":"user","content":"hi"}],"prompt_name":""})", "prompt_name",
       "messages with empty prompt_name"},
      {R"({"messages":[{"role":"user","content":"hi"}],"pooling":"cls"})", "pooling",
       "messages with pooling override"},
      {R"({"messages":[[{"role":"user","content":"alpha"}],[{"role":"user","content":"ok"}],[{"role":"user","content":""}]]})",
       "group 2", "nested batch with invalid trailing group rejected before any evaluation"},
  };

  for (const Case &c : cases) {
    backend.seen_texts.clear();
    const int calls_before = backend.calls;
    const auto response = post(c.body, &backend);
    std::string parse_error;
    const auto root = ghostane::json::parse(response.body, &parse_error);
    const auto *error_field = root ? root->find("error") : nullptr;
    const bool shape_ok = response.status == 400 && root.has_value() && error_field &&
                          error_field->type == ghostane::json::Value::Type::String &&
                          contains(error_field->string, c.needle) && root->find("data") == nullptr;
    check(shape_ok, c.label + " -> HTTP 400 JSON error mentioning '" + c.needle + "' and no data (got " +
                        std::to_string(response.status) + " " + response.body.substr(0, 180) + ")");
    check(backend.calls == calls_before && backend.seen_texts.empty(),
          c.label + " is rejected before any backend evaluation");
    const auto recovered = post(single_body, &backend);
    check(recovered.status == 200 && recovered.body == baseline_single.body,
          c.label + " is followed by an exact single-group recovery response");
  }

  // Backend rejection on a single group keeps its diagnostic and returns no partial data.
  backend.reject_on_text = "too long beta";
  backend.reject_on_error = "input is too long: 77 tokens exceeds the 64-token short bucket supported by this build";
  backend.seen_texts.clear();
  const auto single_overlong =
      post(R"({"messages":[{"role":"user","content":"too long beta"}]})", &backend);
  check(single_overlong.status == 400 && contains(single_overlong.body, "too long") &&
            contains(single_overlong.body, "77") && contains(single_overlong.body, "64") &&
            !contains(single_overlong.body, "\"data\""),
        "single message group rejected by the backend keeps the real token count and bucket limit, with no data");
  check(backend.seen_texts == std::vector<std::string>({"too long beta"}),
        "single message group backend rejection evaluates the joined text once");

  // Nested batch: failing middle group rejects the whole request at its index and stops evaluation.
  backend.seen_texts.clear();
  const auto batch_overlong = post(
      R"({"messages":[[{"role":"user","content":"alpha"}],[{"role":"user","content":"too long beta"}],[{"role":"user","content":"gamma"}]]})",
      &backend);
  check(batch_overlong.status == 400 && contains(batch_overlong.body, "batch element at index 1") &&
            contains(batch_overlong.body, "too long") && contains(batch_overlong.body, "77") &&
            !contains(batch_overlong.body, "\"data\""),
        "nested batch element rejected by the backend returns 400 at its group index with no partial data");
  check(backend.seen_texts == std::vector<std::string>({"alpha", "too long beta"}),
        "nested batch stops evaluating after the first rejected group");

  backend.seen_texts.clear();
  const auto routed_overlong = post(
      R"({"messages":[[{"role":"user","content":"alpha"}],[{"role":"user","content":"too long beta"}],[{"role":"user","content":"gamma"}]],"input_type":"query"})",
      &backend);
  check(routed_overlong.status == 400 && contains(routed_overlong.body, "batch element at index 1") &&
            contains(routed_overlong.body, "too long") && !contains(routed_overlong.body, "\"data\""),
        "routed nested batch backend rejection is prefixed with its failing group index");
  check(backend.seen_texts == std::vector<std::string>({"alpha", "too long beta"}),
        "routed nested batch stops evaluating after the first rejected group");
  backend.reject_on_text.clear();

  // Backend internal errors map to 500 without partial data and recover afterwards.
  const auto batch_recovered = post(
      R"({"messages":[[{"role":"user","content":"alpha"}],[{"role":"user","content":"beta"}]]})", &backend);
  check(batch_recovered.status == 200 && contains(batch_recovered.body, "\"index\":1"),
        "nested batch recovers after backend rejections");
  backend.kind = ghostane::EmbedResultKind::kInternalError;
  backend.error_message = "synthetic inference failure";
  backend.seen_texts.clear();
  const auto single_internal = post(single_body, &backend);
  check(single_internal.status == 500 && contains(single_internal.body, "synthetic inference failure") &&
            !contains(single_internal.body, "\"data\""),
        "single message group backend internal error maps to HTTP 500 without data");
  backend.seen_texts.clear();
  const auto batch_internal = post(
      R"({"messages":[[{"role":"user","content":"alpha"}],[{"role":"user","content":"beta"}]]})", &backend);
  check(batch_internal.status == 500 && contains(batch_internal.body, "batch element at index 0") &&
            contains(batch_internal.body, "synthetic inference failure") && !contains(batch_internal.body, "\"data\""),
        "nested batch backend internal error maps to HTTP 500 at its group index without partial data");
  backend.kind = ghostane::EmbedResultKind::kOk;
  backend.error_message.clear();
  const auto internal_recovered = post(single_body, &backend);
  check(internal_recovered.status == 200 && internal_recovered.body == baseline_single.body,
        "single-group messages request recovers byte-identically after backend internal errors");

  // Non-finite batch vector rejects at its index with no partial data.
  backend.vary_by_text = false;
  backend.values[10] = std::nanf("");
  const auto nonfinite_batch = post(
      R"({"messages":[[{"role":"user","content":"alpha"}],[{"role":"user","content":"beta"}]]})", &backend);
  check(nonfinite_batch.status == 500 && contains(nonfinite_batch.body, "batch element at index 0") &&
            contains(nonfinite_batch.body, "non-finite") && !contains(nonfinite_batch.body, "\"data\""),
        "non-finite vector in a nested message batch rejects the response at its index");
  backend.vary_by_text = true;
  const auto nonfinite_recovered = post(
      R"({"messages":[[{"role":"user","content":"alpha"}],[{"role":"user","content":"beta"}]]})", &backend);
  check(nonfinite_recovered.status == 200 && nonfinite_recovered.body == batch_recovered.body,
        "nested batch recovers byte-identically after non-finite vector rejection");

  // Existing input contract remains intact after all message traffic.
  const auto raw_after = post(R"({"input":"alpha"})", &backend);
  const auto raw_batch_after = post(R"({"input":["alpha","beta"]})", &backend);
  std::string error;
  const auto raw_batch_root = ghostane::json::parse(raw_batch_after.body, &error);
  const auto *raw_batch_data = raw_batch_root ? raw_batch_root->find("data") : nullptr;
  check(raw_after.status == 200 && raw_batch_after.status == 200 && raw_batch_root.has_value() && raw_batch_data &&
            raw_batch_data->array.size() == 2 && raw_batch_after.body == batch_recovered.body,
        "existing string input and string-array batch keep their prior responses after messages support is added");
}

void test_wemm_task_batch_routing_and_mrl() {
  std::printf("\n[WeMM task-aware batch: query/document/prompt_name across MRL dimensions]\n");
  TaskBatchFakeBackend backend;
  auto make_body = [](const std::string &text, const char *input_type, const std::string &prompt_name, int dim,
                     bool include_dimensions) {
    std::string body = "{\"input\":" + ghostane::json::quote(text);
    if (input_type != nullptr) body += std::string(",\"input_type\":\"") + input_type + "\"";
    if (!prompt_name.empty()) body += ",\"prompt_name\":" + ghostane::json::quote(prompt_name);
    if (include_dimensions) body += ",\"dimensions\":" + std::to_string(dim);
    body += '}';
    return body;
  };
  auto make_text_batch = [](const std::vector<std::string> &texts, const char *input_type,
                            const std::string &prompt_name, int dim, bool include_dimensions) {
    std::string body = "{\"input\":[";
    for (std::size_t i = 0; i < texts.size(); ++i) {
      if (i != 0) body += ',';
      body += ghostane::json::quote(texts[i]);
    }
    body += ']';
    if (input_type != nullptr) body += std::string(",\"input_type\":\"") + input_type + "\"";
    if (!prompt_name.empty()) body += ",\"prompt_name\":" + ghostane::json::quote(prompt_name);
    if (include_dimensions) body += ",\"dimensions\":" + std::to_string(dim);
    body += '}';
    return body;
  };
  auto parse = [](const ghostane::HttpResponse &response) {
    std::string error;
    return ghostane::json::parse(response.body, &error);
  };
  auto usage_tokens = [&](const ghostane::HttpResponse &response) {
    const auto root = parse(response);
    const auto *usage = root ? root->find("usage") : nullptr;
    const auto *prompt = usage ? usage->find("prompt_tokens") : nullptr;
    return prompt && prompt->number_is_integer ? prompt->integer : int64_t{-1};
  };
  auto check_batch_fields = [&](const std::string &label, const ghostane::json::Value &root, int dim) {
    check(root.find("model") && string_is(root.find("model"), "wemm-embedding-omni-0.9b") &&
              string_is(root.find("object"), "list") && integer_is(root.find("dimensions"), dim) &&
              string_is(root.find("normalization"), "bf16_prefix") &&
              string_is(root.find("index_signature"), ghostane::compute_index_signature(backend.metadata(), dim)),
          label + ": response reports model/object/dimensions/bf16_prefix/per-dimension signature");
  };
  const std::vector<std::string> texts = {"alpha", "beta", "中文文档", "alpha"};
  for (const int dim : {64, 128, 256, 512, 1024}) {
    const std::string suffix = " dimensions=" + std::to_string(dim);
    struct Baseline { std::vector<double> vec; int64_t tokens = -1; ghostane::HttpResponse raw; };
    auto single = [&](const std::string &text, const char *type, const std::string &prompt) {
      const auto response = post(make_body(text, type, prompt, dim, true), &backend);
      const auto root = parse(response);
      Baseline base;
      base.raw = response;
      if (response.status == 200 && root) {
        const auto *entry = data0(*root);
        if (entry) base.vec = entry_vector(*entry);
      }
      base.tokens = usage_tokens(response);
      return base;
    };
    std::vector<Baseline> query_single, document_single, prompt_single;
    for (const std::string &text : texts) {
      query_single.push_back(single(text, "query", ""));
      document_single.push_back(single(text, "document", ""));
      prompt_single.push_back(single(text, nullptr, "Classification"));
    }
    bool singles_ok = true;
    for (std::size_t i = 0; i < texts.size(); ++i) {
      if (query_single[i].raw.status != 200 || query_single[i].vec.size() != static_cast<std::size_t>(dim) ||
          document_single[i].raw.status != 200 || document_single[i].vec.size() != static_cast<std::size_t>(dim) ||
          prompt_single[i].raw.status != 200 || prompt_single[i].vec.size() != static_cast<std::size_t>(dim)) {
        singles_ok = false;
      }
    }
    check(singles_ok, "query/document/prompt_name single baselines exist at" + suffix);
    struct BatchKind { std::string label; const char *input_type; std::string prompt; ghostane::TextInputType expected_type;
                       const std::vector<Baseline> *baselines; };
    const std::vector<BatchKind> kinds = {
        {"query", "query", "", ghostane::TextInputType::kQuery, &query_single},
        {"document", "document", "", ghostane::TextInputType::kDocument, &document_single},
        {"prompt_name Classification", nullptr, "Classification", ghostane::TextInputType::kRaw, &prompt_single},
    };
    for (const BatchKind &kind : kinds) {
      const std::string label = kind.label + " batch" + suffix;
      const int calls_before = backend.batch_calls;
      const auto response = post(make_text_batch(texts, kind.input_type, kind.prompt, dim, true), &backend);
      const auto root = parse(response);
      check(response.status == 200 && root.has_value(), label + ": HTTP 200 strict JSON");
      check(backend.batch_calls == calls_before + 1, label + ": HTTP dispatches the whole task batch through one batch seam call");
      bool requests_ok = backend.last_batch.size() == texts.size();
      for (std::size_t i = 0; i < texts.size() && requests_ok; ++i) {
        const auto &req = backend.last_batch[i];
        if (req.text != texts[i] || req.input_type != kind.expected_type || req.prompt_name != kind.prompt ||
            req.dimensions != static_cast<std::size_t>(dim)) requests_ok = false;
      }
      check(requests_ok, label + ": seam receives ordered text/input_type/prompt_name/requested dimensions");
      if (!root.has_value()) continue;
      const auto *data = root->find("data");
      check(data && data->type == ghostane::json::Value::Type::Array && data->array.size() == texts.size(),
            label + ": one data entry per input string");
      if (!data || data->type != ghostane::json::Value::Type::Array || data->array.size() != texts.size()) continue;
      bool indices = true, values = true, finite = true;
      int64_t expected_tokens = 0;
      for (std::size_t i = 0; i < data->array.size(); ++i) {
        const auto &entry = data->array[i];
        if (!integer_is(entry.find("index"), static_cast<int64_t>(i))) indices = false;
        if (!string_is(entry.find("object"), "embedding")) values = false;
        const auto vec = entry_vector(entry);
        if (vec.size() != static_cast<std::size_t>(dim) || vec != (*kind.baselines)[i].vec) values = false;
        if (!all_finite(entry.find("embedding"))) finite = false;
        expected_tokens += (*kind.baselines)[i].tokens;
      }
      check(indices, label + ": data[i].index equals input position i");
      check(values, label + ": every batch vector equals its same-task same-dimension single baseline");
      check(finite, label + ": every value is finite");
      check(entry_vector(data->array[0]) == entry_vector(data->array[3]),
            label + ": duplicate input at indices 0 and 3 returns identical vectors");
      const auto *usage = root->find("usage");
      check(usage && integer_is(usage->find("prompt_tokens"), expected_tokens) &&
                integer_is(usage->find("total_tokens"), expected_tokens),
            label + ": usage sums every element's task-aware token count");
      check_batch_fields(label, *root, dim);
    }
  }
  const auto single_query = post(make_body("alpha", "query", "", 1024, true), &backend);
  const auto one_query = post(make_text_batch({"alpha"}, "query", "", 1024, true), &backend);
  check(single_query.status == 200 && one_query.status == 200 && single_query.body == one_query.body,
        "one-element query array is byte-identical to the equivalent single query string");
  const auto single_prompt = post(make_body("alpha", nullptr, "Classification", 64, true), &backend);
  const auto one_prompt = post(make_text_batch({"alpha"}, nullptr, "Classification", 64, true), &backend);
  check(single_prompt.status == 200 && one_prompt.status == 200 && single_prompt.body == one_prompt.body,
        "one-element prompt_name array is byte-identical to the equivalent single prompt_name string");
  const auto explicit_1024 = post(make_text_batch({"alpha", "beta"}, "query", "", 1024, true), &backend);
  const auto omitted_1024 = post(make_text_batch({"alpha", "beta"}, "query", "", 1024, false), &backend);
  check(explicit_1024.status == 200 && omitted_1024.status == 200 && explicit_1024.body == omitted_1024.body,
        "query batch with omitted dimensions equals explicit dimensions=1024 byte-for-byte");
}

void test_wemm_task_object_batch_and_per_item_routing() {
  std::printf("\n[WeMM task-aware object batch: per-item input_type and top-level prompt_name]\n");
  TaskBatchFakeBackend backend;
  auto parse = [](const ghostane::HttpResponse &response) {
    std::string error;
    return ghostane::json::parse(response.body, &error);
  };
  auto usage_tokens = [&](const ghostane::HttpResponse &response) {
    const auto root = parse(response);
    const auto *usage = root ? root->find("usage") : nullptr;
    const auto *prompt = usage ? usage->find("prompt_tokens") : nullptr;
    return prompt && prompt->number_is_integer ? prompt->integer : int64_t{-1};
  };
  auto single_request = [&](const std::string &text, const char *type, const std::string &prompt, int dim) {
    std::string body = "{\"input\":" + ghostane::json::quote(text);
    if (type != nullptr) body += std::string(",\"input_type\":\"") + type + "\"";
    if (!prompt.empty()) body += ",\"prompt_name\":" + ghostane::json::quote(prompt);
    body += ",\"dimensions\":" + std::to_string(dim) + "}";
    const auto response = post(body, &backend);
    const auto root = parse(response);
    const auto *entry = root ? data0(*root) : nullptr;
    return std::pair<std::vector<double>, int64_t>{entry ? entry_vector(*entry) : std::vector<double>{},
                                                   usage_tokens(response)};
  };
  for (const int dim : {64, 1024}) {
    const std::string suffix = " dimensions=" + std::to_string(dim);
    const auto raw_alpha = single_request("alpha", "raw", "", dim);
    const auto raw_delta = single_request("delta", nullptr, "", dim);
    const auto query_beta = single_request("beta", "query", "", dim);
    const auto doc_gamma = single_request("gamma", "document", "", dim);
    const int calls_before = backend.batch_calls;
    const std::string body =
        "{\"input\":[{\"text\":\"alpha\",\"input_type\":\"raw\"},{\"text\":\"beta\",\"input_type\":\"query\"},"
        "{\"text\":\"gamma\",\"input_type\":\"document\"},{\"text\":\"delta\"}],\"dimensions\":" +
        std::to_string(dim) + "}";
    const auto response = post(body, &backend);
    const auto root = parse(response);
    const std::string label = "mixed input_type object batch" + suffix;
    check(response.status == 200 && root.has_value(), label + ": HTTP 200 strict JSON");
    check(backend.batch_calls == calls_before + 1, label + ": all-text object batch uses one batch seam call");
    const auto &reqs = backend.last_batch;
    check(reqs.size() == 4 && reqs[0].input_type == ghostane::TextInputType::kRaw &&
              reqs[1].input_type == ghostane::TextInputType::kQuery &&
              reqs[2].input_type == ghostane::TextInputType::kDocument &&
              reqs[3].input_type == ghostane::TextInputType::kRaw && reqs[0].dimensions == static_cast<std::size_t>(dim),
          label + ": seam receives per-item raw/query/document routing and request dimensions");
    const auto *data = root ? root->find("data") : nullptr;
    check(data && data->array.size() == 4, label + ": four data entries");
    if (data && data->array.size() == 4) {
      bool indices = true, vectors = true;
      for (std::size_t i = 0; i < data->array.size(); ++i) {
        if (!integer_is(data->array[i].find("index"), static_cast<int64_t>(i))) indices = false;
      }
      const std::vector<std::vector<double>> expected = {raw_alpha.first, query_beta.first, doc_gamma.first, raw_delta.first};
      for (std::size_t i = 0; i < expected.size(); ++i) {
        if (entry_vector(data->array[i]) != expected[i]) vectors = false;
      }
      check(indices, label + ": data[i].index equals input position i");
      check(vectors, label + ": each item equals its same-task same-dimension single baseline");
      const auto *usage = root ? root->find("usage") : nullptr;
      const int64_t expected_tokens = raw_alpha.second + query_beta.second + doc_gamma.second + raw_delta.second;
      check(usage && integer_is(usage->find("prompt_tokens"), expected_tokens) &&
                integer_is(usage->find("total_tokens"), expected_tokens),
            label + ": usage sums each item's task-aware real token count");
      check(root && integer_is(root->find("dimensions"), dim) && string_is(root->find("normalization"), "bf16_prefix") &&
                root->find("index_signature") &&
                string_is(root->find("index_signature"), ghostane::compute_index_signature(backend.metadata(), dim)),
            label + ": response reports requested dimensions, bf16_prefix and signature");
    }
    const auto prompt_alpha = single_request("alpha", nullptr, "Classification", dim);
    const auto prompt_beta = single_request("beta", "raw", "Classification", dim);
    const int calls_before_prompt = backend.batch_calls;
    const std::string prompt_body =
        "{\"input\":[{\"text\":\"alpha\"},{\"text\":\"beta\",\"input_type\":\"raw\"}],"
        "\"prompt_name\":\"Classification\",\"dimensions\":" + std::to_string(dim) + "}";
    const auto prompt_response = post(prompt_body, &backend);
    const auto prompt_root = parse(prompt_response);
    const auto *prompt_data = prompt_root ? prompt_root->find("data") : nullptr;
    bool prompt_reqs_ok = backend.last_batch.size() == 2;
    for (const auto &req : backend.last_batch) {
      if (req.input_type != ghostane::TextInputType::kRaw || req.prompt_name != "Classification" ||
          req.dimensions != static_cast<std::size_t>(dim)) prompt_reqs_ok = false;
    }
    check(prompt_response.status == 200 && backend.batch_calls == calls_before_prompt + 1 && prompt_reqs_ok,
          "top-level prompt_name object batch" + suffix + ": routes every raw item through one batch seam call");
    check(prompt_data && prompt_data->array.size() == 2 && entry_vector(prompt_data->array[0]) == prompt_alpha.first &&
              entry_vector(prompt_data->array[1]) == prompt_beta.first,
          "top-level prompt_name object batch" + suffix + ": items equal their prompt_name single baselines");
    const int calls_before_conflict = backend.batch_calls;
    const auto conflict = post(
        "{\"input\":[{\"text\":\"alpha\",\"input_type\":\"query\"}],\"prompt_name\":\"Classification\"}",
        &backend);
    check(conflict.status == 400 && contains(conflict.body, "prompt_name") && contains(conflict.body, "input_type") &&
              backend.batch_calls == calls_before_conflict,
          "prompt_name plus non-raw object input_type is rejected before the batch seam");
  }
}

void test_wemm_task_batch_rejection_and_recovery() {
  std::printf("\n[WeMM task-aware batch: whole-batch rejection at index and recovery]\n");
  TaskBatchFakeBackend backend;
  auto parse = [](const ghostane::HttpResponse &response) {
    std::string error;
    return ghostane::json::parse(response.body, &error);
  };
  auto batch_body = [](const std::vector<std::string> &texts, const char *type, const std::string &prompt, int dim) {
    std::string body = "{\"input\":[";
    for (std::size_t i = 0; i < texts.size(); ++i) {
      if (i != 0) body += ',';
      body += ghostane::json::quote(texts[i]);
    }
    body += ']';
    if (type != nullptr) body += std::string(",\"input_type\":\"") + type + "\"";
    if (!prompt.empty()) body += ",\"prompt_name\":" + ghostane::json::quote(prompt);
    body += ",\"dimensions\":" + std::to_string(dim) + "}";
    return body;
  };
  const std::vector<std::string> texts = {"alpha", "beta", "gamma"};
  const auto baseline_query = post(batch_body(texts, "query", "", 64), &backend);
  const auto baseline_doc = post(batch_body(texts, "document", "", 256), &backend);
  const auto baseline_prompt = post(batch_body(texts, nullptr, "Classification", 512), &backend);
  check(baseline_query.status == 200 && baseline_doc.status == 200 && baseline_prompt.status == 200,
        "valid query/document/prompt_name batches establish recovery baselines");
  const std::vector<std::string> baseline_bodies = {baseline_query.body, baseline_doc.body, baseline_prompt.body};
  for (std::size_t index = 0; index < texts.size(); ++index) {
    backend.reject_on_text = texts[index];
    const int calls_before = backend.batch_calls;
    const int single_before = backend.single_calls;
    const auto rejected = post(batch_body(texts, "query", "", 64), &backend);
    const auto root = parse(rejected);
    const auto *error = root ? root->find("error") : nullptr;
    check(rejected.status == 400 && error && error->type == ghostane::json::Value::Type::String &&
              contains(error->string, "batch element at index " + std::to_string(index)) &&
              contains(error->string, "rejected by task-batch backend") &&
              !contains(rejected.body, "batch element at index 0: batch element") &&
              !contains(rejected.body, "\"data\""),
          "query batch rejection at index " + std::to_string(index) + " returns HTTP 400 naming the index once and no data");
    check(backend.batch_calls == calls_before + 1 && backend.single_calls == single_before,
          "query batch rejection at index " + std::to_string(index) + " happens inside the batch seam without per-item single calls");
    backend.reject_on_text.clear();
    const auto recovered = post(batch_body(texts, "query", "", 64), &backend);
    check(recovered.status == 200 && recovered.body == baseline_bodies[0],
          "valid query batch recovers byte-identically after index " + std::to_string(index) + " rejection");
  }
  backend.reject_on_text = "beta";
  const auto rejected_doc = post(batch_body(texts, "document", "", 256), &backend);
  check(rejected_doc.status == 400 && contains(rejected_doc.body, "batch element at index 1") &&
            !contains(rejected_doc.body, "\"data\""),
        "document batch rejection at index 1 returns 400 with index and no data");
  backend.reject_on_text.clear();
  const auto recovered_doc = post(batch_body(texts, "document", "", 256), &backend);
  check(recovered_doc.status == 200 && recovered_doc.body == baseline_bodies[1],
        "valid document batch recovers byte-identically after rejection");
  backend.reject_on_text = "gamma";
  const auto rejected_prompt = post(batch_body(texts, nullptr, "Classification", 512), &backend);
  check(rejected_prompt.status == 400 && contains(rejected_prompt.body, "batch element at index 2") &&
            !contains(rejected_prompt.body, "\"data\""),
        "prompt_name batch rejection at index 2 returns 400 with index and no data");
  backend.reject_on_text.clear();
  const auto recovered_prompt = post(batch_body(texts, nullptr, "Classification", 512), &backend);
  check(recovered_prompt.status == 200 && recovered_prompt.body == baseline_bodies[2],
        "valid prompt_name batch recovers byte-identically after rejection");
  const int calls_before_invalid = backend.batch_calls;
  const auto invalid_dimensions = post(batch_body(texts, "query", "", 384), &backend);
  const auto conflict = post(batch_body(texts, "query", "Classification", 64), &backend);
  check(invalid_dimensions.status == 400 && contains(invalid_dimensions.body, "dimensions") &&
            conflict.status == 400 && contains(conflict.body, "prompt_name") &&
            contains(conflict.body, "input_type") && backend.batch_calls == calls_before_invalid,
        "invalid task batch dimensions and query+prompt_name conflict are rejected before the batch seam");
  backend.wrong_width_text = "beta";
  const auto wrong_width = post(batch_body(texts, "query", "", 64), &backend);
  check(wrong_width.status == 500 && contains(wrong_width.body, "batch element at index 1") &&
            contains(wrong_width.body, "expected 64") && !contains(wrong_width.body, "\"data\""),
        "task batch wrong-width vector at index 1 maps to HTTP 500 naming that index without partial data");
  backend.wrong_width_text.clear();
  const auto after_wrong = post(batch_body(texts, "query", "", 64), &backend);
  check(after_wrong.status == 200 && after_wrong.body == baseline_bodies[0],
        "valid query batch recovers byte-identically after wrong-width vector failure");
  backend.nonfinite_text = "gamma";
  const auto nonfinite = post(batch_body(texts, "query", "", 64), &backend);
  check(nonfinite.status == 500 && contains(nonfinite.body, "batch element at index 2") &&
            contains(nonfinite.body, "non-finite") && !contains(nonfinite.body, "\"data\""),
        "task batch non-finite vector at index 2 maps to HTTP 500 naming that index without partial data");
  backend.nonfinite_text.clear();
  const auto after_nonfinite = post(batch_body(texts, "query", "", 64), &backend);
  check(after_nonfinite.status == 200 && after_nonfinite.body == baseline_bodies[0],
        "valid query batch recovers byte-identically after non-finite vector failure");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_routing_and_readiness();
  test_success_shape();
  test_request_options();
  test_rejections();
  test_task_routing_and_flat_objects();
  test_mrl_dimensions();
  test_invalid_dimensions();
  test_backend_failures();
  test_weMM_backend_dimension();
  test_t07_observed_bucket_and_truncation_fields();
  test_t24_wemm_long_context_response_fields();
  test_native_pooling_overrides();
  test_text_batch_order_and_usage();
  test_text_batch_validation_and_recovery();
  test_text_batch_duplicates_isolation_and_options();
  test_wemm_bf16_prefix_batch_isolation_and_options();
  test_messages_single_group_and_exclusion();
  test_messages_nested_batches_and_options();
  test_messages_rejections_and_recovery();
  test_wemm_task_batch_routing_and_mrl();
  test_wemm_task_object_batch_and_per_item_routing();
  test_wemm_task_batch_rejection_and_recovery();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
