// Unit tests for T34 Gemma vision preprocessing, media source validation,
// CLI --mmproj parsing and flat image/image+text HTTP request handling.
// These tests do not compile or execute Core ML models; real service behavior
// is covered by gemma_vision_blackbox_tests.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <unistd.h>

#include "cli.h"
#include "embedding_http.h"
#include "gemma_vision.h"
#include "image_decode.h"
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

bool integer_is(const ghostane::json::Value *value, int64_t expected) {
  return value != nullptr && value->type == ghostane::json::Value::Type::Number && value->number_is_integer &&
         value->integer == expected;
}

bool contains(const std::string &text, const std::string &needle) {
  return text.find(needle) != std::string::npos;
}

std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

std::string base64_encode(const std::string &bytes) {
  static const char *alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  std::size_t i = 0;
  while (i + 2 < bytes.size()) {
    const unsigned v = (static_cast<unsigned char>(bytes[i]) << 16) |
                       (static_cast<unsigned char>(bytes[i + 1]) << 8) |
                       static_cast<unsigned char>(bytes[i + 2]);
    out.push_back(alphabet[(v >> 18) & 63]);
    out.push_back(alphabet[(v >> 12) & 63]);
    out.push_back(alphabet[(v >> 6) & 63]);
    out.push_back(alphabet[v & 63]);
    i += 3;
  }
  if (i + 1 == bytes.size()) {
    const unsigned v = static_cast<unsigned char>(bytes[i]) << 16;
    out.push_back(alphabet[(v >> 18) & 63]);
    out.push_back(alphabet[(v >> 12) & 63]);
    out += "==";
  } else if (i + 2 == bytes.size()) {
    const unsigned v = (static_cast<unsigned char>(bytes[i]) << 16) |
                       (static_cast<unsigned char>(bytes[i + 1]) << 8);
    out.push_back(alphabet[(v >> 18) & 63]);
    out.push_back(alphabet[(v >> 12) & 63]);
    out.push_back(alphabet[(v >> 6) & 63]);
    out.push_back('=');
  }
  return out;
}

void test_source_classification_and_base64() {
  std::printf("\n[image source classification and base64]\n");
  using ghostane::ImageSourceKind;
  check(ghostane::is_remote_image_url("http://example.com/a.png"), "http URL is recognized as remote");
  check(ghostane::is_remote_image_url("HTTPS://example.com/a.png"), "https URL is recognized case-insensitively");
  check(!ghostane::is_remote_image_url("/tmp/a.png"), "local path is not remote");
  check(!ghostane::is_remote_image_url("data:image/png;base64,AAAA"), "data URI is not remote");
  check(ghostane::classify_image_source("https://example.com/a.png") == ImageSourceKind::kRemoteUrl,
        "remote URL classified as kRemoteUrl");
  check(ghostane::classify_image_source("file:///tmp/a.png") == ImageSourceKind::kUnsupportedUri,
        "file:// URI classified as unsupported URI");
  check(ghostane::classify_image_source("data:image/png;base64,AAAA") == ImageSourceKind::kDataUri,
        "data URI classified as kDataUri");
  check(ghostane::classify_image_source("/tmp/a.png") == ImageSourceKind::kLocalPath,
        "plain path classified as kLocalPath");

  std::string error;
  check(!ghostane::validate_image_source_reference("http://example.com/a.png", &error) &&
            contains(error, "remote") && contains(error, "400"),
        "remote HTTP URL is rejected with explicit diagnostic");
  check(!ghostane::validate_image_source_reference("https://example.com/a.png", &error) &&
            contains(error, "remote"),
        "remote HTTPS URL is rejected with explicit diagnostic");
  check(!ghostane::validate_image_source_reference("file:///tmp/a.png", &error) && contains(error, "scheme"),
        "unsupported URI scheme is rejected");
  check(!ghostane::validate_image_source_reference("", &error), "empty image source is rejected");
  check(!ghostane::validate_image_source_reference("data:text/plain;base64,AAAA", &error) &&
            contains(error, "data:image"),
        "non-image data URI is rejected");
  check(!ghostane::validate_image_source_reference("data:image/gif;base64,AAAA", &error),
        "unsupported data URI media type is rejected");
  check(!ghostane::validate_image_source_reference("data:image/png;base64,***", &error),
        "invalid base64 in data URI is rejected");
  check(ghostane::validate_image_source_reference("data:image/png;base64,AAAA", &error),
        "valid data URI syntax passes");
  check(ghostane::validate_image_source_reference("/tmp/does-not-exist.png", &error),
        "syntax validation defers local path existence to decode");

  std::vector<std::uint8_t> decoded;
  check(ghostane::decode_base64("SGVsbG8=", &decoded, &error) && decoded.size() == 5 &&
            std::string(decoded.begin(), decoded.end()) == "Hello",
        "base64 decodes padded input");
  check(ghostane::decode_base64("YWJj", &decoded, &error) && decoded.size() == 3,
        "base64 decodes unpadded-length multiple of four");
  check(!ghostane::decode_base64("YWJjZA", &decoded, &error), "base64 rejects invalid length");
  check(!ghostane::decode_base64("YQ===", &decoded, &error), "base64 rejects extra padding");
  check(!ghostane::decode_base64("Y Q==", &decoded, &error), "base64 rejects whitespace");
  check(!ghostane::decode_base64("", &decoded, &error), "base64 rejects empty payload");
}

void test_decode_fixtures(const std::string &images_dir) {
  std::printf("\n[ImageIO/CoreGraphics decode: PNG, JPEG, WebP]\n");
  struct Fixture {
    const char *name;
    int width;
    int height;
    std::uint8_t rgb[3];
    std::uint8_t center[3];
  };
  const Fixture fixtures[] = {
      {"vision_gradient_96x96.png", 96, 96, {0, 0, 255}, {64, 64, 255}},  // center pixel is over yellow ellipse? checked below
      {"vision_landscape_320x180.jpg", 320, 180, {81, 150, 228}, {60, 75, 96}},
      {"vision_shapes_160x120.webp", 160, 120, {246, 245, 238}, {246, 245, 238}},
  };
  // The gradient fixture's center lies on the yellow ellipse drawn after the
  // gradient: expected pixel (48,48) is yellow-ish. Read expected from the
  // explicit table only for opaque flat positions known from the generator.
  for (const Fixture &fixture : fixtures) {
    const std::string path = images_dir + "/" + fixture.name;
    ghostane::DecodedImage image;
    std::string error;
    const bool ok = ghostane::decode_image_file(path, &image, &error);
    check(ok, std::string("decode_image_file ") + fixture.name + (ok ? "" : ": " + error));
    if (!ok) continue;
    check(image.width == fixture.width && image.height == fixture.height,
          std::string(fixture.name) + " dimensions match");
    check(image.rgb.size() == static_cast<std::size_t>(fixture.width) * fixture.height * 3,
          std::string(fixture.name) + " RGB buffer size matches");
    bool pixel_ok = image.rgb.size() >= 3;
    for (int c = 0; c < 3 && pixel_ok; ++c) pixel_ok = image.rgb[c] == fixture.rgb[c];
    if (std::string(fixture.name) == "vision_gradient_96x96.png") {
      // (0,0) is (0,0,255) from the gradient; (30,30) is inside the yellow
      // ellipse (250,220,30), away from the white diagonal line.
      const std::size_t offset = (30u * fixture.width + 30u) * 3;
      pixel_ok = image.rgb[0] == 0 && image.rgb[1] == 0 && image.rgb[2] == 255 &&
                 image.rgb[offset] > 200 && image.rgb[offset + 1] > 180 && image.rgb[offset + 2] < 100;
    }
    check(pixel_ok, std::string(fixture.name) + " RGB pixel values match expected source image");

    // Same image bytes supplied as data URI must decode byte-for-byte identically.
    const std::string bytes = read_file(path);
    const std::string uri = "data:image/" +
                            std::string(fixture.name == std::string("vision_gradient_96x96.png") ? "png" :
                                        fixture.name == std::string("vision_landscape_320x180.jpg") ? "jpeg" : "webp") +
                            ";base64," + base64_encode(bytes);
    ghostane::DecodedImage from_uri;
    const bool uri_ok = ghostane::decode_data_image_uri(uri, &from_uri, &error);
    check(uri_ok, std::string("decode_data_image_uri ") + fixture.name + (uri_ok ? "" : ": " + error));
    check(uri_ok && from_uri.width == image.width && from_uri.height == image.height &&
              from_uri.rgb == image.rgb,
          std::string(fixture.name) + " local path and data URI decode to identical RGB");
  }

  ghostane::DecodedImage image;
  std::string error;
  check(!ghostane::decode_image_file(images_dir + "/missing.png", &image, &error) &&
            contains(error, "not found"),
        "missing local image file is rejected with diagnostic");
  check(!ghostane::decode_image_file(images_dir, &image, &error), "directory is rejected as image path");
  check(!ghostane::decode_data_image_uri("data:image/png;base64," + base64_encode("not an image"), &image, &error),
        "corrupt image bytes are rejected");
}

void test_target_size_and_preprocessing(const std::string &images_dir) {
  std::printf("\n[Gemma vision preprocessing]\n");
  struct SizeCase {
    int width;
    int height;
    int target_width;
    int target_height;
    int soft_tokens;
  };
  const SizeCase cases[] = {
      {96, 96, 768, 768, 256},
      {320, 180, 1056, 576, 264},
      {160, 120, 912, 672, 266},
  };
  for (const SizeCase &c : cases) {
    int width = 0;
    int height = 0;
    std::string error;
    const bool ok = ghostane::gemma_vision_target_size(c.width, c.height, &width, &height, &error);
    check(ok && width == c.target_width && height == c.target_height,
          "target size for " + std::to_string(c.width) + "x" + std::to_string(c.height) + " -> " +
              std::to_string(width) + "x" + std::to_string(height));
  }

  ghostane::DecodedImage image;
  std::string error;
  if (!ghostane::decode_image_file(images_dir + "/vision_gradient_96x96.png", &image, &error)) {
    check(false, "fixture decodes before preprocessing: " + error);
    return;
  }
  ghostane::GemmaVisionPreparedInputs prepared;
  const bool ok = ghostane::prepare_gemma_vision_inputs(image, nullptr, &prepared, &error);
  check(ok, "prepare_gemma_vision_inputs succeeds" + (ok ? std::string() : ": " + error));
  if (!ok) return;
  check(prepared.resized_width == 768 && prepared.resized_height == 768 &&
            prepared.patch_cols == 48 && prepared.patch_rows == 48,
        "96x96 PNG resizes to 768x768 with 48x48 patches");
  check(prepared.valid_patches == 2304 && prepared.soft_tokens == 256,
        "96x96 PNG has 2304 valid patches and 256 soft tokens");
  using namespace ghostane;
  check(prepared.patches.size() == static_cast<std::size_t>(kGemmaVisionMaxPatches) * 768,
        "patches array has 2520*768 floats");
  check(prepared.positions.size() == static_cast<std::size_t>(kGemmaVisionMaxPatches) * 2,
        "positions array has 2520*2 floats");
  check(prepared.position_embeddings.size() == static_cast<std::size_t>(kGemmaVisionMaxPatches) * 768,
        "position_embeddings array has 2520*768 zeros without table");
  check(prepared.valid.size() == static_cast<std::size_t>(kGemmaVisionMaxPatches),
        "valid array has 2520 floats");
  check(prepared.pool.size() == static_cast<std::size_t>(kGemmaVisionMaxSoftTokens) * kGemmaVisionMaxPatches,
        "pool matrix is 280x2520");
  bool positions_ok = prepared.positions[0] == 0 && prepared.positions[1] == 0 &&
                      prepared.positions[2] == 1 && prepared.positions[3] == 0 &&
                      prepared.positions[(2303 * 2)] == 47 && prepared.positions[2303 * 2 + 1] == 47 &&
                      prepared.positions[2304 * 2] == -1 && prepared.positions[2304 * 2 + 1] == -1;
  check(positions_ok, "patch positions are (x=column,y=row) and padding is (-1,-1)");
  bool valid_ok = true;
  for (int p = 0; p < kGemmaVisionMaxPatches; ++p) {
    const float expected = p < 2304 ? 1.0f : 0.0f;
    if (prepared.valid[p] != expected) valid_ok = false;
  }
  check(valid_ok, "valid mask is 1 for first 2304 patches and 0 for padding");
  bool patch_range_ok = true;
  for (int i = 0; i < 2304 * 768; ++i) {
    if (!(prepared.patches[i] >= 0.0f && prepared.patches[i] <= 1.0f)) patch_range_ok = false;
  }
  bool padding_zero = true;
  for (std::size_t i = static_cast<std::size_t>(2304) * 768; i < prepared.patches.size(); ++i) {
    if (prepared.patches[i] != 0.0f) padding_zero = false;
    if (prepared.position_embeddings[i] != 0.0f) padding_zero = false;
  }
  check(patch_range_ok, "patch pixel values are rescaled into [0,1]");
  check(padding_zero, "padded patches and position embeddings are zero");

  bool pool_ok = true;
  for (int token = 0; token < 280; ++token) {
    double sum = 0.0;
    for (int p = 0; p < kGemmaVisionMaxPatches; ++p) {
      const float value = prepared.pool[static_cast<std::size_t>(token) * kGemmaVisionMaxPatches + p];
      sum += value;
      if (value != 0.0f && std::fabs(value - 1.0f / 9.0f) > 1e-7f) pool_ok = false;
    }
    if (token < 256) {
      if (std::fabs(sum - 1.0) > 1e-5) pool_ok = false;
    } else if (sum != 0.0) {
      pool_ok = false;
    }
  }
  check(pool_ok, "pool assigns 1/9 at [(x/3)+(cols/3)*(y/3), p]; 256 token rows sum to 1");
}

class FakeVisionBackend final : public ghostane::EmbeddingBackend {
 public:
  const std::string &model_name() const override { return name; }
  const ghostane::ModelMetadata &metadata() const override { return metadata_; }
  ghostane::EmbedResultKind embed_raw_text(const std::string &text, ghostane::EmbeddingVector *out,
                                           std::string *error) const override {
    ++text_calls;
    last_text = text;
    seen_text_order.push_back(text);
    if (text_kind != ghostane::EmbedResultKind::kOk) {
      if (error) *error = text_error;
      return text_kind;
    }
    fill(out);
    return ghostane::EmbedResultKind::kOk;
  }
  ghostane::EmbedResultKind embed_multimodal(const ghostane::MultimodalRequest &request,
                                             ghostane::EmbeddingVector *out,
                                             std::string *error) const override {
    ++multimodal_calls;
    last_request = request;
    if (multimodal_kind != ghostane::EmbedResultKind::kOk) {
      if (error) *error = multimodal_error;
      return multimodal_kind;
    }
    fill(out);
    return ghostane::EmbedResultKind::kOk;
  }
  void fill(ghostane::EmbeddingVector *out) const {
    out->values.assign(768, 0.0f);
    for (std::size_t i = 0; i < 768; ++i) out->values[i] = static_cast<float>((static_cast<int>(i % 9) - 4) * 0.025f);
    out->token_count = token_count;
  }
  std::string name = "embeddinggemma-2";
  ghostane::ModelMetadata metadata_;
  mutable int text_calls = 0;
  mutable int multimodal_calls = 0;
  mutable std::string last_text;
  mutable std::vector<std::string> seen_text_order;
  mutable ghostane::MultimodalRequest last_request;
  std::size_t token_count = 268;
  ghostane::EmbedResultKind text_kind = ghostane::EmbedResultKind::kOk;
  std::string text_error = "text rejected";
  ghostane::EmbedResultKind multimodal_kind = ghostane::EmbedResultKind::kOk;
  std::string multimodal_error = "image rejected";
};

ghostane::HttpResponse post(const std::string &body, const FakeVisionBackend *backend) {
  ghostane::HttpRequest request;
  request.method = "POST";
  request.target = "/v1/embeddings";
  request.body = body;
  auto response = ghostane::handle_embedding_request(request, backend, ghostane::ReadinessState::kReady);
  return response.value_or(ghostane::HttpResponse{0, "", ""});
}

void test_http_multimodal_contract() {
  std::printf("\n[flat image and image+text HTTP request contract]\n");
  FakeVisionBackend backend;
  backend.metadata_.modalities = {"text", "image"};
  // image-only object
  auto response = post(R"({"input":{"image":"/tmp/picture.png"}})", &backend);
  check(response.status == 200 && backend.multimodal_calls == 1,
        "input object with image calls multimodal backend and returns 200");
  check(backend.last_request.image == "/tmp/picture.png" && backend.last_request.text == "<|image|>",
        "image-only input uses bare <|image|> prompt");
  // image + text object canonical append
  response = post(R"({"input":{"text":"a red square","image":"/tmp/picture.png"}})", &backend);
  check(response.status == 200 && backend.multimodal_calls == 2,
        "flat text+image object calls multimodal backend");
  check(backend.last_request.text == "a red square <|image|>" && backend.last_request.image == "/tmp/picture.png",
        "flat text+image appends <|image|> placeholder after text");
  // explicit placeholder preserved
  response = post(R"({"input":{"text":"prefix <|image|> suffix","image":"/tmp/picture.png"}})", &backend);
  check(response.status == 200 && backend.last_request.text == "prefix <|image|> suffix",
        "explicit <|image|> placeholder position is preserved");
  // data URI accepted
  response = post(R"({"input":{"image":"data:image/png;base64,AAAA"}})", &backend);
  check(response.status == 200 && backend.last_request.image == "data:image/png;base64,AAAA",
        "data:image/...;base64 URI is forwarded to backend");
  // ordered array parts
  response = post(R"({"input":[{"text":"before"},{"image":"/tmp/picture.png"},{"text":"after"}]})", &backend);
  check(response.status == 200 && backend.last_request.text == "before <|image|> after",
        "ordered flat part objects preserve image position between text parts");
  response = post(R"({"input":[{"image":"/tmp/picture.png"},{"text":"after"}]})", &backend);
  check(response.status == 200 && backend.last_request.text == "<|image|> after",
        "ordered flat part objects support image before text");
  // MRL dimensions still apply
  response = post(R"({"input":{"image":"/tmp/picture.png"},"dimensions":128})", &backend);
  check(response.status == 200 && contains(response.body, "\"dimensions\":128"),
        "image request supports MRL dimensions");
  {
    std::string parse_error;
    const auto root = ghostane::json::parse(response.body, &parse_error);
    const auto *data = root ? root->find("data") : nullptr;
    const auto *embedding = data ? &data->array[0].find("embedding")->array : nullptr;
    check(embedding != nullptr && embedding->size() == 128, "image MRL response has 128 dimensions");
  }

  // Rejections and recovery
  const int calls_before = backend.multimodal_calls;
  const char *remote_urls[] = {"http://example.com/cat.png", "https://example.com/cat.png"};
  for (const char *url : remote_urls) {
    response = post(std::string(R"({"input":{"image":")") + url + R"("}})", &backend);
    check(response.status == 400 && contains(response.body, "remote") && contains(response.body, "400"),
          std::string("remote image URL ") + url + " rejected with HTTP 400 and remote-download diagnostic");
  }
  check(backend.multimodal_calls == calls_before, "remote image URLs never reach the backend");
  response = post(R"({"input":{"image":"file:///tmp/a.png"}})", &backend);
  check(response.status == 400 && contains(response.body, "scheme"), "file:// URI rejected as unsupported scheme");
  response = post(R"({"input":{"image":""}})", &backend);
  check(response.status == 400, "empty image string rejected");
  response = post(R"({"input":{"image":42}})", &backend);
  check(response.status == 400, "non-string image field rejected");
  response = post(R"({"input":{"image":["/tmp/a.png","/tmp/b.png"]}})", &backend);
  check(response.status == 400 && contains(response.body, "multiple images"),
        "multiple images in one flat image field are explicitly rejected; ordered parts carry multi-image documents");
  response = post(R"({"input":[{"image":"/tmp/a.png"},{"image":"/tmp/b.png"}]})", &backend);
  check(response.status == 200 && backend.last_request.images == std::vector<std::string>({"/tmp/a.png", "/tmp/b.png"}) &&
            backend.last_request.text == "<|image|> <|image|>",
        "multiple images across ordered flat parts are forwarded in order as one multi-image sample");
  response = post(R"({"input":{"audio":["/tmp/a.wav","/tmp/b.wav"]}})", &backend);
  check(response.status == 400 && contains(response.body, "multiple audio"),
        "multiple audio values are explicitly rejected (single audio is T36-supported)");
  response = post(R"({"input":{"video":"/tmp/a.mp4"}})", &backend);
  check(response.status == 200 && backend.last_request.video == "/tmp/a.mp4" && backend.last_request.image.empty() &&
            backend.last_request.text == "<|video|>",
        "flat video input is accepted with the official <|video|> prompt (T37)");
  response = post(R"({"input":{"text":"hi","bogus":1}})", &backend);
  check(response.status == 400 && contains(response.body, "unknown field"), "unknown flat input field rejected");
  backend.text_kind = ghostane::EmbedResultKind::kRejected;
  backend.text_error = "tokenizer rejected empty input";
  response = post(R"({"input":""})", &backend);
  check(response.status == 400 && contains(response.body, "tokenizer rejected"),
        "text backend rejection maps to HTTP 400");
  backend.text_kind = ghostane::EmbedResultKind::kOk;
  // Backend classification mapping
  backend.multimodal_kind = ghostane::EmbedResultKind::kNotImplemented;
  backend.multimodal_error = "image input is not available: no vision resources were found; text-only requests remain supported";
  response = post(R"({"input":{"image":"/tmp/picture.png"}})", &backend);
  check(response.status == 501 && contains(response.body, "vision resources"),
        "missing vision capability maps to explicit 501 diagnostic");
  backend.multimodal_kind = ghostane::EmbedResultKind::kRejected;
  backend.multimodal_error = "image file not found";
  response = post(R"({"input":{"image":"/tmp/missing.png"}})", &backend);
  check(response.status == 400 && contains(response.body, "image file not found"),
        "invalid local image maps to explicit 400 diagnostic");
  backend.multimodal_kind = ghostane::EmbedResultKind::kOk;
  backend.multimodal_error.clear();
  // Recovery after rejected remote URL and backend rejection
  response = post(R"({"input":{"image":"/tmp/picture.png"}})", &backend);
  check(response.status == 200, "valid image request succeeds again after rejected requests");
  // Backward compatibility: string input still uses raw text path
  backend.last_request = {};
  const int text_before = backend.text_calls;
  response = post(R"({"input":"hello world"})", &backend);
  check(response.status == 200 && backend.text_calls == text_before + 1 && backend.multimodal_calls > 0,
        "plain string input continues to use raw text path");
  // array of strings / empty array still rejected with prior contract wording
  response = post(R"({"input":["a","b"]})", &backend);
  check(response.status == 400 && contains(response.body, "single string"),
        "batch string array rejects with single string diagnostic");
  response = post(R"({"input":[]})", &backend);
  check(response.status == 400 && contains(response.body, "single string"), "empty input array rejected");
}

void test_interleaved_multi_image_and_messages() {
  std::printf("\n[interleaved multi-image flat documents, mixed batch and messages]\n");
  FakeVisionBackend backend;
  backend.metadata_.modalities = {"text", "image"};
  backend.token_count = 531;

  // Interleaved two-image flat document: one vector, exact part order and prompt.
  auto response = post(
      R"({"input":[{"text":"before"},{"image":"/tmp/a.png"},{"text":"middle"},{"image":"/tmp/b.png"},{"text":"after"}]})",
      &backend);
  check(response.status == 200 && backend.multimodal_calls == 1 && backend.text_calls == 0,
        "interleaved two-image flat document calls multimodal backend once and returns one vector");
  check(backend.last_request.text == "before <|image|> middle <|image|> after" &&
            backend.last_request.images == std::vector<std::string>({"/tmp/a.png", "/tmp/b.png"}),
        "interleaved flat document keeps both image positions and image sources in order");
  {
    std::string parse_error;
    const auto root = ghostane::json::parse(response.body, &parse_error);
    const auto *data = root ? root->find("data") : nullptr;
    check(root && data && data->array.size() == 1 && integer_is(data->array[0].find("index"), 0) &&
              integer_is(root->find("usage")->find("prompt_tokens"), 531),
          "interleaved flat document returns exactly one data[0] sample with summed sequence token usage");
  }
  // Swapping image sources keeps the prompt but swaps the backend image order.
  response = post(
      R"({"input":[{"text":"before"},{"image":"/tmp/b.png"},{"text":"middle"},{"image":"/tmp/a.png"},{"text":"after"}]})",
      &backend);
  check(response.status == 200 && backend.last_request.images == std::vector<std::string>({"/tmp/b.png", "/tmp/a.png"}) &&
            backend.last_request.text == "before <|image|> middle <|image|> after",
        "swapped images keep placeholder positions and reorder the ordered image vector");
  // Explicit placeholders map to images in placeholder occurrence order.
  response = post(
      R"({"input":[{"text":"x <|image|> y <|image|> z"},{"image":"/tmp/a.png"},{"image":"data:image/png;base64,AAAA"}]})",
      &backend);
  check(response.status == 200 && backend.last_request.text == "x <|image|> y <|image|> z" &&
            backend.last_request.images == std::vector<std::string>({"/tmp/a.png", "data:image/png;base64,AAAA"}),
        "explicit multi-image placeholders keep text position and accept a following data URI");
  int calls_before = backend.multimodal_calls;
  response = post(R"({"input":[{"text":"only one placeholder <|image|>"},{"image":"/tmp/a.png"},{"image":"/tmp/b.png"}]})", &backend);
  check(response.status == 400 && contains(response.body, "placeholder") && backend.multimodal_calls == calls_before,
        "explicit placeholder count mismatch is rejected 400 before the backend");

  // Single messages group: content order defines image placeholder positions.
  backend.last_request = {};
  backend.text_calls = 0;
  backend.multimodal_calls = 0;
  backend.token_count = 531;
  response = post(
      R"({"messages":[{"role":"user","content":[{"type":"text","text":"before"},{"type":"image","image":"/tmp/a.png"},{"type":"text","text":"middle"},{"type":"image_url","image_url":{"url":"/tmp/b.png"}},{"type":"text","text":"after"}]}]})",
      &backend);
  check(response.status == 200 && backend.multimodal_calls == 1 && backend.text_calls == 0,
        "messages content image+text interleaving forms one multimodal sample");
  check(backend.last_request.text == "before <|image|> middle <|image|> after" &&
            backend.last_request.images == std::vector<std::string>({"/tmp/a.png", "/tmp/b.png"}),
        "messages content order maps text and both image sources to the canonical prompt");
  {
    std::string parse_error;
    const auto root = ghostane::json::parse(response.body, &parse_error);
    const auto *data = root ? root->find("data") : nullptr;
    check(root && data && data->array.size() == 1 && integer_is(data->array[0].find("index"), 0),
          "single messages image group returns one vector");
  }

  // Multiple messages groups: each group is one independent sample in order;
  // groups mix text-only and interleaved image documents.
  backend.text_calls = 0;
  backend.multimodal_calls = 0;
  backend.last_text.clear();
  backend.last_request = {};
  backend.token_count = 531;
  response = post(
      R"({"messages":[[{"role":"user","content":[{"type":"text","text":"before"},{"type":"image","image":"/tmp/a.png"},{"type":"text","text":"middle"},{"type":"image","image":"/tmp/b.png"},{"type":"text","text":"after"}]}],[{"role":"user","content":"plain text group"}],[{"role":"user","content":[{"type":"image","image":"/tmp/b.png"}]}]],"dimensions":128})",
      &backend);
  check(response.status == 200 && backend.multimodal_calls == 2 && backend.text_calls == 1,
        "multi-group messages evaluates three groups with two interleaved image samples and one text sample");
  {
    std::string parse_error;
    const auto root = ghostane::json::parse(response.body, &parse_error);
    const auto *data = root ? root->find("data") : nullptr;
    const auto *usage = root ? root->find("usage") : nullptr;
    check(root && data && data->array.size() == 3 && integer_is(data->array[0].find("index"), 0) &&
              integer_is(data->array[1].find("index"), 1) && integer_is(data->array[2].find("index"), 2) &&
              data->array[0].find("embedding")->array.size() == 128 && data->array[1].find("embedding")->array.size() == 128 &&
              data->array[2].find("embedding")->array.size() == 128 && usage &&
              integer_is(usage->find("prompt_tokens"), 531 * 3),
          "multi-group messages returns one indexed vector per group with summed token usage");
  }

  // Flat mixed batch: plain text strings and flat image-text objects in one ordered batch.
  backend.text_calls = 0;
  backend.multimodal_calls = 0;
  backend.seen_text_order.clear();
  backend.token_count = 9;
  response = post(
      R"({"input":["first plain", {"image":"/tmp/a.png",{"text":"caption"}},"last plain"]})", &backend);
  check(response.status == 400, "malformed object inside a mixed flat batch is rejected 400");
  response = post(
      R"({"input":["first plain",{"image":"/tmp/a.png","text":"caption"},"last plain"]})", &backend);
  check(response.status == 200 && backend.multimodal_calls == 1 && backend.text_calls == 2 &&
            backend.last_request.text == "caption <|image|>" &&
            backend.last_request.images == std::vector<std::string>({"/tmp/a.png"}),
        "flat mixed batch evaluates plain-text and flat image-text entries as independent samples in order");
  {
    std::string parse_error;
    const auto root = ghostane::json::parse(response.body, &parse_error);
    const auto *data = root ? root->find("data") : nullptr;
    check(root && data && data->array.size() == 3 && integer_is(data->array[0].find("index"), 0) &&
              integer_is(data->array[1].find("index"), 1) && integer_is(data->array[2].find("index"), 2) &&
              integer_is(root->find("usage")->find("prompt_tokens"), 27),
          "mixed flat batch returns one indexed vector per entry and usage sums all three evaluations");
  }

  // All-text flat objects form a text sample batch; media arrays remain one document.
  backend.text_calls = 0;
  backend.multimodal_calls = 0;
  response = post(R"({"input":[{"text":"alpha"},{"text":"beta"}]})", &backend);
  check(response.status == 200 && backend.text_calls == 2 && backend.multimodal_calls == 0,
        "array of text-only flat objects is an ordered text sample batch");
  // Text-only general batches keep the shared prompt_name / non-raw conflict rule.
  const int conflict_text_calls = backend.text_calls;
  for (const char *body : {R"({"input":["a plain text group",{"text":"another"}],"input_type":"query","prompt_name":"STS"})",
                           R"({"input":[{"text":"a plain text group","input_type":"query"}],"prompt_name":"STS"})"}) {
    response = post(body, &backend);
    check(response.status == 400 && contains(response.body, "cannot be combined") &&
              contains(response.body, "prompt_name") && backend.text_calls == conflict_text_calls,
          "general text batch rejects prompt_name combined with non-raw input_type before backend");
  }

  // Remote media never reaches the backend in any interleaved form.
  calls_before = backend.multimodal_calls;
  const int text_before = backend.text_calls;
  response = post(R"({"input":[{"text":"x"},{"image":"https://example.com/a.png"},{"image":"/tmp/b.png"}]})", &backend);
  check(response.status == 400 && contains(response.body, "remote") && contains(response.body, "never downloads") &&
            backend.multimodal_calls == calls_before && backend.text_calls == text_before,
        "remote URL in ordered multi-image parts is rejected 400 before evaluation");
  response = post(R"({"messages":[{"role":"user","content":[{"type":"text","text":"x"},{"type":"image","image":"http://example.com/a.png"}]}]})",
                  &backend);
  check(response.status == 400 && contains(response.body, "remote") && contains(response.body, "never downloads") &&
            backend.multimodal_calls == calls_before && backend.text_calls == text_before,
        "remote URL in messages image part is rejected 400 before evaluation");
  response = post(R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}]}]})",
                  &backend);
  check(response.status == 400 && contains(response.body, "remote") && backend.multimodal_calls == calls_before,
        "remote image_url content part is rejected 400 before evaluation");

  // Unsupported messages part types and invalid shapes stay explicit 400.
  response = post(R"({"messages":[{"role":"user","content":[{"type":"audio","audio":"/tmp/a.wav"}]}]})", &backend);
  check(response.status == 400 && contains(response.body, "unsupported content part type 'audio'"),
        "messages audio part remains explicitly rejected");
  response = post(R"({"messages":[{"role":"user","content":[{"type":"image"}]}]})", &backend);
  check(response.status == 400 && contains(response.body, "image"), "messages image part missing source is rejected");
  response = post(R"({"messages":[{"role":"user","content":[{"type":"image","image":42}]}]})", &backend);
  check(response.status == 400 && contains(response.body, "image"), "messages image part non-string source is rejected");
  response = post(R"({"messages":[{"role":"user","content":[{"type":"image","image":"/tmp/a.png","extra":1}]}]})", &backend);
  check(response.status == 400 && contains(response.body, "unknown field"), "messages image part unknown field is rejected");
  response = post(R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":42}]}]})", &backend);
  check(response.status == 400 && contains(response.body, "image_url"), "messages image_url malformed shape is rejected");

  // Task prefixes and configured prompts stay text-only for interleaved images.
  response = post(
      R"({"input":[{"text":"before"},{"image":"/tmp/a.png"},{"image":"/tmp/b.png"}],"input_type":"query"})", &backend);
  check(response.status == 400 && contains(response.body, "text-only"),
        "interleaved multi-image request with non-raw input_type is rejected");
  response = post(
      R"({"messages":[{"role":"user","content":[{"type":"image","image":"/tmp/a.png"}]}],"prompt_name":"STS"})", &backend);
  check(response.status == 400 && contains(response.body, "text-only"),
        "messages image group with prompt_name is rejected as text-only option");

  // Missing vision tower maps to 501 for multi-image/messages paths as well.
  backend.multimodal_kind = ghostane::EmbedResultKind::kNotImplemented;
  backend.multimodal_error = "image input is not available: no vision resources; text-only requests remain fully available";
  response = post(R"({"input":[{"image":"/tmp/a.png"},{"image":"/tmp/b.png"}]})", &backend);
  check(response.status == 501 && contains(response.body, "vision resources"),
        "missing vision tower maps multi-image requests to explicit HTTP 501");
  response = post(R"({"messages":[{"role":"user","content":[{"type":"image","image":"/tmp/a.png"}]}]})", &backend);
  check(response.status == 501 && contains(response.body, "vision resources"),
        "missing vision tower maps messages image requests to explicit HTTP 501");
  backend.multimodal_kind = ghostane::EmbedResultKind::kOk;
  backend.multimodal_error.clear();

  // Recovery after rejections.
  backend.multimodal_calls = 0;
  response = post(R"({"input":[{"image":"/tmp/a.png"},{"image":"/tmp/b.png"}]})", &backend);
  check(response.status == 200 && backend.multimodal_calls == 1,
        "valid multi-image request recovers after rejected requests");
}

void test_cli_mmproj() {
  std::printf("\n[CLI -mm / --mmproj]\n");
  auto short_form = ghostane::parse_cli({"-m", "/model", "-mm", "/vision.mlpackage"});
  check(short_form.ok() && short_form.options.mmproj == "/vision.mlpackage" && short_form.options.model == "/model",
        "-mm stores explicit vision package path");
  auto long_form = ghostane::parse_cli({"--model", "/model", "--mmproj", "/vision-dir"});
  check(long_form.ok() && long_form.options.mmproj == "/vision-dir", "--mmproj stores explicit path");
  auto missing = ghostane::parse_cli({"-m", "/model", "--mmproj"});
  check(!missing.ok() && contains(missing.error, "--mmproj"), "--mmproj without value is a parse error");
  auto duplicate = ghostane::parse_cli({"-m", "/model", "-mm", "/a", "--mmproj", "/b"});
  check(!duplicate.ok() && contains(duplicate.error, "mmproj"), "duplicate --mmproj is rejected");
  auto self_check = ghostane::parse_cli({"-m", "/model", "--self-check", "--mmproj", "/vision.mlpackage"});
  check(!self_check.ok() && contains(self_check.error, "serving mode"), "--mmproj is rejected outside serving mode");
  const std::string help = ghostane::help_text();
  check(contains(help, "-mm") && contains(help, "--mmproj") && contains(help, "vision"),
        "help documents -mm/--mmproj and lazy vision loading");
}

void test_resource_resolution() {
  std::printf("\n[vision resource resolution and lazy availability]\n");
  namespace fs = std::filesystem;
  const std::string base = (std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp") + std::string("/ghostane-t34-res-") +
                           std::to_string(static_cast<long long>(::getpid()));
  std::error_code ec;
  fs::remove_all(base, ec);
  fs::create_directories(base + "/model/EmbeddingGemma2Text.mlpackage", ec);
  ghostane::GemmaVisionOptions options;
  options.model_dir = base + "/model";
  ghostane::GemmaVisionResources resources;
  std::string error;
  check(ghostane::resolve_gemma_vision_resources(options, &resources, &error) && !resources.available,
        "model directory without vision package resolves to text-only availability");
  options.mmproj = base + "/missing.mlpackage";
  check(!ghostane::resolve_gemma_vision_resources(options, &resources, &error) && contains(error, "mmproj"),
        "explicit --mmproj pointing to missing path is an error");
  options.mmproj.clear();
  fs::create_directories(base + "/model/EmbeddingGemma2Vision.mlpackage/Data/com.apple.CoreML", ec);
  std::ofstream(base + "/model/EmbeddingGemma2Vision.mlpackage/Manifest.json") << "{}";
  fs::create_directories(base + "/model/EmbeddingGemma2Vision.mlpackage/Data/com.apple.CoreML/weights", ec);
  std::ofstream(base + "/model/EmbeddingGemma2Vision.mlpackage/Data/com.apple.CoreML/model.mlmodel")
      << "fixture vision_140 vision_280 functions";
  std::ofstream(base + "/model/EmbeddingGemma2Vision.mlpackage/Data/com.apple.CoreML/weights/weight.bin") << "x";
  check(ghostane::resolve_gemma_vision_resources(options, &resources, &error) && !resources.available,
        "incomplete auto-discovered vision resources (missing position table) report unavailable without error");
  std::ofstream table(base + "/model/position_embeddings.f16", std::ios::binary | std::ios::trunc);
  table.seekp(static_cast<std::streamoff>(ghostane::kGemmaVisionPositionTableBytes - 1));
  table.put('\0');
  table.close();
  check(ghostane::resolve_gemma_vision_resources(options, &resources, &error) && resources.available &&
            resources.source == "auto" &&
            resources.package_path == base + "/model/EmbeddingGemma2Vision.mlpackage" &&
            resources.position_embeddings_path == base + "/model/position_embeddings.f16",
        "complete auto-discovered resources report available with package and position paths");
  options.mmproj = base + "/model";
  ghostane::GemmaVisionResources explicit_resources;
  check(ghostane::resolve_gemma_vision_resources(options, &explicit_resources, &error) &&
            explicit_resources.available && explicit_resources.source == "explicit" &&
            explicit_resources.package_path == base + "/model/EmbeddingGemma2Vision.mlpackage",
        "--mmproj accepts a directory containing EmbeddingGemma2Vision.mlpackage");
  options.mmproj = base + "/model/EmbeddingGemma2Vision.mlpackage";
  check(ghostane::resolve_gemma_vision_resources(options, &explicit_resources, &error) &&
            explicit_resources.available && explicit_resources.source == "explicit",
        "--mmproj accepts the .mlpackage path directly");
  fs::remove_all(base, ec);
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: gemma_vision_tests <images-dir>\n");
    return 2;
  }
  const std::string images_dir = argv[1];
  test_source_classification_and_base64();
  test_decode_fixtures(images_dir);
  test_target_size_and_preprocessing(images_dir);
  test_http_multimodal_contract();
  test_interleaved_multi_image_and_messages();
  test_cli_mmproj();
  test_resource_resolution();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
