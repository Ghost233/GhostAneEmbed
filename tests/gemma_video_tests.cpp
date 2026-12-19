// T37 Gemma video unit tests: source validation, official sampling rules,
// vision_140 preprocessing budget and the flat /v1/embeddings video contract.
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "embedding_http.h"
#include "gemma_vision.h"
#include "json.h"
#include "model_metadata.h"
#include "video_decode.h"

namespace {

int failures = 0;
int checks = 0;

void check(bool condition, const std::string &what) {
  ++checks;
  if (!condition) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
  }
}

bool contains(const std::string &haystack, const std::string &needle) {
  return haystack.find(needle) != std::string::npos;
}

bool equal_indices(const std::vector<int> &actual, const std::vector<int> &expected) {
  if (actual != expected) {
    std::fprintf(stderr, "  actual:");
    for (int value : actual) std::fprintf(stderr, " %d", value);
    std::fprintf(stderr, "\n  expected:");
    for (int value : expected) std::fprintf(stderr, " %d", value);
    std::fprintf(stderr, "\n");
    return false;
  }
  return true;
}

std::string base64_encode(const std::string &input) {
  static const char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  std::size_t i = 0;
  while (i + 2 < input.size()) {
    const unsigned int value = (static_cast<unsigned char>(input[i]) << 16) |
                               (static_cast<unsigned char>(input[i + 1]) << 8) |
                               static_cast<unsigned char>(input[i + 2]);
    out.push_back(alphabet[(value >> 18) & 63]);
    out.push_back(alphabet[(value >> 12) & 63]);
    out.push_back(alphabet[(value >> 6) & 63]);
    out.push_back(alphabet[value & 63]);
    i += 3;
  }
  const std::size_t rest = input.size() - i;
  if (rest == 1) {
    const unsigned int value = static_cast<unsigned char>(input[i]) << 16;
    out.push_back(alphabet[(value >> 18) & 63]);
    out.push_back(alphabet[(value >> 12) & 63]);
    out.push_back('=');
    out.push_back('=');
  } else if (rest == 2) {
    const unsigned int value = (static_cast<unsigned char>(input[i]) << 16) |
                               (static_cast<unsigned char>(input[i + 1]) << 8);
    out.push_back(alphabet[(value >> 18) & 63]);
    out.push_back(alphabet[(value >> 12) & 63]);
    out.push_back(alphabet[(value >> 6) & 63]);
    out.push_back('=');
  }
  return out;
}

void test_video_source_validation() {
  std::printf("\n[video source validation and offline diagnostics]\n");
  check(ghostane::classify_video_source("https://example.com/a.mp4") == ghostane::VideoSourceKind::kRemoteUrl,
        "https video URL detected as remote");
  check(ghostane::classify_video_source("HTTP://example.com/a.mp4") == ghostane::VideoSourceKind::kRemoteUrl,
        "HTTP remote URL detected case-insensitively");
  check(ghostane::classify_video_source("file:///tmp/a.mp4") == ghostane::VideoSourceKind::kUnsupportedUri,
        "file:// video scheme is unsupported");
  check(ghostane::classify_video_source("data:video/mp4;base64,AAAA") == ghostane::VideoSourceKind::kDataUri,
        "data:video URI is classified as data URI");
  check(ghostane::classify_video_source("/tmp/a.mp4") == ghostane::VideoSourceKind::kLocalPath,
        "local movie path is local");

  std::string error;
  for (const char *url : {"http://example.com/a.mp4", "https://example.com/a.mp4"}) {
    error.clear();
    check(!ghostane::validate_video_source_reference(url, &error) && contains(error, "remote") &&
              contains(error, "never downloads remote media"),
          std::string("remote video URL rejected without download: ") + url);
  }
  error.clear();
  check(!ghostane::validate_video_source_reference("file:///tmp/a.mp4", &error) && contains(error, "scheme"),
        "file:// video source rejected as unsupported scheme");
  error.clear();
  check(!ghostane::validate_video_source_reference("", &error), "empty video reference rejected");
  error.clear();
  check(!ghostane::validate_video_source_reference(std::string("/tmp/a\0.mp4", 11), &error), "NUL video reference rejected");
  error.clear();
  check(ghostane::validate_video_source_reference("/tmp/not-checked-by-syntax.mp4", &error),
        "local video path passes syntax validation");
  for (const char *media : {"mp4", "mov", "quicktime", "m4v"}) {
    error.clear();
    check(ghostane::validate_video_source_reference(std::string("data:video/") + media + ";base64,AAAA", &error),
          std::string("data:video/") + media + ";base64 accepted");
  }
  error.clear();
  check(!ghostane::validate_video_source_reference("data:video/webm;base64,AAAA", &error) &&
            contains(error, "video"),
        "unsupported video data media type rejected");
  error.clear();
  check(!ghostane::validate_video_source_reference("data:video/mp4;base64,***", &error) &&
            contains(error, "base64"),
        "invalid video data base64 rejected");

  ghostane::DecodedVideo decoded;
  error.clear();
  check(!ghostane::decode_video_source("/tmp/ghostane-t37-definitely-missing.mp4", &decoded, &error) &&
            contains(error, "video"),
        "missing local video reports explicit video diagnostic");
  error.clear();
  check(!ghostane::decode_video_source("data:video/mp4;base64," + base64_encode("not a video"), &decoded, &error) &&
            contains(error, "video"),
        "corrupt video data reports explicit video diagnostic");

  // A corrupt local file must be rejected by the native decoder, not crash.
  const std::string temp_root = std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp";
  const std::string corrupt = temp_root + "/ghostane-t37-corrupt-" + std::to_string(static_cast<long long>(::getpid())) + ".mp4";
  {
    std::ofstream out(corrupt, std::ios::binary);
    out << "this is not a valid video file";
  }
  error.clear();
  check(!ghostane::decode_video_source(corrupt, &decoded, &error) && contains(error, "video"),
        "corrupt local video rejected by AVFoundation with explicit diagnostic");
  std::error_code ec;
  std::filesystem::remove(corrupt, ec);
}

void test_model_sampling_rules() {
  std::printf("\n[official EmbeddingGemma2 video sampling rules]\n");
  check(ghostane::kGemmaVideoSamplingFps == 1.0, "official video sampling fps is 1");
  check(ghostane::kGemmaVideoMaxFrames == 32, "official max_frames is 32");
  check(ghostane::kGemmaVideoMaxSoftTokens == 140, "official video visual budget is 140 soft tokens per frame");
  check(std::string(ghostane::kGemmaVideoVisionFunctionName) == "vision_140", "video uses vision_140 function");

  std::vector<int> indices;
  std::string error;
  check(ghostane::gemma_video_sample_indices(72, 30.0, 2.4, &indices, &error) && equal_indices(indices, {0, 30}),
        "2.4 s at 30 fps samples frames 0 and 30 at 1 fps");
  check(ghostane::gemma_video_sample_indices(18, 30.0, 0.6, &indices, &error) && equal_indices(indices, {0}),
        "shorter than 1 s still samples frame 0 (num_sampled clamped to 1)");
  check(ghostane::gemma_video_sample_indices(126, 30.0, 4.2, &indices, &error) &&
            equal_indices(indices, {0, 30, 60, 90}),
        "4.2 s at 30 fps samples four frames 0,30,60,90");
  check(ghostane::gemma_video_sample_indices(320, 10.0, 32.0, &indices, &error) && indices.size() == 32 &&
            indices.front() == 0 && indices.back() == 310,
        "32-fps-sampled frames at max_frames boundary are not re-sampled");

  const std::vector<int> expected_long = {0,  5,  10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75,
                                          80, 85, 90, 95, 100, 105, 110, 115, 120, 125, 130, 135, 140, 145, 150, 160};
  check(ghostane::gemma_video_sample_indices(165, 5.0, 33.0, &indices, &error) && equal_indices(indices, expected_long),
        "33 s at 5 fps initially samples 33 frames then uniformly overflows to 32 (skips 155, keeps 160)");
  check(ghostane::gemma_video_sample_indices(40, 10.0, 4.0, &indices, &error) && equal_indices(indices, {0, 10, 20, 30}),
        "4 s at 10 fps samples 0,10,20,30");

  error.clear();
  check(!ghostane::gemma_video_sample_indices(0, 30.0, 2.0, &indices, &error), "zero total frames rejected");
  error.clear();
  check(!ghostane::gemma_video_sample_indices(72, 0.0, 2.0, &indices, &error), "zero source fps rejected");
  error.clear();
  check(!ghostane::gemma_video_sample_indices(72, 30.0, -1.0, &indices, &error), "negative duration rejected");
}

void test_video_vision_budget_and_preprocessing() {
  std::printf("\n[vision_140 video target sizes and preprocessing]\n");
  check(ghostane::kGemmaVisionVideoMaxSoftTokens == 140, "video vision budget constant is 140");
  check(ghostane::kGemmaVisionVideoMaxPatches == 1260, "video vision patch cap is 1260");
  check(std::string(ghostane::kGemmaVisionVideoFunctionName) == "vision_140", "video vision function name is vision_140");

  struct SizeCase {
    int width;
    int height;
    int target_width;
    int target_height;
    int cols;
    int rows;
    int soft_tokens;
  };
  const SizeCase cases[] = {
      {160, 96, 720, 432, 45, 27, 135},
      {320, 180, 720, 384, 45, 24, 120},
      {96, 96, 528, 528, 33, 33, 121},
      {64, 64, 528, 528, 33, 33, 121},
  };
  for (const SizeCase &c : cases) {
    int target_w = 0;
    int target_h = 0;
    std::string error;
    const bool ok = ghostane::gemma_vision_target_size_for_budget(c.width, c.height, 140, &target_w, &target_h, &error);
    check(ok && target_w == c.target_width && target_h == c.target_height,
          "vision_140 target size for " + std::to_string(c.width) + "x" + std::to_string(c.height) + " is " +
              std::to_string(c.target_width) + "x" + std::to_string(c.target_height) +
              (ok ? "" : ": " + error));
    ghostane::DecodedImage image;
    image.width = c.width;
    image.height = c.height;
    image.rgb.assign(static_cast<std::size_t>(c.width) * c.height * 3, 128);
    ghostane::GemmaVisionPreparedInputs prepared;
    error.clear();
    const bool prepared_ok = ghostane::prepare_gemma_vision_inputs_for_budget(image, nullptr, 140, &prepared, &error);
    check(prepared_ok, "prepare vision_140 inputs for " + std::to_string(c.width) + "x" + std::to_string(c.height) +
                           (prepared_ok ? "" : ": " + error));
    if (!prepared_ok) continue;
    check(prepared.resized_width == c.target_width && prepared.resized_height == c.target_height &&
              prepared.patch_cols == c.cols && prepared.patch_rows == c.rows && prepared.valid_patches == c.cols * c.rows &&
              prepared.soft_tokens == c.soft_tokens,
          "vision_140 grid and soft token count match official (" + std::to_string(c.soft_tokens) + "/frame)");
    check(prepared.patches.size() == static_cast<std::size_t>(ghostane::kGemmaVisionVideoMaxPatches) * 768 &&
              prepared.positions.size() == static_cast<std::size_t>(ghostane::kGemmaVisionVideoMaxPatches) * 2 &&
              prepared.position_embeddings.size() == static_cast<std::size_t>(ghostane::kGemmaVisionVideoMaxPatches) * 768 &&
              prepared.valid.size() == static_cast<std::size_t>(ghostane::kGemmaVisionVideoMaxPatches) &&
              prepared.pool.size() == static_cast<std::size_t>(140) * ghostane::kGemmaVisionVideoMaxPatches,
          "vision_140 input buffers use 1260-patch / 140-token 140-budget shapes");
    bool positions_ok = true;
    for (int p = 0; p < prepared.valid_patches; ++p) {
      if (prepared.positions[static_cast<std::size_t>(p) * 2] != static_cast<float>(p % c.cols) ||
          prepared.positions[static_cast<std::size_t>(p) * 2 + 1] != static_cast<float>(p / c.cols)) {
        positions_ok = false;
        break;
      }
    }
    check(positions_ok, "vision_140 patch positions are (x=column,y=row)");
    bool padding_ok = true;
    for (int p = prepared.valid_patches; p < ghostane::kGemmaVisionVideoMaxPatches; ++p) {
      if (prepared.valid[static_cast<std::size_t>(p)] != 0.0f ||
          prepared.positions[static_cast<std::size_t>(p) * 2] != -1.0f ||
          prepared.positions[static_cast<std::size_t>(p) * 2 + 1] != -1.0f) {
        padding_ok = false;
        break;
      }
    }
    check(padding_ok, "vision_140 padding positions are (-1,-1) and invalid");
    bool pool_ok = true;
    for (int token = 0; token < prepared.soft_tokens; ++token) {
      float sum = 0.0f;
      for (int p = 0; p < ghostane::kGemmaVisionVideoMaxPatches; ++p) {
        sum += prepared.pool[static_cast<std::size_t>(token) * ghostane::kGemmaVisionVideoMaxPatches + p];
      }
      if (sum < 0.999f || sum > 1.001f) pool_ok = false;
    }
    check(pool_ok, "vision_140 pooling matrix rows sum to 1 for real soft tokens");
  }
  int target_w = 0;
  int target_h = 0;
  std::string error;
  check(!ghostane::gemma_vision_target_size_for_budget(96, 96, 100, &target_w, &target_h, &error),
        "unsupported vision soft-token budget is rejected");
}

class FakeVideoBackend : public ghostane::EmbeddingBackend {
 public:
  const std::string &model_name() const override { return name; }
  const ghostane::ModelMetadata &metadata() const override { return metadata_; }
  ghostane::EmbedResultKind embed_raw_text(const std::string &text, ghostane::EmbeddingVector *out,
                                           std::string *error) const override {
    ++text_calls;
    last_text = text;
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
    out->token_count = 268;
  }
  std::string name = "embeddinggemma-2";
  ghostane::ModelMetadata metadata_;
  mutable int text_calls = 0;
  mutable int multimodal_calls = 0;
  mutable std::string last_text;
  mutable ghostane::MultimodalRequest last_request;
  ghostane::EmbedResultKind text_kind = ghostane::EmbedResultKind::kOk;
  std::string text_error = "text rejected";
  ghostane::EmbedResultKind multimodal_kind = ghostane::EmbedResultKind::kOk;
  std::string multimodal_error = "video rejected";
};

ghostane::HttpResponse post(const std::string &body, const FakeVideoBackend *backend) {
  ghostane::HttpRequest request;
  request.method = "POST";
  request.target = "/v1/embeddings";
  request.body = body;
  auto response = ghostane::handle_embedding_request(request, backend, ghostane::ReadinessState::kReady);
  return response.value_or(ghostane::HttpResponse{0, "", ""});
}

void test_http_video_contract() {
  std::printf("\n[flat video / video+text HTTP request contract]\n");
  FakeVideoBackend backend;
  backend.metadata_.modalities = {"text", "image", "video"};

  auto response = post(R"({"input":{"video":"/tmp/clip.mp4"}})", &backend);
  check(response.status == 200 && backend.multimodal_calls == 1, "flat video object calls multimodal backend");
  check(backend.last_request.video == "/tmp/clip.mp4" && backend.last_request.image.empty() &&
            backend.last_request.text == "<|video|>",
        "video-only input uses bare <|video|> prompt");

  response = post(R"({"input":{"text":"a red square","video":"/tmp/clip.mp4"}})", &backend);
  check(response.status == 200 && backend.last_request.video == "/tmp/clip.mp4" &&
            backend.last_request.text == "a red square <|video|>",
        "flat text+video appends <|video|> placeholder after text");

  response = post(R"({"input":{"text":"prefix <|video|> suffix","video":"/tmp/clip.mp4"}})", &backend);
  check(response.status == 200 && backend.last_request.text == "prefix <|video|> suffix",
        "explicit <|video|> placeholder position is preserved");

  response = post(R"({"input":[{"text":"before"},{"video":"/tmp/clip.mp4"},{"text":"after"}]})", &backend);
  check(response.status == 200 && backend.last_request.text == "before <|video|> after",
        "ordered flat parts preserve the video position between text parts");

  response = post(R"({"input":{"video":"/tmp/clip.mp4","use_audio_in_video":false}})", &backend);
  check(response.status == 200 && backend.last_request.video == "/tmp/clip.mp4",
        "use_audio_in_video=false is accepted as visual-only video");

  response = post(R"({"input":{"video":"data:video/mp4;base64,AAAA"}})", &backend);
  check(response.status == 200 && backend.last_request.video == "data:video/mp4;base64,AAAA",
        "data:video/...;base64 URI is forwarded to backend");

  response = post(R"({"input":{"video":"/tmp/clip.mp4"},"dimensions":128})", &backend);
  check(response.status == 200 && contains(response.body, "\"dimensions\":128"),
        "video request supports MRL dimensions");

  // Rejections must happen before the backend is invoked.
  int calls_before = backend.multimodal_calls;
  for (const char *url : {"http://example.com/a.mp4", "https://example.com/a.mp4"}) {
    response = post(std::string(R"({"input":{"video":")") + url + R"("}})", &backend);
    check(response.status == 400 && contains(response.body, "remote") && contains(response.body, "400"),
          std::string("remote video URL rejected with HTTP 400: ") + url);
  }
  check(backend.multimodal_calls == calls_before, "remote video URLs never reach the backend");

  response = post(R"({"input":{"video":"file:///tmp/a.mp4"}})", &backend);
  check(response.status == 400 && contains(response.body, "scheme"), "file:// video URI rejected as unsupported scheme");
  response = post(R"({"input":{"video":""}})", &backend);
  check(response.status == 400, "empty video string rejected");
  response = post(R"({"input":{"video":42}})", &backend);
  check(response.status == 400, "non-string video field rejected");
  response = post(R"({"input":{"video":["/tmp/a.mp4","/tmp/b.mp4"]}})", &backend);
  check(response.status == 400 && contains(response.body, "video"), "array-valued video field rejected");
  response = post(R"({"input":[{"video":"/tmp/a.mp4"},{"video":"/tmp/b.mp4"}]})", &backend);
  check(response.status == 400 && contains(response.body, "multiple videos"), "multiple videos across parts rejected");
  // T38: mixed modalities in one flat sample share the same prompt/context.
  response = post(R"({"input":{"image":"/tmp/a.png","video":"/tmp/a.mp4"}})", &backend);
  check(response.status == 200 && backend.last_request.text == "<|image|> <|video|>" &&
            backend.last_request.image == "/tmp/a.png" && backend.last_request.video == "/tmp/a.mp4" &&
            backend.last_request.media.size() == 2 &&
            backend.last_request.media[0].kind == ghostane::MultimodalMediaKind::kImage &&
            backend.last_request.media[1].kind == ghostane::MultimodalMediaKind::kVideo,
        "image+video mix is accepted in one flat shared-context sample");
  response = post(R"({"input":[{"image":"/tmp/a.png"},{"text":"between"},{"video":"/tmp/a.mp4"}]})", &backend);
  check(response.status == 200 && backend.last_request.text == "<|image|> between <|video|>",
        "image and video across ordered parts preserve shared prompt order");
  response = post(R"({"input":{"audio":"/tmp/a.wav","video":"/tmp/a.mp4"}})", &backend);
  check(response.status == 200 && backend.last_request.text == "<|audio|> <|video|>" &&
            backend.last_request.audio == "/tmp/a.wav" && backend.last_request.video == "/tmp/a.mp4" &&
            backend.last_request.media.size() == 2,
        "audio+video mix is accepted in one shared-context sample");
  response = post(R"({"input":[{"audio":"/tmp/a.wav"},{"text":"then"},{"video":"/tmp/a.mp4"}]})", &backend);
  check(response.status == 200 && backend.last_request.text == "<|audio|> then <|video|>",
        "audio and video across ordered parts preserve shared prompt order");
  response = post(R"({"input":{"video":"/tmp/clip.mp4","use_audio_in_video":true}})", &backend);
  check(response.status == 200 && backend.last_request.text == "<|video|> <|audio|>" &&
            backend.last_request.video == "/tmp/clip.mp4" && backend.last_request.audio.empty() &&
            backend.last_request.media.size() == 2 &&
            backend.last_request.media[0].kind == ghostane::MultimodalMediaKind::kVideo &&
            backend.last_request.media[1].kind == ghostane::MultimodalMediaKind::kAudioInVideo &&
            backend.last_request.media[1].source == "/tmp/clip.mp4",
        "use_audio_in_video=true pairs the video with its audio track in one shared prompt");
  response = post(R"({"input":{"text":"<|video|> then <|audio|>","video":"/tmp/clip.mp4","use_audio_in_video":true}})", &backend);
  check(response.status == 200 && backend.last_request.text == "<|video|> then <|audio|>",
        "use_audio_in_video=true preserves explicit video/audio placeholder positions");
  response = post(R"({"input":{"audio":"/tmp/a.wav","video":"/tmp/clip.mp4","use_audio_in_video":true}})", &backend);
  check(response.status == 400 && contains(response.body, "use_audio_in_video") && contains(response.body, "audio"),
        "use_audio_in_video=true with a separate audio field is rejected explicitly");
  calls_before = backend.multimodal_calls;
  response = post(R"({"input":{"use_audio_in_video":false}})", &backend);
  check(response.status == 400, "use_audio_in_video without video is rejected");
  response = post(R"({"input":{"video":"/tmp/clip.mp4","use_audio_in_video":"no"}})", &backend);
  check(response.status == 400, "non-boolean use_audio_in_video rejected");
  response = post(R"({"input":{"text":"hi","bogus":1}})", &backend);
  check(response.status == 400 && contains(response.body, "unknown field"), "unknown flat field rejected");
  check(backend.multimodal_calls == calls_before, "all malformed requests after the mixed cases were rejected before the backend");

  backend.multimodal_kind = ghostane::EmbedResultKind::kNotImplemented;
  backend.multimodal_error = "video input is not available: this model instance has no vision resources";
  response = post(R"({"input":{"video":"/tmp/clip.mp4"}})", &backend);
  check(response.status == 501 && contains(response.body, "video input is not available"),
        "missing vision capability maps video request to explicit 501");
  backend.multimodal_kind = ghostane::EmbedResultKind::kRejected;
  backend.multimodal_error = "video input rejected: video file not found";
  response = post(R"({"input":{"video":"/tmp/missing.mp4"}})", &backend);
  check(response.status == 400 && contains(response.body, "video file not found"),
        "invalid local video maps to explicit 400 diagnostic");
  backend.multimodal_kind = ghostane::EmbedResultKind::kOk;
  backend.multimodal_error.clear();
  response = post(R"({"input":{"video":"/tmp/clip.mp4"}})", &backend);
  check(response.status == 200, "valid video request recovers after rejected requests");

  backend.last_request = {};
  const int text_before = backend.text_calls;
  response = post(R"({"input":"hello world"})", &backend);
  check(response.status == 200 && backend.text_calls == text_before + 1 && backend.last_request.video.empty(),
        "plain string input still uses raw text path");
}

}  // namespace

int main() {
  test_video_source_validation();
  test_model_sampling_rules();
  test_video_vision_budget_and_preprocessing();
  test_http_video_contract();
  std::printf("\n%d checks, %d failures\n", checks, failures);
  return failures == 0 ? 0 : 1;
}
