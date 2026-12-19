// Unit tests for T38 audio-in-video track decoding (native AudioToolbox) and
// media source validation. Uses committed local fixtures; no Core ML, no
// network and no Python.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "audio_decode.h"
#include "video_decode.h"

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
bool contains(const std::string &text, const std::string &needle) { return text.find(needle) != std::string::npos; }

std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}
std::string base64_encode(const std::string &bytes) {
  static const char *alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  std::size_t i = 0;
  while (i + 2 < bytes.size()) {
    const unsigned v = (static_cast<unsigned char>(bytes[i]) << 16) | (static_cast<unsigned char>(bytes[i + 1]) << 8) |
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
    const unsigned v = (static_cast<unsigned char>(bytes[i]) << 16) | (static_cast<unsigned char>(bytes[i + 1]) << 8);
    out.push_back(alphabet[(v >> 18) & 63]);
    out.push_back(alphabet[(v >> 12) & 63]);
    out.push_back(alphabet[(v >> 6) & 63]);
    out.push_back('=');
  }
  return out;
}
}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 3) {
    std::fprintf(stderr, "usage: shared_media_audio_decode_tests <video-with-audio.mov> <silent-video.mov>\n");
    return 2;
  }
  const std::string with_audio = argv[1];
  const std::string silent = argv[2];
  std::printf("\n[audio track from local video and data URI]\n");
  ghostane::DecodedAudio decoded;
  std::string error;
  const bool ok = ghostane::decode_video_audio_source(with_audio, &decoded, &error);
  check(ok, "audio track of local MOV fixture decodes: " + error);
  if (ok) {
    bool finite = true;
    double peak = 0.0;
    for (const float sample : decoded.samples) {
      if (!std::isfinite(sample)) finite = false;
      peak = std::max(peak, std::fabs(static_cast<double>(sample)));
    }
    check(finite && decoded.samples.size() == 32000,
          "decoded audio is 16 kHz mono float32 with exactly 32000 samples for the 2 s fixture (got " +
              std::to_string(decoded.samples.size()) + ")");
    check(peak > 0.05 && peak < 0.3, "tone fixture peak amplitude is plausible and non-silent (peak " +
                                         std::to_string(peak) + ")");
    check(decoded.source_kind == "video-path", "local video audio source kind is video-path");
    const std::string bytes = read_file(with_audio);
    const std::string uri = "data:video/quicktime;base64," + base64_encode(bytes);
    ghostane::DecodedAudio from_uri;
    std::string uri_error;
    const bool uri_ok = ghostane::decode_video_audio_source(uri, &from_uri, &uri_error);
    check(uri_ok && from_uri.samples.size() == decoded.samples.size() && from_uri.source_kind == "video-data-uri" &&
              from_uri.samples == decoded.samples,
          "data:video/quicktime;base64 audio track decodes to identical samples offline: " + uri_error);
  }
  std::printf("\n[missing audio track and invalid references]\n");
  ghostane::DecodedAudio missing_track;
  error.clear();
  check(!ghostane::decode_video_audio_source(silent, &missing_track, &error) &&
            (contains(error, "audio track") || contains(error, "open media") || contains(error, "cannot open")),
        "silent video without audio track is rejected with explicit diagnostic: " + error);
  error.clear();
  check(!ghostane::decode_video_audio_source("http://example.com/a.mov", &missing_track, &error) &&
            contains(error, "remote") && contains(error, "never downloads"),
        "remote video URL audio track is rejected without network access");
  error.clear();
  check(!ghostane::decode_video_audio_source("file:///tmp/a.mov", &missing_track, &error) && contains(error, "scheme"),
        "file:// video URI is rejected as unsupported scheme");
  error.clear();
  check(!ghostane::decode_video_audio_source("/tmp/ghostane-t38-missing-video.mov", &missing_track, &error) &&
            contains(error, "not found"),
        "missing local video file is rejected as not found");
  error.clear();
  check(!ghostane::decode_video_audio_source(with_audio, nullptr, &error), "null output is rejected");
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
