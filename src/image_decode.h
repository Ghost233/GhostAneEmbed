#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ghostane {

// Decoded RGB8 image, row-major, 3 bytes per pixel (no padding).
struct DecodedImage {
  int width = 0;
  int height = 0;
  std::vector<std::uint8_t> rgb;
};

enum class ImageSourceKind {
  kLocalPath,
  kDataUri,
  kRemoteUrl,
  kUnsupportedUri,
};

// Classifies an image reference without touching the network or filesystem.
// Remote http(s) URLs are recognized (and rejected elsewhere); data URIs,
// other URI schemes and local paths are distinguished.
ImageSourceKind classify_image_source(const std::string &source);

// Validates syntax only: rejects empty values, remote http(s) URLs and
// unsupported URI schemes, and checks the data:image/...;base64, header and
// base64 payload of data URIs. Local paths are checked by decode_image_source.
// Error messages are user-facing and never include decoded media bytes.
bool validate_image_source_reference(const std::string &source, std::string *error);

// Returns true when the string starts with http:// or https:// (case-insensitive).
bool is_remote_image_url(const std::string &source);

// Strict base64 decode (RFC 4648 alphabet, '=' padding, no whitespace).
bool decode_base64(const std::string &input, std::vector<std::uint8_t> *out, std::string *error);

// Decodes a local image file (PNG/JPEG/WebP via ImageIO/CoreGraphics).
bool decode_image_file(const std::string &path, DecodedImage *out, std::string *error);

// Decodes data:image/{png,jpeg,jpg,webp};base64,... via ImageIO/CoreGraphics.
bool decode_data_image_uri(const std::string &uri, DecodedImage *out, std::string *error);

// Decodes a validated local path or data URI. Never performs network I/O.
bool decode_image_source(const std::string &source, DecodedImage *out, std::string *error);

}  // namespace ghostane
