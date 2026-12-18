#include "image_decode.h"

#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

namespace ghostane {
namespace {

std::string ascii_lower(std::string value) {
  for (char &c : value) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return value;
}

bool has_prefix_case_insensitive(const std::string &value, const char *prefix) {
  const std::size_t n = std::strlen(prefix);
  if (value.size() < n) return false;
  for (std::size_t i = 0; i < n; ++i) {
    char c = value[i];
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    if (c != prefix[i]) return false;
  }
  return true;
}

bool decode_image_from_source(CGImageSourceRef source, const std::string &context, DecodedImage *out,
                              std::string *error) {
  if (source == nullptr) {
    if (error) *error = context + ": cannot open image source";
    return false;
  }
  CGImageRef image = CGImageSourceCreateImageAtIndex(source, 0, nullptr);
  if (image == nullptr) {
    if (error) *error = context + ": ImageIO could not decode the image (unsupported or corrupt media)";
    return false;
  }
  const std::size_t width = CGImageGetWidth(image);
  const std::size_t height = CGImageGetHeight(image);
  if (width == 0 || height == 0 || width > 32768 || height > 32768 || width * height > 512ull * 1024ull * 1024ull) {
    CGImageRelease(image);
    if (error) *error = context + ": image has invalid or unsupported dimensions";
    return false;
  }
  std::vector<std::uint8_t> rgba(width * height * 4, 0);
  CGColorSpaceRef color_space = CGColorSpaceCreateDeviceRGB();
  if (color_space == nullptr) {
    CGImageRelease(image);
    if (error) *error = context + ": cannot create RGB color space";
    return false;
  }
  const CGBitmapInfo bitmap_info = static_cast<CGBitmapInfo>(
      static_cast<std::uint32_t>(kCGImageAlphaPremultipliedLast) |
      static_cast<std::uint32_t>(kCGBitmapByteOrder32Big));
  CGContextRef bitmap = CGBitmapContextCreate(rgba.data(), width, height, 8, width * 4, color_space,
                                              bitmap_info);
  CGColorSpaceRelease(color_space);
  if (bitmap == nullptr) {
    CGImageRelease(image);
    if (error) *error = context + ": cannot create RGB bitmap context";
    return false;
  }
  CGContextSetRGBFillColor(bitmap, 1.0, 1.0, 1.0, 1.0);
  CGContextFillRect(bitmap, CGRectMake(0, 0, static_cast<CGFloat>(width), static_cast<CGFloat>(height)));
  CGContextSetInterpolationQuality(bitmap, kCGInterpolationNone);
  CGContextDrawImage(bitmap, CGRectMake(0, 0, static_cast<CGFloat>(width), static_cast<CGFloat>(height)), image);
  CGContextRelease(bitmap);
  CGImageRelease(image);

  out->width = static_cast<int>(width);
  out->height = static_cast<int>(height);
  out->rgb.resize(width * height * 3);
  for (std::size_t i = 0; i < width * height; ++i) {
    out->rgb[i * 3] = rgba[i * 4];
    out->rgb[i * 3 + 1] = rgba[i * 4 + 1];
    out->rgb[i * 3 + 2] = rgba[i * 4 + 2];
  }
  return true;
}

}  // namespace

bool is_remote_image_url(const std::string &source) {
  return has_prefix_case_insensitive(source, "http://") || has_prefix_case_insensitive(source, "https://");
}

ImageSourceKind classify_image_source(const std::string &source) {
  if (is_remote_image_url(source)) return ImageSourceKind::kRemoteUrl;
  // RFC 3986 scheme: ALPHA *( ALPHA / DIGIT / "+" / "-" / "." ) ":"
  if (!source.empty() && std::isalpha(static_cast<unsigned char>(source[0]))) {
    std::size_t i = 1;
    while (i < source.size()) {
      const char c = source[i];
      if (std::isalnum(static_cast<unsigned char>(c)) || c == '+' || c == '-' || c == '.') {
        ++i;
        continue;
      }
      if (c == ':') {
        const std::string scheme = ascii_lower(source.substr(0, i));
        return scheme == "data" ? ImageSourceKind::kDataUri : ImageSourceKind::kUnsupportedUri;
      }
      break;
    }
  }
  return ImageSourceKind::kLocalPath;
}

bool decode_base64(const std::string &input, std::vector<std::uint8_t> *out, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  if (input.empty()) return fail("base64 payload is empty");
  if (input.size() % 4 != 0) return fail("base64 payload length must be a multiple of 4");
  int padding = 0;
  if (input[input.size() - 1] == '=') ++padding;
  if (input[input.size() - 2] == '=') ++padding;
  if (padding > 2) return fail("base64 payload has invalid padding");
  std::vector<std::uint8_t> decoded;
  decoded.reserve(input.size() / 4 * 3);
  auto value_of = [](char c) -> int {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
  };
  for (std::size_t i = 0; i < input.size(); i += 4) {
    const bool last_group = i + 4 == input.size();
    const int a = value_of(input[i]);
    const int b = value_of(input[i + 1]);
    const bool c_pad = input[i + 2] == '=';
    const bool d_pad = input[i + 3] == '=';
    const int c = c_pad ? 0 : value_of(input[i + 2]);
    const int d = d_pad ? 0 : value_of(input[i + 3]);
    if (a < 0 || b < 0) return fail("base64 payload contains an invalid character or misplaced padding");
    if ((c_pad || d_pad) && !last_group) return fail("base64 padding is only permitted in the final group");
    if (c_pad && !d_pad) return fail("base64 padding is malformed");
    if (!c_pad && c < 0) return fail("base64 payload contains an invalid character");
    if (!d_pad && d < 0) return fail("base64 payload contains an invalid character");
    const unsigned triple = (static_cast<unsigned>(a) << 18) | (static_cast<unsigned>(b) << 12) |
                            (static_cast<unsigned>(c) << 6) | static_cast<unsigned>(d);
    decoded.push_back(static_cast<std::uint8_t>((triple >> 16) & 0xff));
    if (!c_pad) decoded.push_back(static_cast<std::uint8_t>((triple >> 8) & 0xff));
    if (!d_pad) decoded.push_back(static_cast<std::uint8_t>(triple & 0xff));
  }
  if (out) *out = std::move(decoded);
  return true;
}

bool validate_image_source_reference(const std::string &source, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  if (source.empty()) return fail("image reference is empty: provide a local file path or data:image/...;base64,... URI");
  if (source.find('\0') != std::string::npos) return fail("image reference contains a NUL byte");
  const ImageSourceKind kind = classify_image_source(source);
  if (kind == ImageSourceKind::kRemoteUrl) {
    return fail("remote image URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; "
                "provide a local image file path or data:image/...;base64,... URI");
  }
  if (kind == ImageSourceKind::kUnsupportedUri) {
    return fail("unsupported image URI scheme: only local file paths and data:image/...;base64,... data URIs are "
                "supported (HTTP 400)");
  }
  if (kind == ImageSourceKind::kLocalPath) return true;
  const std::size_t comma = source.find(',');
  if (comma == std::string::npos) return fail("malformed data URI: missing ',' separator in data:image/...;base64,...");
  const std::string header = ascii_lower(source.substr(0, comma));
  const std::string prefix = "data:image/";
  if (header.rfind(prefix, 0) != 0) {
    return fail("unsupported image data URI: expected data:image/png;base64, data:image/jpeg;base64, or "
                "data:image/webp;base64, header");
  }
  const std::size_t semicolon = header.find(';', prefix.size());
  if (semicolon == std::string::npos || header.substr(semicolon) != ";base64") {
    return fail("unsupported image data URI encoding: expected data:image/<png|jpeg|webp>;base64,<payload>");
  }
  const std::string media = header.substr(prefix.size(), semicolon - prefix.size());
  if (media != "png" && media != "jpeg" && media != "jpg" && media != "webp") {
    return fail("unsupported image media type 'image/" + media + "' in data URI; supported types are image/png, "
                "image/jpeg and image/webp");
  }
  const std::string payload = source.substr(comma + 1);
  if (payload.empty()) return fail("image data URI has an empty base64 payload");
  std::vector<std::uint8_t> decoded;
  std::string decode_error;
  if (!decode_base64(payload, &decoded, &decode_error)) {
    return fail("invalid image data URI base64 payload: " + decode_error);
  }
  return true;
}

bool decode_data_image_uri(const std::string &uri, DecodedImage *out, std::string *error) {
  if (out == nullptr) {
    if (error) *error = "image output is null";
    return false;
  }
  std::string validation_error;
  if (!validate_image_source_reference(uri, &validation_error)) {
    if (error) *error = validation_error;
    return false;
  }
  const std::size_t comma = uri.find(',');
  std::vector<std::uint8_t> bytes;
  std::string decode_error;
  if (!decode_base64(uri.substr(comma + 1), &bytes, &decode_error)) {
    if (error) *error = "invalid image data URI base64 payload: " + decode_error;
    return false;
  }
  @autoreleasepool {
    NSData *data = [NSData dataWithBytes:bytes.data() length:bytes.size()];
    if (data == nil) {
      if (error) *error = "cannot allocate image data buffer";
      return false;
    }
    CGImageSourceRef source = CGImageSourceCreateWithData((__bridge CFDataRef)data, nullptr);
    const bool ok = decode_image_from_source(source, "image data URI", out, error);
    if (source != nullptr) CFRelease(source);
    return ok;
  }
}

bool decode_image_file(const std::string &path, DecodedImage *out, std::string *error) {
  if (out == nullptr) {
    if (error) *error = "image output is null";
    return false;
  }
  std::error_code ec;
  const std::filesystem::file_status status = std::filesystem::status(path, ec);
  if (ec || !std::filesystem::is_regular_file(status)) {
    if (error) *error = "image file not found or is not a regular file: '" + path + "'";
    return false;
  }
  @autoreleasepool {
    CFURLRef url = CFURLCreateFromFileSystemRepresentation(nullptr, reinterpret_cast<const UInt8 *>(path.data()),
                                                           static_cast<CFIndex>(path.size()), false);
    if (url == nullptr) {
      if (error) *error = "cannot build local file URL for image path '" + path + "'";
      return false;
    }
    CGImageSourceRef source = CGImageSourceCreateWithURL(url, nullptr);
    CFRelease(url);
    const bool ok = decode_image_from_source(source, "image file '" + path + "'", out, error);
    if (source != nullptr) CFRelease(source);
    return ok;
  }
}

bool decode_image_source(const std::string &source, DecodedImage *out, std::string *error) {
  std::string validation_error;
  if (!validate_image_source_reference(source, &validation_error)) {
    if (error) *error = validation_error;
    return false;
  }
  if (classify_image_source(source) == ImageSourceKind::kDataUri) {
    return decode_data_image_uri(source, out, error);
  }
  return decode_image_file(source, out, error);
}

}  // namespace ghostane
