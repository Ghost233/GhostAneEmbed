#include "video_decode.h"

#include "audio_decode.h"
#include "wemm_video.h"

#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>

#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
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

std::string ns_error(NSError *error) {
  if (error == nil) return "unknown error";
  const char *description = error.localizedDescription.UTF8String;
  const char *domain = error.domain.UTF8String;
  char suffix[96];
  std::snprintf(suffix, sizeof(suffix), " (%s code %ld)", domain ? domain : "?", static_cast<long>(error.code));
  return std::string(description ? description : "error") + suffix;
}

struct TempFile {
  std::string path;
  ~TempFile() {
    if (!path.empty()) {
      std::error_code ec;
      std::filesystem::remove(path, ec);
    }
  }
};

bool write_temp_video(const std::vector<std::uint8_t> &bytes, const std::string &suffix, TempFile *temp,
                      std::string *error) {
  std::error_code ec;
  const std::filesystem::path dir = std::filesystem::temp_directory_path(ec);
  if (ec) {
    if (error) *error = "cannot resolve temporary directory for video data URI: " + ec.message();
    return false;
  }
  std::string pattern = (dir / "ghostane-video-XXXXXX").string();
  std::vector<char> buffer(pattern.begin(), pattern.end());
  buffer.push_back('\0');
  const int fd = ::mkstemp(buffer.data());
  if (fd < 0) {
    if (error) *error = std::string("cannot stage video data URI in temporary directory: ") + std::strerror(errno);
    return false;
  }
  temp->path.assign(buffer.data());
  std::size_t written = 0;
  while (written < bytes.size()) {
    const ssize_t result = ::write(fd, bytes.data() + written, bytes.size() - written);
    if (result < 0) {
      if (errno == EINTR) continue;
      const std::string write_error = std::strerror(errno);
      ::close(fd);
      if (error) *error = "cannot write temporary video data URI file: " + write_error;
      return false;
    }
    written += static_cast<std::size_t>(result);
  }
  if (::close(fd) != 0) {
    if (error) *error = std::string("cannot close temporary video data URI file: ") + std::strerror(errno);
    return false;
  }
  if (!suffix.empty()) {
    // AVFoundation identifies the container from the path extension; rename
    // the mkstemp file to a TMPDIR path with the data URI's video extension.
    const std::string renamed = temp->path + suffix;
    if (::rename(temp->path.c_str(), renamed.c_str()) != 0) {
      if (error) *error = std::string("cannot name temporary video data URI file: ") + std::strerror(errno);
      return false;
    }
    temp->path = renamed;
  }
  return true;
}

bool convert_pixel_buffer(CVPixelBufferRef pixel_buffer, DecodedImage *out, std::string *error) {
  if (pixel_buffer == nullptr) {
    if (error) *error = "video decoder returned a sample without a pixel buffer";
    return false;
  }
  if (CVPixelBufferLockBaseAddress(pixel_buffer, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) {
    if (error) *error = "cannot lock decoded video pixel buffer";
    return false;
  }
  const std::size_t width = CVPixelBufferGetWidth(pixel_buffer);
  const std::size_t height = CVPixelBufferGetHeight(pixel_buffer);
  const std::size_t stride = CVPixelBufferGetBytesPerRow(pixel_buffer);
  const auto *base = static_cast<const std::uint8_t *>(CVPixelBufferGetBaseAddress(pixel_buffer));
  if (width == 0 || height == 0 || width > 32768 || height > 32768 || width * height > 512ull * 1024ull * 1024ull ||
      base == nullptr || stride < width * 4) {
    CVPixelBufferUnlockBaseAddress(pixel_buffer, kCVPixelBufferLock_ReadOnly);
    if (error) *error = "decoded video frame has invalid dimensions or pixel layout";
    return false;
  }
  if (CVPixelBufferGetPixelFormatType(pixel_buffer) != kCVPixelFormatType_32BGRA) {
    CVPixelBufferUnlockBaseAddress(pixel_buffer, kCVPixelBufferLock_ReadOnly);
    if (error) *error = "decoded video frame is not in 32BGRA pixel format";
    return false;
  }
  DecodedImage frame;
  frame.width = static_cast<int>(width);
  frame.height = static_cast<int>(height);
  frame.rgb.resize(width * height * 3);
  for (std::size_t y = 0; y < height; ++y) {
    const std::uint8_t *source = base + y * stride;
    std::uint8_t *destination = frame.rgb.data() + y * width * 3;
    for (std::size_t x = 0; x < width; ++x) {
      destination[x * 3] = source[x * 4 + 2];
      destination[x * 3 + 1] = source[x * 4 + 1];
      destination[x * 3 + 2] = source[x * 4];
    }
  }
  CVPixelBufferUnlockBaseAddress(pixel_buffer, kCVPixelBufferLock_ReadOnly);
  *out = std::move(frame);
  return true;
}

// T54h: 8-bit H.264 4:4:4 limited-range BT.601 video decoded as AVFoundation
// 444v bi-planar YUV planes is bit-identical to FFmpeg's yuv444p planes. The
// fixed-point BT.601 matrix below matches FFmpeg/swscale's RGB24 output exactly
// for these fixtures, avoiding VideoToolbox's biased BGRA YUV conversion that
// the 24-block 2B vision tower amplifies. Other codecs/chroma layouts keep the
// existing BGRA path.
bool convert_pixel_buffer_yuv444(CVPixelBufferRef pixel_buffer, DecodedImage *out, std::string *error) {
  if (pixel_buffer == nullptr) {
    if (error) *error = "video decoder returned a sample without a pixel buffer";
    return false;
  }
  if (CVPixelBufferGetPixelFormatType(pixel_buffer) != kCVPixelFormatType_444YpCbCr8BiPlanarVideoRange) {
    if (error) *error = "decoded video frame is not in 444v YUV format";
    return false;
  }
  if (CVPixelBufferLockBaseAddress(pixel_buffer, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) {
    if (error) *error = "cannot lock decoded YUV pixel buffer";
    return false;
  }
  const std::size_t width = CVPixelBufferGetWidth(pixel_buffer);
  const std::size_t height = CVPixelBufferGetHeight(pixel_buffer);
  const std::size_t planes = CVPixelBufferGetPlaneCount(pixel_buffer);
  if (width == 0 || height == 0 || width > 32768 || height > 32768 || width * height > 512ull * 1024ull * 1024ull ||
      planes != 2) {
    CVPixelBufferUnlockBaseAddress(pixel_buffer, kCVPixelBufferLock_ReadOnly);
    if (error) *error = "decoded YUV frame has invalid dimensions or plane layout";
    return false;
  }
  const std::uint8_t *y_plane = static_cast<const std::uint8_t *>(CVPixelBufferGetBaseAddressOfPlane(pixel_buffer, 0));
  const std::uint8_t *uv_plane = static_cast<const std::uint8_t *>(CVPixelBufferGetBaseAddressOfPlane(pixel_buffer, 1));
  const std::size_t y_stride = CVPixelBufferGetBytesPerRowOfPlane(pixel_buffer, 0);
  const std::size_t uv_stride = CVPixelBufferGetBytesPerRowOfPlane(pixel_buffer, 1);
  if (y_plane == nullptr || uv_plane == nullptr || y_stride < width || uv_stride < width * 2) {
    CVPixelBufferUnlockBaseAddress(pixel_buffer, kCVPixelBufferLock_ReadOnly);
    if (error) *error = "decoded YUV frame has invalid plane stride";
    return false;
  }
  DecodedImage frame;
  frame.width = static_cast<int>(width);
  frame.height = static_cast<int>(height);
  frame.rgb.resize(width * height * 3);
  for (std::size_t y = 0; y < height; ++y) {
    const std::uint8_t *y_row = y_plane + y * y_stride;
    const std::uint8_t *uv_row = uv_plane + y * uv_stride;
    std::uint8_t *destination = frame.rgb.data() + y * width * 3;
    for (std::size_t x = 0; x < width; ++x) {
      const int luma = static_cast<int>(y_row[x]) - 16;
      const int cb = static_cast<int>(uv_row[2 * x]) - 128;
      const int cr = static_cast<int>(uv_row[2 * x + 1]) - 128;
      const int r = (76312 * luma + 104600 * cr + 32768) >> 16;
      const int g = (76312 * luma - 25672 * cb - 53280 * cr + 32768) >> 16;
      const int b = (76312 * luma + 132200 * cb + 32768) >> 16;
      destination[x * 3] = static_cast<std::uint8_t>(std::min(255, std::max(0, r)));
      destination[x * 3 + 1] = static_cast<std::uint8_t>(std::min(255, std::max(0, g)));
      destination[x * 3 + 2] = static_cast<std::uint8_t>(std::min(255, std::max(0, b)));
    }
  }
  CVPixelBufferUnlockBaseAddress(pixel_buffer, kCVPixelBufferLock_ReadOnly);
  *out = std::move(frame);
  return true;
}

bool read_h264_ue(const std::vector<std::uint8_t> &rbsp, std::size_t *bit, std::uint32_t *value) {
  std::size_t zeros = 0;
  while (true) {
    if (*bit >= rbsp.size() * 8) return false;
    const std::uint8_t current = (rbsp[*bit / 8] >> (7 - (*bit % 8))) & 1;
    ++(*bit);
    if (current == 1) break;
    if (++zeros > 31) return false;
  }
  std::uint32_t suffix = 0;
  for (std::size_t i = 0; i < zeros; ++i) {
    if (*bit >= rbsp.size() * 8) return false;
    suffix = (suffix << 1) | ((rbsp[*bit / 8] >> (7 - (*bit % 8))) & 1);
    ++(*bit);
  }
  *value = ((1u << zeros) - 1u) + suffix;
  return true;
}

bool avcc_is_h264_444_8bit_limited_bt601(NSDictionary *extensions) {
  if (extensions == nil) return false;
  id depth = extensions[@"Depth"];
  if ([depth isKindOfClass:[NSNumber class]] && [depth intValue] != 24) return false;
  id full_range = extensions[@"FullRangeVideo"];
  if ([full_range isKindOfClass:[NSNumber class]] && [full_range intValue] != 0) return false;
  id matrix = extensions[@"CVImageBufferYCbCrMatrix"];
  if (matrix != nil && !([matrix isKindOfClass:[NSString class]] &&
                         [matrix isEqualToString:@"ITU_R_601_4"])) return false;
  id atoms = extensions[@"SampleDescriptionExtensionAtoms"];
  if (![atoms isKindOfClass:[NSDictionary class]]) return false;
  id avcc_value = ((NSDictionary *)atoms)[@"avcC"];
  if (![avcc_value isKindOfClass:[NSData class]]) return false;
  NSData *avcc = (NSData *)avcc_value;
  if (avcc.length < 8) return false;
  const std::uint8_t *bytes = static_cast<const std::uint8_t *>(avcc.bytes);
  const std::size_t length = avcc.length;
  std::size_t pos = 5;
  const int num_sps = bytes[pos++] & 0x1f;
  for (int i = 0; i < num_sps; ++i) {
    if (pos + 2 > length) return false;
    const std::size_t sps_length = (static_cast<std::size_t>(bytes[pos]) << 8) | bytes[pos + 1];
    pos += 2;
    if (sps_length == 0 || pos + sps_length > length || sps_length > 1024) return false;
    std::vector<std::uint8_t> rbsp;
    rbsp.reserve(sps_length);
    int zeros = 0;
    for (std::size_t j = 0; j < sps_length; ++j) {
      const std::uint8_t value = bytes[pos + j];
      if (zeros >= 2 && value == 3) { zeros = 0; continue; }
      rbsp.push_back(value);
      zeros = value == 0 ? zeros + 1 : 0;
    }
    pos += sps_length;
    if (rbsp.size() < 4) return false;
    const std::uint8_t profile = rbsp[1];
    std::size_t bit = 24;
    std::uint32_t sps_id = 0;
    if (!read_h264_ue(rbsp, &bit, &sps_id)) return false;
    int chroma_format_idc = 1;
    bool separate_colour_plane = false;
    const bool high_profile = profile == 100 || profile == 110 || profile == 122 || profile == 244 ||
                              profile == 44 || profile == 83 || profile == 86 || profile == 118 ||
                              profile == 128 || profile == 138 || profile == 139 || profile == 134 || profile == 135;
    if (high_profile) {
      std::uint32_t chroma = 0;
      if (!read_h264_ue(rbsp, &bit, &chroma) || chroma > 3) return false;
      chroma_format_idc = static_cast<int>(chroma);
      if (chroma_format_idc == 3) {
        if (bit >= rbsp.size() * 8) return false;
        separate_colour_plane = ((rbsp[bit / 8] >> (7 - (bit % 8))) & 1) != 0;
      }
    }
    return chroma_format_idc == 3 && !separate_colour_plane;
  }
  return false;
}

bool asset_prefers_exact_h264_444(AVURLAsset *asset) {
  __block NSArray<AVAssetTrack *> *tracks = nil;
  dispatch_semaphore_t semaphore = dispatch_semaphore_create(0);
  [asset loadTracksWithMediaType:AVMediaTypeVideo completionHandler:^(NSArray<AVAssetTrack *> *loaded, NSError *) {
    tracks = loaded;
    dispatch_semaphore_signal(semaphore);
  }];
  dispatch_semaphore_wait(semaphore, DISPATCH_TIME_FOREVER);
  if (tracks.count == 0) return false;
  AVAssetTrack *track = tracks.firstObject;
  if (track.formatDescriptions.count == 0) return false;
  CMFormatDescriptionRef format = (__bridge CMFormatDescriptionRef)track.formatDescriptions.firstObject;
  if (CMFormatDescriptionGetMediaSubType(format) != kCMVideoCodecType_H264) return false;
  NSDictionary *extensions = (__bridge NSDictionary *)CMFormatDescriptionGetExtensions(format);
  return avcc_is_h264_444_8bit_limited_bt601(extensions);
}

bool read_video_asset_impl(const std::string &path, const std::string &context, const std::vector<int> &indices,
                           std::vector<DecodedImage> *frames, int *decoded_count, std::string *error,
                           bool use_yuv444) {
  auto fail = [&](const std::string &message) {
    if (error) *error = context + ": " + message;
    return false;
  };
  @autoreleasepool {
    NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    if (url == nil) return fail("cannot build video file URL");
    AVURLAsset *asset = [AVURLAsset URLAssetWithURL:url options:@{AVURLAssetPreferPreciseDurationAndTimingKey : @YES}];
    if (asset == nil) return fail("AVFoundation cannot open the video file");
    __block NSArray<AVAssetTrack *> *video_tracks = nil;
    __block NSError *track_error = nil;
    dispatch_semaphore_t semaphore = dispatch_semaphore_create(0);
    [asset loadTracksWithMediaType:AVMediaTypeVideo
                 completionHandler:^(NSArray<AVAssetTrack *> *tracks, NSError *failure) {
                   video_tracks = tracks;
                   track_error = failure;
                   dispatch_semaphore_signal(semaphore);
                 }];
    dispatch_semaphore_wait(semaphore, DISPATCH_TIME_FOREVER);
    if (video_tracks == nil) return fail("cannot load video track: " + ns_error(track_error));
    if (video_tracks.count == 0) return fail("no decodable video track (unsupported, audio-only or corrupt video)");
    AVAssetTrack *track = video_tracks.firstObject;
    const CMTime duration = asset.duration;
    const double duration_seconds = CMTimeGetSeconds(duration);
    if (!CMTIME_IS_NUMERIC(duration) || !std::isfinite(duration_seconds) || duration_seconds <= 0.0) {
      return fail("video has an invalid or zero duration");
    }

    AVAssetReader *reader = [AVAssetReader assetReaderWithAsset:asset error:&track_error];
    if (reader == nil) return fail("cannot create AVAssetReader: " + ns_error(track_error));
    NSDictionary *settings = use_yuv444
        ? @{(id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_444YpCbCr8BiPlanarVideoRange)}
        : @{(id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA)};
    AVAssetReaderTrackOutput *output = [[AVAssetReaderTrackOutput alloc] initWithTrack:track outputSettings:settings];
    if (output == nil) return fail("cannot create AVAssetReaderTrackOutput");
    output.alwaysCopiesSampleData = NO;
    if (![reader canAddOutput:output]) return fail("video track cannot be read as 32BGRA frames");
    [reader addOutput:output];
    if (![reader startReading]) return fail("cannot start video decoding: " + ns_error(reader.error));

    frames->clear();
    frames->reserve(indices.size());
    std::size_t next_index = 0;
    int count = 0;
    while (true) {
      CMSampleBufferRef sample = [output copyNextSampleBuffer];
      if (sample == nullptr) break;
      if (next_index < indices.size() && count == indices[next_index]) {
        CVImageBufferRef image = CMSampleBufferGetImageBuffer(sample);
        DecodedImage frame;
        std::string convert_error;
        const bool converted = use_yuv444 ? convert_pixel_buffer_yuv444(image, &frame, &convert_error)
                                          : convert_pixel_buffer(image, &frame, &convert_error);
        if (!converted) {
          CFRelease(sample);
          return fail(convert_error);
        }
        frames->push_back(std::move(frame));
        ++next_index;
      }
      CFRelease(sample);
      ++count;
    }
    if (reader.status == AVAssetReaderStatusFailed) {
      return fail("video decoding failed: " + ns_error(reader.error));
    }
    if (count <= 0) return fail("video decoding produced no frames");
    if (next_index != indices.size() || frames->size() != indices.size()) {
      return fail("video decoding ended before all sampled frames were produced");
    }
    *decoded_count = count;
    return true;
  }
}

bool read_video_asset(const std::string &path, const std::string &context, const std::vector<int> &indices,
                      std::vector<DecodedImage> *frames, int *decoded_count, std::string *error,
                      bool prefer_exact_h264_444 = false) {
  if (prefer_exact_h264_444) {
    bool eligible = false;
    @autoreleasepool {
      NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
      AVURLAsset *asset = url != nil ? [AVURLAsset URLAssetWithURL:url
                                                            options:@{AVURLAssetPreferPreciseDurationAndTimingKey : @YES}]
                                     : nil;
      if (asset != nil) eligible = asset_prefers_exact_h264_444(asset);
    }
    if (eligible) {
      std::string yuv_error;
      frames->clear();
      if (read_video_asset_impl(path, context, indices, frames, decoded_count, &yuv_error, true)) return true;
      frames->clear();
    }
  }
  return read_video_asset_impl(path, context, indices, frames, decoded_count, error, false);
}

}  // namespace

VideoSourceKind classify_video_source(const std::string &source) {
  switch (classify_image_source(source)) {
    case ImageSourceKind::kRemoteUrl:
      return VideoSourceKind::kRemoteUrl;
    case ImageSourceKind::kDataUri:
      return VideoSourceKind::kDataUri;
    case ImageSourceKind::kUnsupportedUri:
      return VideoSourceKind::kUnsupportedUri;
    case ImageSourceKind::kLocalPath:
    default:
      return VideoSourceKind::kLocalPath;
  }
}

bool validate_video_source_reference(const std::string &source, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  if (source.empty()) {
    return fail("video reference is empty: provide a local video file path or data:video/...;base64,... URI");
  }
  if (source.find('\0') != std::string::npos) return fail("video reference contains a NUL byte");
  const VideoSourceKind kind = classify_video_source(source);
  if (kind == VideoSourceKind::kRemoteUrl) {
    return fail("remote video URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; "
                "provide a local video file path or data:video/...;base64,... URI");
  }
  if (kind == VideoSourceKind::kUnsupportedUri) {
    return fail("unsupported video URI scheme: only local file paths and data:video/...;base64,... data URIs are "
                "supported (HTTP 400)");
  }
  if (kind == VideoSourceKind::kLocalPath) return true;
  const std::size_t comma = source.find(',');
  if (comma == std::string::npos) {
    return fail("malformed video data URI: missing ',' separator in data:video/...;base64,...");
  }
  const std::string header = ascii_lower(source.substr(0, comma));
  const std::string prefix = "data:video/";
  if (header.rfind(prefix, 0) != 0) {
    return fail("unsupported video data URI: expected data:video/mp4;base64, data:video/quicktime;base64, "
                "data:video/mov;base64, or data:video/m4v;base64, header");
  }
  const std::size_t semicolon = header.find(';', prefix.size());
  if (semicolon == std::string::npos || header.substr(semicolon) != ";base64") {
    return fail("unsupported video data URI encoding: expected data:video/<mp4|mov|quicktime|m4v>;base64,<payload>");
  }
  const std::string media = header.substr(prefix.size(), semicolon - prefix.size());
  if (media != "mp4" && media != "mov" && media != "quicktime" && media != "m4v") {
    return fail("unsupported video media type 'video/" + media +
                "' in data URI; supported types are video/mp4, video/quicktime, video/mov and video/m4v");
  }
  const std::string payload = source.substr(comma + 1);
  if (payload.empty()) return fail("video data URI has an empty base64 payload");
  std::vector<std::uint8_t> decoded;
  std::string decode_error;
  if (!decode_base64(payload, &decoded, &decode_error)) {
    return fail("invalid video data URI base64 payload: " + decode_error);
  }
  return true;
}

bool gemma_video_sample_indices(int total_frames, double source_fps, double duration_seconds,
                                std::vector<int> *indices, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  if (indices == nullptr) return fail("video sample indices output is null");
  indices->clear();
  if (total_frames <= 0) return fail("video total frame count must be positive");
  if (!std::isfinite(source_fps) || source_fps <= 0.0) return fail("video source fps must be positive and finite");
  if (!std::isfinite(duration_seconds) || duration_seconds < 0.0) {
    return fail("video duration must be non-negative and finite");
  }
  const double step = source_fps / kGemmaVideoSamplingFps;
  const int requested = static_cast<int>(duration_seconds * kGemmaVideoSamplingFps);
  const int num_sampled = std::max(1, requested);
  std::vector<int> sampled;
  sampled.reserve(static_cast<std::size_t>(num_sampled));
  for (int i = 0; i < num_sampled; ++i) {
    const int raw = static_cast<int>(static_cast<double>(i) * step);
    sampled.push_back(std::min(total_frames - 1, raw));
  }
  if (static_cast<int>(sampled.size()) > kGemmaVideoMaxFrames) {
    const int last = static_cast<int>(sampled.size()) - 1;
    const int denom = kGemmaVideoMaxFrames - 1;
    std::vector<int> uniform;
    uniform.reserve(kGemmaVideoMaxFrames);
    for (int i = 0; i < kGemmaVideoMaxFrames; ++i) {
      uniform.push_back(sampled[static_cast<std::size_t>((static_cast<long long>(i) * last) / denom)]);
    }
    sampled = std::move(uniform);
  }
  *indices = std::move(sampled);
  return true;
}

bool decode_video_source(const std::string &source, DecodedVideo *out, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  if (out == nullptr) return fail("video output is null");
  *out = DecodedVideo{};
  std::string validation_error;
  if (!validate_video_source_reference(source, &validation_error)) return fail(validation_error);

  TempFile temp;
  std::string path = source;
  std::string context = "video file";
  if (classify_video_source(source) == VideoSourceKind::kDataUri) {
    context = "video data URI";
    const std::size_t comma = source.find(',');
    std::vector<std::uint8_t> bytes;
    std::string decode_error;
    if (!decode_base64(source.substr(comma + 1), &bytes, &decode_error)) {
      return fail("invalid video data URI base64 payload: " + decode_error);
    }
    const std::string header = ascii_lower(source.substr(0, comma));
    const std::string suffix = (header.rfind("data:video/mp4", 0) == 0) ? ".mp4"
                               : (header.rfind("data:video/m4v", 0) == 0) ? ".m4v"
                                                                         : ".mov";
    if (!write_temp_video(bytes, suffix, &temp, error)) return false;
    path = temp.path;
  } else {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) return fail("video file not found: " + source);
    if (!std::filesystem::is_regular_file(path, ec) || ec) return fail("video path is not a regular file: " + source);
  }

  @autoreleasepool {
    NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    AVURLAsset *asset = url != nil ? [AVURLAsset URLAssetWithURL:url
                                                          options:@{AVURLAssetPreferPreciseDurationAndTimingKey : @YES}]
                                   : nil;
    if (asset == nil) return fail(context + ": cannot open video file");
    __block NSArray<AVAssetTrack *> *video_tracks = nil;
    __block NSError *track_error = nil;
    dispatch_semaphore_t semaphore = dispatch_semaphore_create(0);
    [asset loadTracksWithMediaType:AVMediaTypeVideo
                 completionHandler:^(NSArray<AVAssetTrack *> *tracks, NSError *failure) {
                   video_tracks = tracks;
                   track_error = failure;
                   dispatch_semaphore_signal(semaphore);
                 }];
    dispatch_semaphore_wait(semaphore, DISPATCH_TIME_FOREVER);
    if (video_tracks == nil) return fail(context + ": cannot load video track: " + ns_error(track_error));
    if (video_tracks.count == 0) {
      return fail(context + ": no decodable video track (unsupported, audio-only or corrupt video)");
    }
    AVAssetTrack *track = video_tracks.firstObject;
    __block CMTime duration = kCMTimeZero;
    __block CGSize natural_size = CGSizeZero;
    __block float nominal_fps = 0.0f;
    dispatch_semaphore_t property_sem = dispatch_semaphore_create(0);
    [asset loadValuesAsynchronouslyForKeys:@[ @"duration" ]
                         completionHandler:^{
                           duration = asset.duration;
                           dispatch_semaphore_signal(property_sem);
                         }];
    dispatch_semaphore_wait(property_sem, DISPATCH_TIME_FOREVER);
    [track loadValuesAsynchronouslyForKeys:@[ @"naturalSize", @"nominalFrameRate" ]
                         completionHandler:^{
                           natural_size = track.naturalSize;
                           nominal_fps = track.nominalFrameRate;
                           dispatch_semaphore_signal(property_sem);
                         }];
    dispatch_semaphore_wait(property_sem, DISPATCH_TIME_FOREVER);
    const double duration_seconds = CMTimeGetSeconds(duration);
    if (!CMTIME_IS_NUMERIC(duration) || !std::isfinite(duration_seconds) || duration_seconds <= 0.0) {
      return fail(context + ": video has an invalid or zero duration");
    }
    if (natural_size.width <= 0.0 || natural_size.height <= 0.0 || !std::isfinite(nominal_fps) || nominal_fps <= 0.0f) {
      return fail(context + ": video track has invalid dimensions or frame rate");
    }
    const int estimated_total = static_cast<int>(std::llround(duration_seconds * static_cast<double>(nominal_fps)));
    if (estimated_total <= 0) return fail(context + ": video track reports zero frames");
    VideoMetadata metadata;
    metadata.total_frames = estimated_total;
    metadata.duration_seconds = duration_seconds;
    metadata.fps = static_cast<double>(estimated_total) / duration_seconds;
    metadata.width = static_cast<int>(std::llround(natural_size.width));
    metadata.height = static_cast<int>(std::llround(natural_size.height));

    std::vector<int> indices;
    std::string sampling_error;
    if (!gemma_video_sample_indices(metadata.total_frames, metadata.fps, metadata.duration_seconds, &indices,
                                    &sampling_error)) {
      return fail(context + ": " + sampling_error);
    }
    std::vector<DecodedImage> frames;
    int decoded_count = 0;
    std::string read_error;
    if (!read_video_asset(path, context, indices, &frames, &decoded_count, &read_error)) {
      return fail(read_error);
    }
    if (decoded_count != metadata.total_frames) {
      metadata.total_frames = decoded_count;
      metadata.fps = static_cast<double>(decoded_count) / duration_seconds;
      std::vector<int> actual_indices;
      if (!gemma_video_sample_indices(metadata.total_frames, metadata.fps, metadata.duration_seconds, &actual_indices,
                                      &sampling_error)) {
        return fail(context + ": " + sampling_error);
      }
      if (actual_indices != indices) {
        frames.clear();
        if (!read_video_asset(path, context, actual_indices, &frames, &decoded_count, &read_error)) {
          return fail(read_error);
        }
        indices = std::move(actual_indices);
      }
    }
    if (frames.empty()) return fail(context + ": video sampling produced no frames");
    metadata.width = frames.front().width;
    metadata.height = frames.front().height;
    out->metadata = metadata;
    out->frame_indices = std::move(indices);
    out->frames = std::move(frames);
    return true;
  }
}

bool decode_wemm_video_source(const std::string &source, WemmDecodedVideo *out, std::string *error,
                               int max_frames) {
  WemmVideoRules rules = WemmVideoRules::omni09b();
  rules.max_frames = max_frames;
  return decode_wemm_video_source(source, rules, out, error);
}

bool decode_wemm_video_source(const std::string &source, const WemmVideoRules &rules,
                              WemmDecodedVideo *out, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  if (out == nullptr) return fail("video output is null");
  *out = WemmDecodedVideo{};
  std::string validation_error;
  if (!validate_video_source_reference(source, &validation_error)) return fail(validation_error);

  TempFile temp;
  std::string path = source;
  std::string context = "video file";
  if (classify_video_source(source) == VideoSourceKind::kDataUri) {
    context = "video data URI";
    const std::size_t comma = source.find(',');
    std::vector<std::uint8_t> bytes;
    std::string decode_error;
    if (!decode_base64(source.substr(comma + 1), &bytes, &decode_error)) {
      return fail("invalid video data URI base64 payload: " + decode_error);
    }
    const std::string header = ascii_lower(source.substr(0, comma));
    const std::string suffix = (header.rfind("data:video/mp4", 0) == 0) ? ".mp4"
                               : (header.rfind("data:video/m4v", 0) == 0) ? ".m4v"
                                                                         : ".mov";
    std::string stage_error;
    if (!write_temp_video(bytes, suffix, &temp, &stage_error)) return fail(context + ": " + stage_error);
    path = temp.path;
  } else {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) return fail("video file not found: " + source);
    if (!std::filesystem::is_regular_file(path, ec) || ec) return fail("video path is not a regular file: " + source);
  }

  @autoreleasepool {
    NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    AVURLAsset *asset = url != nil ? [AVURLAsset URLAssetWithURL:url
                                                          options:@{AVURLAssetPreferPreciseDurationAndTimingKey : @YES}]
                                   : nil;
    if (asset == nil) return fail(context + ": cannot open video file");
    __block NSArray<AVAssetTrack *> *video_tracks = nil;
    __block NSError *track_error = nil;
    dispatch_semaphore_t semaphore = dispatch_semaphore_create(0);
    [asset loadTracksWithMediaType:AVMediaTypeVideo
                 completionHandler:^(NSArray<AVAssetTrack *> *tracks, NSError *failure) {
                   video_tracks = tracks;
                   track_error = failure;
                   dispatch_semaphore_signal(semaphore);
                 }];
    dispatch_semaphore_wait(semaphore, DISPATCH_TIME_FOREVER);
    if (video_tracks == nil) return fail(context + ": cannot load video track: " + ns_error(track_error));
    if (video_tracks.count == 0) {
      return fail(context + ": no decodable video track (audio-only, unsupported or corrupt video)");
    }
    AVAssetTrack *track = video_tracks.firstObject;
    __block CMTime duration = kCMTimeZero;
    __block CGSize natural_size = CGSizeZero;
    __block float nominal_fps = 0.0f;
    dispatch_semaphore_t property_sem = dispatch_semaphore_create(0);
    [asset loadValuesAsynchronouslyForKeys:@[ @"duration" ]
                         completionHandler:^{
                           duration = asset.duration;
                           dispatch_semaphore_signal(property_sem);
                         }];
    dispatch_semaphore_wait(property_sem, DISPATCH_TIME_FOREVER);
    [track loadValuesAsynchronouslyForKeys:@[ @"naturalSize", @"nominalFrameRate" ]
                         completionHandler:^{
                           natural_size = track.naturalSize;
                           nominal_fps = track.nominalFrameRate;
                           dispatch_semaphore_signal(property_sem);
                         }];
    dispatch_semaphore_wait(property_sem, DISPATCH_TIME_FOREVER);
    const double duration_seconds = CMTimeGetSeconds(duration);
    if (!CMTIME_IS_NUMERIC(duration) || !std::isfinite(duration_seconds) || duration_seconds <= 0.0) {
      return fail(context + ": video has an invalid or zero duration");
    }
    if (natural_size.width <= 0.0 || natural_size.height <= 0.0 || !std::isfinite(nominal_fps) ||
        nominal_fps <= 0.0f) {
      return fail(context + ": video track has invalid dimensions or frame rate");
    }
    // Pass 1 counts actual decoded frames (PyAV's stable actual frame count).
    int total_frames = 0;
    std::string read_error;
    std::vector<DecodedImage> none;
    if (!read_video_asset(path, context, {}, &none, &total_frames, &read_error,
                          rules.exact_h264_444_yuv)) return fail(read_error);
    if (total_frames <= 0) return fail(context + ": video decoding produced no frames");
    // PyAV uses stream.average_rate; AVFoundation exposes precise asset
    // duration and actual frame count, giving the same average for constant
    // frame rate containers (the fallback uses nominalFrameRate).
    double source_fps = static_cast<double>(total_frames) / duration_seconds;
    if (!std::isfinite(source_fps) || source_fps <= 0.0) source_fps = static_cast<double>(nominal_fps);
    std::vector<int> indices;
    std::string sampling_error;
    auto sample_indices = [&](int frames_total, std::vector<int> *sampled,
                              std::string *sample_error) -> bool {
      if (rules.sampler == WemmVideoSampler::kQwenVlSmartNframes) {
        return wemm_video_sample_indices_qwen_vl(frames_total, source_fps, rules, sampled, sample_error);
      }
      return wemm_video_sample_indices(frames_total, source_fps, rules.max_frames, sampled, sample_error);
    };
    if (!sample_indices(total_frames, &indices, &sampling_error)) {
      return fail(context + ": " + sampling_error);
    }
    std::vector<DecodedImage> frames;
    int actual_frames = 0;
    for (int attempt = 0; attempt < 2; ++attempt) {
      frames.clear();
      actual_frames = 0;
      read_error.clear();
      if (!read_video_asset(path, context, indices, &frames, &actual_frames, &read_error,
                            rules.exact_h264_444_yuv)) return fail(read_error);
      if (actual_frames == total_frames && frames.size() == indices.size()) break;
      total_frames = actual_frames;
      if (total_frames <= 0) return fail(context + ": video decoding produced no frames");
      if (!sample_indices(total_frames, &indices, &sampling_error)) {
        return fail(context + ": " + sampling_error);
      }
      if (attempt == 1) return fail(context + ": unstable video frame count across decode passes");
    }
    if (frames.empty()) return fail(context + ": video sampling produced no frames");
    WemmDecodedVideo decoded;
    decoded.metadata.total_frames = total_frames;
    decoded.metadata.source_fps = source_fps;
    decoded.metadata.duration_seconds = static_cast<double>(total_frames) / source_fps;
    decoded.metadata.width = frames.front().width;
    decoded.metadata.height = frames.front().height;
    decoded.frame_indices = std::move(indices);
    decoded.frames = std::move(frames);
    for (const int index : decoded.frame_indices) {
      decoded.frame_timestamps.push_back(static_cast<double>(index) / source_fps);
    }
    *out = std::move(decoded);
    return true;
  }
}

bool decode_wemm_video_audio_source(const std::string &source, int max_frames, double max_seconds,
                                    WemmDecodedVideoAudio *out, std::string *error) {
  return decode_wemm_video_audio_source(source, max_frames, max_seconds, kWemmAudioSecondsPerToken,
                                        kWemmAudioTokensPerChunk, out, error);
}

bool decode_wemm_video_audio_source(const std::string &source, int max_frames, double max_seconds,
                                    double second_per_window, int tokens_per_chunk,
                                    WemmDecodedVideoAudio *out, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    return false;
  };
  if (out == nullptr) return fail("joint video-audio output is null");
  *out = WemmDecodedVideoAudio{};
  std::string validation_error;
  if (!validate_video_source_reference(source, &validation_error)) return fail(validation_error);

  TempFile temp;
  std::string path = source;
  std::string context = "joint video-audio file";
  if (classify_video_source(source) == VideoSourceKind::kDataUri) {
    context = "joint video-audio data URI";
    const std::size_t comma = source.find(',');
    std::vector<std::uint8_t> bytes;
    std::string decode_error;
    if (!decode_base64(source.substr(comma + 1), &bytes, &decode_error)) {
      return fail("invalid video data URI base64 payload: " + decode_error);
    }
    const std::string header = ascii_lower(source.substr(0, comma));
    const std::string suffix = (header.rfind("data:video/mp4", 0) == 0) ? ".mp4"
                               : (header.rfind("data:video/m4v", 0) == 0) ? ".m4v"
                                                                         : ".mov";
    std::string stage_error;
    if (!write_temp_video(bytes, suffix, &temp, &stage_error)) return fail(context + ": " + stage_error);
    path = temp.path;
  } else {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) return fail("video file not found: " + source);
    if (!std::filesystem::is_regular_file(path, ec) || ec) return fail("video path is not a regular file: " + source);
  }

  // Decode the complete audio track through the shared native AudioToolbox
  // helper (same offline 16 kHz mono float32 converter as T38/T41), then trim
  // it to the official common audiovisual window.
  DecodedAudio full_audio;
  std::string audio_error;
  if (!decode_video_audio_source(path, &full_audio, &audio_error)) {
    return fail(context + ": " + audio_error +
                " (use_audio_in_video=true requires one video track and one audio track)");
  }
  if (full_audio.samples.empty()) return fail(context + ": decoded audio has no samples");

  @autoreleasepool {
    NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    AVURLAsset *asset = url != nil ? [AVURLAsset URLAssetWithURL:url
                                                          options:@{AVURLAssetPreferPreciseDurationAndTimingKey : @YES}]
                                   : nil;
    if (asset == nil) return fail(context + ": cannot open video file");
    AVAssetReader *reader = nil;
    AVAssetReaderTrackOutput *output = nil;
    AVAssetTrack *video_track = nil;
    AVAssetTrack *audio_track = nil;
    double video_start = 0.0, video_end = 0.0, audio_start = 0.0, audio_end = 0.0;
    int natural_width = 0, natural_height = 0;
    float nominal_fps_value = 0.0f;
    {
      __block NSArray<AVAssetTrack *> *video_tracks = nil;
      __block NSArray<AVAssetTrack *> *audio_tracks = nil;
      __block NSError *track_error = nil;
      dispatch_semaphore_t sem = dispatch_semaphore_create(0);
      [asset loadTracksWithMediaType:AVMediaTypeVideo
                   completionHandler:^(NSArray<AVAssetTrack *> *tracks, NSError *failure) {
                     video_tracks = tracks;
                     track_error = failure;
                     dispatch_semaphore_signal(sem);
                   }];
      dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
      if (video_tracks == nil) return fail(context + ": cannot load video track: " + ns_error(track_error));
      if (video_tracks.count == 0) {
        return fail(context + ": no decodable video track (audio-only, unsupported or corrupt video)");
      }
      track_error = nil;
      [asset loadTracksWithMediaType:AVMediaTypeAudio
                   completionHandler:^(NSArray<AVAssetTrack *> *tracks, NSError *failure) {
                     audio_tracks = tracks;
                     track_error = failure;
                     dispatch_semaphore_signal(sem);
                   }];
      dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
      if (audio_tracks == nil) return fail(context + ": cannot load audio track: " + ns_error(track_error));
      if (audio_tracks.count == 0) {
        return fail(context +
                    ": no decodable audio track (use_audio_in_video=true requires one video track and one audio track)");
      }
      if (video_tracks.count != 1 || audio_tracks.count != 1) {
        return fail(context + ": Joint AV input requires one video track and one audio track");
      }
      video_track = video_tracks.firstObject;
      audio_track = audio_tracks.firstObject;
      __block CMTimeRange video_range = kCMTimeRangeZero;
      __block CMTimeRange audio_range = kCMTimeRangeZero;
      __block CGSize natural_size = CGSizeZero;
      __block float nominal_fps = 0.0f;
      dispatch_semaphore_t property_sem = dispatch_semaphore_create(0);
      [video_track loadValuesAsynchronouslyForKeys:@[ @"timeRange", @"naturalSize", @"nominalFrameRate" ]
                                  completionHandler:^{
                                    video_range = video_track.timeRange;
                                    natural_size = video_track.naturalSize;
                                    nominal_fps = video_track.nominalFrameRate;
                                    dispatch_semaphore_signal(property_sem);
                                  }];
      dispatch_semaphore_wait(property_sem, DISPATCH_TIME_FOREVER);
      [audio_track loadValuesAsynchronouslyForKeys:@[ @"timeRange" ]
                                 completionHandler:^{
                                   audio_range = audio_track.timeRange;
                                   dispatch_semaphore_signal(property_sem);
                                 }];
      dispatch_semaphore_wait(property_sem, DISPATCH_TIME_FOREVER);
      video_start = CMTimeGetSeconds(video_range.start);
      video_end = video_start + CMTimeGetSeconds(video_range.duration);
      audio_start = CMTimeGetSeconds(audio_range.start);
      audio_end = audio_start + CMTimeGetSeconds(audio_range.duration);
      if (!CMTIME_IS_NUMERIC(video_range.start) || !CMTIME_IS_NUMERIC(video_range.duration) ||
          !CMTIME_IS_NUMERIC(audio_range.start) || !CMTIME_IS_NUMERIC(audio_range.duration)) {
        return fail(context + ": video or audio track has missing/indefinite time bounds");
      }
      if (video_range.duration.value <= 0 || audio_range.duration.value <= 0) {
        return fail(context + ": video or audio track has an invalid or zero duration");
      }
      if (natural_size.width <= 0.0 || natural_size.height <= 0.0 || !std::isfinite(nominal_fps) ||
          nominal_fps <= 0.0f) {
        return fail(context + ": video track has invalid dimensions or frame rate");
      }
      natural_width = static_cast<int>(std::llround(natural_size.width));
      natural_height = static_cast<int>(std::llround(natural_size.height));
      nominal_fps_value = nominal_fps;
    }

    WemmJointVideoAudioPlan plan;
    std::string plan_error;
    if (!wemm_plan_joint_video_audio(video_start, video_end, audio_start, audio_end, max_frames,
                                     max_seconds, second_per_window, tokens_per_chunk, &plan,
                                     &plan_error)) {
      return fail(context + ": " + plan_error);
    }

    const double skip_seconds = std::max(0.0, plan.start_seconds - audio_start);
    const long long skip_samples = static_cast<long long>(std::llround(skip_seconds * 16000.0));
    const long long wanted_samples =
        static_cast<long long>(std::llround((plan.end_seconds - plan.start_seconds) * 16000.0));
    const long long available = static_cast<long long>(full_audio.samples.size()) - skip_samples;
    if (available <= 0) {
      return fail(context + ": decoded audio does not cover the requested common window");
    }
    if (available + 32 < wanted_samples) {
      return fail(context + ": decoded audio does not cover the requested common window");
    }
    const long long take_samples = std::min(available, wanted_samples);
    out->audio_samples.assign(full_audio.samples.begin() + static_cast<std::size_t>(skip_samples),
                              full_audio.samples.begin() + static_cast<std::size_t>(skip_samples + take_samples));
    std::string budget_error;
    if (!wemm_finalize_joint_audio_video_budget(&plan, static_cast<int>(out->audio_samples.size()),
                                                 &budget_error)) {
      return fail(context + ": " + budget_error);
    }

    int source_total_frames = 0;
    {
      std::vector<DecodedImage> none;
      std::string count_error;
      if (!read_video_asset(path, context, {}, &none, &source_total_frames, &count_error)) {
        return fail(count_error);
      }
      if (source_total_frames <= 0) return fail(context + ": video decoding produced no frames");
    }

    // AVAssetReader video track on the official joint sampling grid. Unlike
    // the pure-video T42 path, frames are chosen from actual source PTS using
    // decode_worker.decode_video_frames_pyav's nearest-point rule.
    NSError *reader_error = nil;
    reader = [AVAssetReader assetReaderWithAsset:asset error:&reader_error];
    if (reader == nil) return fail(context + ": cannot create AVAssetReader: " + ns_error(reader_error));
    NSDictionary *settings = @{(id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA)};
    output = [[AVAssetReaderTrackOutput alloc] initWithTrack:video_track outputSettings:settings];
    if (output == nil) return fail(context + ": cannot create AVAssetReaderTrackOutput");
    output.alwaysCopiesSampleData = NO;
    if (![reader canAddOutput:output]) return fail(context + ": video track cannot be read as 32BGRA frames");
    [reader addOutput:output];
    if (![reader startReading]) return fail(context + ": cannot start video decoding: " + ns_error(reader.error));

    struct Sampled {
      double pts = 0.0;
      int ordinal = 0;
      DecodedImage image;
    };
    std::vector<double> grid(static_cast<std::size_t>(plan.frames));
    for (int i = 0; i < plan.frames; ++i) {
      grid[static_cast<std::size_t>(i)] = plan.start_seconds + static_cast<double>(i) / plan.fps;
    }
    std::vector<Sampled> chosen;
    chosen.reserve(grid.size());
    bool have_previous = false;
    Sampled previous;
    int ordinal = 0;
    while (true) {
      CMSampleBufferRef sample = [output copyNextSampleBuffer];
      if (sample == nullptr) break;
      const CMTime pts = CMSampleBufferGetPresentationTimeStamp(sample);
      const double t = CMTimeGetSeconds(pts);
      if (!CMTIME_IS_NUMERIC(pts) || !std::isfinite(t)) {
        CFRelease(sample);
        return fail(context + ": decoded video frame is missing a numeric PTS");
      }
      if (have_previous && t <= previous.pts) {
        CFRelease(sample);
        return fail(context + ": decoded video has non-monotonic PTS");
      }
      if (t >= plan.video_end_seconds) {
        CFRelease(sample);
        break;
      }
      CVImageBufferRef image_buffer = CMSampleBufferGetImageBuffer(sample);
      DecodedImage current;
      std::string convert_error;
      if (!convert_pixel_buffer(image_buffer, &current, &convert_error)) {
        CFRelease(sample);
        return fail(context + ": " + convert_error);
      }
      while (chosen.size() < grid.size() && grid[chosen.size()] <= t) {
        const double wanted = grid[chosen.size()];
        bool earlier = false;
        if (have_previous && previous.pts >= plan.start_seconds &&
            (wanted - previous.pts) < (t - wanted)) {
          earlier = true;
        }
        if (earlier) {
          Sampled pick;
          pick.pts = previous.pts;
          pick.ordinal = previous.ordinal;
          pick.image = previous.image;
          chosen.push_back(std::move(pick));
        } else {
          Sampled pick;
          pick.pts = t;
          pick.ordinal = ordinal;
          pick.image = current;
          chosen.push_back(std::move(pick));
        }
      }
      previous.pts = t;
      previous.ordinal = ordinal;
      previous.image = std::move(current);
      have_previous = true;
      ++ordinal;
      CFRelease(sample);
      if (chosen.size() == grid.size()) break;
    }
    if (reader.status == AVAssetReaderStatusFailed) {
      return fail(context + ": video decoding failed: " + ns_error(reader.error));
    }
    if (have_previous) {
      while (chosen.size() < grid.size()) {
        const double delta = grid[chosen.size()] - previous.pts;
        if (delta < 0.0 || delta > 1.0 / plan.fps) break;
        Sampled pick;
        pick.pts = previous.pts;
        pick.ordinal = previous.ordinal;
        pick.image = previous.image;
        chosen.push_back(std::move(pick));
      }
    }
    if (chosen.size() != grid.size()) {
      return fail(context + ": decoded video does not cover the requested sampling grid");
    }
    double max_deviation = 0.0;
    for (std::size_t i = 0; i < grid.size(); ++i) {
      max_deviation = std::max(max_deviation, std::fabs(chosen[i].pts - grid[i]));
    }
    if (max_deviation > 1.0 / plan.fps) {
      return fail(context + ": decoded video does not cover the requested sampling grid");
    }

    const double audio_seconds = static_cast<double>(out->audio_samples.size()) / 16000.0;
    std::size_t keep = 0;
    while (keep < chosen.size() && chosen[keep].pts - plan.start_seconds < audio_seconds) ++keep;
    if (keep == 0) return fail(context + ": No sampled frames overlap the decoded audio window");
    if (keep < chosen.size()) chosen.resize(keep);

    out->plan = plan;
    out->source_total_frames = source_total_frames;
    const double source_duration = video_end - video_start;
    out->source_fps = source_duration > 0.0
                          ? static_cast<double>(source_total_frames) / source_duration
                          : static_cast<double>(nominal_fps_value);
    out->source_duration_seconds = source_duration;
    out->original_width = natural_width;
    out->original_height = natural_height;
    out->frame_indices.reserve(chosen.size());
    out->frame_pts.reserve(chosen.size());
    out->frame_timestamps.reserve(chosen.size());
    out->frames.reserve(chosen.size());
    for (const Sampled &pick : chosen) {
      out->frame_indices.push_back(pick.ordinal);
      out->frame_pts.push_back(pick.pts);
      out->frame_timestamps.push_back(pick.pts - plan.start_seconds);
      out->frames.push_back(pick.image);
    }
    return true;
  }
}

}  // namespace ghostane
