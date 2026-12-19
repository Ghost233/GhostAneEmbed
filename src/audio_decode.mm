#include "audio_decode.h"

#import <AudioToolbox/AudioToolbox.h>
#import <CoreFoundation/CoreFoundation.h>

#include "video_decode.h"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <system_error>
#include <vector>

namespace ghostane {
namespace {

constexpr int kSampleRate = 16000;
constexpr int kFrameLength = 320;
constexpr int kHopLength = 160;
constexpr int kFftLength = 512;
constexpr int kFftBins = kFftLength / 2 + 1;
constexpr int kMelBins = 128;
constexpr int kChunk = 12;
constexpr int kContext = 24;
constexpr int kPast = 12;
constexpr double kMelFloor = 1e-3;

bool starts_with_ci(const std::string &value, const char *prefix) {
  std::size_t i = 0;
  for (; prefix[i] != '\0'; ++i) {
    if (i >= value.size()) return false;
    const unsigned char a = static_cast<unsigned char>(value[i]);
    const unsigned char b = static_cast<unsigned char>(prefix[i]);
    if (std::tolower(a) != std::tolower(b)) return false;
  }
  return true;
}

std::string lowercase(std::string s) {
  for (char &c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

bool decode_audio_base64(const std::string &text, std::vector<std::uint8_t> *out, std::string *error) {
  static const std::int16_t table[256] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63, 52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
      -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14, 15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
      -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40, 41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1};
  std::string clean;
  clean.reserve(text.size());
  for (char c : text) {
    if (c == '\r' || c == '\n' || c == ' ' || c == '\t') continue;
    clean.push_back(c);
  }
  if (clean.empty() || clean.size() % 4 != 0) {
    if (error) *error = "audio data URI base64 payload is empty or has invalid length";
    return false;
  }
  out->clear();
  out->reserve(clean.size() / 4 * 3);
  for (std::size_t i = 0; i < clean.size(); i += 4) {
    int v[4] = {0, 0, 0, 0};
    int pad = 0;
    for (int k = 0; k < 4; ++k) {
      const unsigned char c = static_cast<unsigned char>(clean[i + static_cast<std::size_t>(k)]);
      if (c == '=') {
        if (k < 2 || i + 4 != clean.size() || (k == 2 && clean[i + 3] != '=')) {
          if (error) *error = "audio data URI has malformed base64 padding";
          return false;
        }
        v[k] = 0;
        ++pad;
      } else {
        if (pad != 0 || table[c] < 0) {
          if (error) *error = "audio data URI contains invalid base64 characters";
          return false;
        }
        v[k] = table[c];
      }
    }
    const std::uint32_t triple = (static_cast<std::uint32_t>(v[0]) << 18) |
                                 (static_cast<std::uint32_t>(v[1]) << 12) |
                                 (static_cast<std::uint32_t>(v[2]) << 6) |
                                 static_cast<std::uint32_t>(v[3]);
    out->push_back(static_cast<std::uint8_t>((triple >> 16) & 0xff));
    if (pad < 2) out->push_back(static_cast<std::uint8_t>((triple >> 8) & 0xff));
    if (pad < 1) out->push_back(static_cast<std::uint8_t>(triple & 0xff));
  }
  return true;
}

struct MemoryAudio {
  const std::uint8_t *data = nullptr;
  std::size_t size = 0;
  std::size_t position = 0;
};

OSStatus memory_read(void *client, SInt64 position, UInt32 request_count, void *buffer, UInt32 *actual_count) {
  auto *source = static_cast<MemoryAudio *>(client);
  if (actual_count == nullptr) return kAudio_ParamError;
  *actual_count = 0;
  if (position < 0 || static_cast<std::uint64_t>(position) >= source->size) return noErr;
  const std::size_t offset = static_cast<std::size_t>(position);
  const std::size_t count = std::min<std::size_t>(request_count, source->size - offset);
  std::memcpy(buffer, source->data + offset, count);
  *actual_count = static_cast<UInt32>(count);
  return noErr;
}

SInt64 memory_size(void *client) {
  return static_cast<SInt64>(static_cast<MemoryAudio *>(client)->size);
}

std::string os_status_message(const char *operation, OSStatus status) {
  char buffer[128];
  std::snprintf(buffer, sizeof(buffer), "%s failed (AudioToolbox OSStatus %ld)", operation, static_cast<long>(status));
  return buffer;
}

void free_ext(AudioFileID file_id, ExtAudioFileRef ext, bool from_memory, MemoryAudio *memory) {
  if (ext != nullptr) ExtAudioFileDispose(ext);
  if (from_memory && file_id != nullptr) AudioFileClose(file_id);
  (void)memory;
}

void cross_fft(std::array<double, 512> &re, std::array<double, 512> &im, std::size_t n) {
  for (std::size_t i = 1, j = 0; i < n; ++i) {
    std::size_t bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      std::swap(re[i], re[j]);
      std::swap(im[i], im[j]);
    }
  }
  for (std::size_t len = 2; len <= n; len <<= 1) {
    const double angle = -2.0 * 3.141592653589793238462643383279502884 / static_cast<double>(len);
    const double wlen_r = std::cos(angle);
    const double wlen_i = std::sin(angle);
    for (std::size_t i = 0; i < n; i += len) {
      double wr = 1.0;
      double wi = 0.0;
      for (std::size_t j = 0; j < len / 2; ++j) {
        const std::size_t u = i + j;
        const std::size_t v = i + j + len / 2;
        const double vr = re[v] * wr - im[v] * wi;
        const double vi = re[v] * wi + im[v] * wr;
        re[v] = re[u] - vr;
        im[v] = im[u] - vi;
        re[u] += vr;
        im[u] += vi;
        const double next_r = wr * wlen_r - wi * wlen_i;
        const double next_i = wr * wlen_i + wi * wlen_r;
        wr = next_r;
        wi = next_i;
      }
    }
  }
}

const std::vector<double> &mel_filter_matrix() {
  static const std::vector<double> filters = [] {
    std::vector<double> out(static_cast<std::size_t>(kFftBins) * kMelBins, 0.0);
    const double mel_min = 2595.0 * std::log10(1.0 + 0.0 / 700.0);
    const double mel_max = 2595.0 * std::log10(1.0 + 8000.0 / 700.0);
    std::array<double, kMelBins + 2> points{};
    for (int i = 0; i < kMelBins + 2; ++i) {
      const double mel = mel_min + (mel_max - mel_min) * static_cast<double>(i) / (kMelBins + 1);
      points[static_cast<std::size_t>(i)] = 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0);
    }
    for (int b = 0; b < kFftBins; ++b) {
      const double freq = static_cast<double>(b) * (static_cast<double>(kSampleRate) / 2.0) / (kFftBins - 1);
      for (int m = 0; m < kMelBins; ++m) {
        const double left = points[static_cast<std::size_t>(m)];
        const double center = points[static_cast<std::size_t>(m + 1)];
        const double right = points[static_cast<std::size_t>(m + 2)];
        const double down = (freq - left) / (center - left);
        const double up = (right - freq) / (right - center);
        const double v = std::max(0.0, std::min(down, up));
        out[static_cast<std::size_t>(b) * kMelBins + m] = v;
      }
    }
    return out;
  }();
  return filters;
}

static bool read_ext_audio_pcm(ExtAudioFileRef ext, AudioFileID file_id, bool from_memory, MemoryAudio *memory,
                               std::vector<float> *samples, std::string *error) {
  AudioStreamBasicDescription format{};
  format.mSampleRate = kSampleRate;
  format.mFormatID = kAudioFormatLinearPCM;
  format.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
  format.mBytesPerPacket = 4;
  format.mFramesPerPacket = 1;
  format.mBytesPerFrame = 4;
  format.mChannelsPerFrame = 1;
  format.mBitsPerChannel = 32;
  OSStatus status = ExtAudioFileSetProperty(ext, kExtAudioFileProperty_ClientDataFormat, sizeof(format), &format);
  if (status != noErr) {
    free_ext(file_id, ext, from_memory, memory);
    if (error) *error = "audio decode rejected: AudioToolbox cannot convert media to 16 kHz mono float32 (" +
                        os_status_message("ExtAudioFileSetProperty", status) + ")";
    return false;
  }
  samples->clear();
  constexpr UInt32 kChunkFrames = 4096;
  std::array<float, kChunkFrames> buffer{};
  while (true) {
    UInt32 frames = kChunkFrames;
    AudioBufferList buffers{};
    buffers.mNumberBuffers = 1;
    buffers.mBuffers[0].mNumberChannels = 1;
    buffers.mBuffers[0].mDataByteSize = kChunkFrames * sizeof(float);
    buffers.mBuffers[0].mData = buffer.data();
    status = ExtAudioFileRead(ext, &frames, &buffers);
    if (status != noErr) {
      free_ext(file_id, ext, from_memory, memory);
      if (error) *error = "audio decode rejected: ExtAudioFileRead failed (" +
                          os_status_message("ExtAudioFileRead", status) + ")";
      return false;
    }
    if (frames == 0) break;
    for (UInt32 i = 0; i < frames; ++i) {
      if (!std::isfinite(buffer[i])) {
        free_ext(file_id, ext, from_memory, memory);
        if (error) *error = "audio decode rejected: decoded samples contain NaN or infinity";
        return false;
      }
      samples->push_back(buffer[i]);
    }
    if (samples->size() > static_cast<std::size_t>(kSampleRate) * 3600) {
      free_ext(file_id, ext, from_memory, memory);
      if (error) *error = "audio decode rejected: audio is longer than the 3600-second safety limit";
      return false;
    }
  }
  free_ext(file_id, ext, from_memory, memory);
  return true;
}

// T54e: video-container stereo audio decoding. AudioToolbox's direct
// ExtAudioFile stereo -> 16 kHz mono conversion differs from the official
// PyAV/libswresample stereo -> mono (equal-power 1/sqrt(2) per channel) plus
// mono resampling path on stereo inputs (the AAC decode itself already matches
// PyAV). For validated video-track stereo sources only, decode native-rate
// stereo float PCM, apply explicit equal-power downmix, and (when needed)
// resample the mono stream to 16 kHz with AudioToolbox AudioConverter.
// Standalone decode_audio_source, 16 kHz mono and >2-channel video tracks keep
// the existing read_ext_audio_pcm behavior unchanged.
constexpr UInt32 kStereoChunkFrames = 4096;
constexpr float kStereoEqualPowerScale = 0.70710678118654752440f;
constexpr std::size_t kDecodedSamplesLimit = static_cast<std::size_t>(kSampleRate) * 3600;

bool set_stereo_client_format(ExtAudioFileRef ext, double sample_rate, std::string *error) {
  AudioStreamBasicDescription format{};
  format.mSampleRate = sample_rate;
  format.mFormatID = kAudioFormatLinearPCM;
  format.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
  format.mBytesPerPacket = 8;
  format.mFramesPerPacket = 1;
  format.mBytesPerFrame = 8;
  format.mChannelsPerFrame = 2;
  format.mBitsPerChannel = 32;
  const OSStatus status = ExtAudioFileSetProperty(ext, kExtAudioFileProperty_ClientDataFormat, sizeof(format), &format);
  if (status != noErr) {
    if (error) {
      *error = "audio decode rejected: AudioToolbox cannot convert media to source-rate stereo float PCM (" +
               os_status_message("ExtAudioFileSetProperty", status) + ")";
    }
    return false;
  }
  return true;
}

struct StereoDownmixSource {
  ExtAudioFileRef ext = nullptr;
  std::array<float, static_cast<std::size_t>(kStereoChunkFrames) * 2> native{};
  std::vector<float> pending;
  std::size_t pending_offset = 0;
  bool eof = false;
  bool failed = false;
  std::string error;
};

OSStatus stereo_downmix_input(AudioConverterRef, UInt32 *io_packets, AudioBufferList *io_data,
                              AudioStreamPacketDescription **, void *user_data) {
  if (io_packets == nullptr || io_data == nullptr || user_data == nullptr) return kAudio_ParamError;
  StereoDownmixSource *source = static_cast<StereoDownmixSource *>(user_data);
  while (source->pending_offset >= source->pending.size()) {
    if (source->eof) {
      *io_packets = 0;
      return noErr;
    }
    UInt32 frames = kStereoChunkFrames;
    AudioBufferList input{};
    input.mNumberBuffers = 1;
    input.mBuffers[0].mNumberChannels = 2;
    input.mBuffers[0].mDataByteSize = kStereoChunkFrames * 2 * sizeof(float);
    input.mBuffers[0].mData = source->native.data();
    const OSStatus status = ExtAudioFileRead(source->ext, &frames, &input);
    if (status != noErr) {
      source->failed = true;
      source->error = "audio decode rejected: ExtAudioFileRead failed (" +
                      os_status_message("ExtAudioFileRead", status) + ")";
      return status;
    }
    if (frames == 0) {
      source->eof = true;
      *io_packets = 0;
      return noErr;
    }
    source->pending.resize(frames);
    source->pending_offset = 0;
    for (UInt32 i = 0; i < frames; ++i) {
      const float left = source->native[static_cast<std::size_t>(i) * 2];
      const float right = source->native[static_cast<std::size_t>(i) * 2 + 1];
      if (!std::isfinite(left) || !std::isfinite(right)) {
        source->failed = true;
        source->error = "audio decode rejected: decoded samples contain NaN or infinity";
        return kAudioFileInvalidFileError;
      }
      // PyAV/libswresample stereo -> mono coefficients: 1/sqrt(2) per channel.
      source->pending[i] = kStereoEqualPowerScale * (left + right);
    }
  }
  const std::size_t available = source->pending.size() - source->pending_offset;
  const UInt32 take = static_cast<UInt32>(std::min<std::size_t>(available, *io_packets));
  io_data->mNumberBuffers = 1;
  io_data->mBuffers[0].mNumberChannels = 1;
  io_data->mBuffers[0].mDataByteSize = take * sizeof(float);
  io_data->mBuffers[0].mData = source->pending.data() + source->pending_offset;
  source->pending_offset += take;
  *io_packets = take;
  return noErr;
}

bool read_stereo_to_mono_16k_pcm(ExtAudioFileRef ext, double source_rate, std::vector<float> *samples,
                                 std::string *error) {
  samples->clear();
  if (!set_stereo_client_format(ext, source_rate, error)) {
    ExtAudioFileDispose(ext);
    return false;
  }
  const bool already_16k = std::fabs(source_rate - static_cast<double>(kSampleRate)) <= 1e-6;
  AudioConverterRef converter = nullptr;
  if (!already_16k) {
    AudioStreamBasicDescription mono_in{};
    mono_in.mSampleRate = source_rate;
    mono_in.mFormatID = kAudioFormatLinearPCM;
    mono_in.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
    mono_in.mBytesPerPacket = 4;
    mono_in.mFramesPerPacket = 1;
    mono_in.mBytesPerFrame = 4;
    mono_in.mChannelsPerFrame = 1;
    mono_in.mBitsPerChannel = 32;
    AudioStreamBasicDescription mono_out = mono_in;
    mono_out.mSampleRate = static_cast<double>(kSampleRate);
    const OSStatus create_status = AudioConverterNew(&mono_in, &mono_out, &converter);
    if (create_status != noErr || converter == nullptr) {
      ExtAudioFileDispose(ext);
      if (error) {
        *error = "audio decode rejected: AudioToolbox cannot create stereo-to-16kHz mono converter (" +
                 os_status_message("AudioConverterNew", create_status) + ")";
      }
      return false;
    }
    // High-quality mono resampling, best-effort: if a system rejects the
    // complexity property, keep the converter default rather than failing.
    UInt32 complexity = kAudioConverterSampleRateConverterComplexity_Mastering;
    (void)AudioConverterSetProperty(converter, kAudioConverterSampleRateConverterComplexity,
                                    sizeof(complexity), &complexity);
    UInt32 quality = 127;  // kAudioConverterSampleRateConverterQuality_Max
    (void)AudioConverterSetProperty(converter, kAudioConverterSampleRateConverterQuality,
                                    sizeof(quality), &quality);
  }
  auto cleanup = [&]() {
    if (converter != nullptr) {
      AudioConverterDispose(converter);
      converter = nullptr;
    }
    ExtAudioFileDispose(ext);
    ext = nullptr;
  };
  StereoDownmixSource source;
  source.ext = ext;
  std::vector<float> output(kStereoChunkFrames);
  while (true) {
    UInt32 frames = kStereoChunkFrames;
    if (converter != nullptr) {
      AudioBufferList buffers{};
      buffers.mNumberBuffers = 1;
      buffers.mBuffers[0].mNumberChannels = 1;
      buffers.mBuffers[0].mDataByteSize = kStereoChunkFrames * sizeof(float);
      buffers.mBuffers[0].mData = output.data();
      const OSStatus status = AudioConverterFillComplexBuffer(converter, stereo_downmix_input, &source,
                                                              &frames, &buffers, nullptr);
      if (source.failed) {
        if (error) *error = source.error;
        cleanup();
        return false;
      }
      if (status != noErr && frames == 0) {
        if (error) {
          *error = "audio decode rejected: AudioToolbox stereo resample failed (" +
                   os_status_message("AudioConverterFillComplexBuffer", status) + ")";
        }
        cleanup();
        return false;
      }
      if (frames == 0) break;
      for (UInt32 i = 0; i < frames; ++i) {
        if (!std::isfinite(output[i])) {
          if (error) *error = "audio decode rejected: decoded samples contain NaN or infinity";
          cleanup();
          return false;
        }
        samples->push_back(output[i]);
      }
    } else {
      // Already 16 kHz stereo: stream native-rate stereo chunks and downmix.
      AudioBufferList input{};
      input.mNumberBuffers = 1;
      input.mBuffers[0].mNumberChannels = 2;
      input.mBuffers[0].mDataByteSize = kStereoChunkFrames * 2 * sizeof(float);
      input.mBuffers[0].mData = source.native.data();
      const OSStatus status = ExtAudioFileRead(ext, &frames, &input);
      if (status != noErr) {
        if (error) {
          *error = "audio decode rejected: ExtAudioFileRead failed (" +
                   os_status_message("ExtAudioFileRead", status) + ")";
        }
        cleanup();
        return false;
      }
      if (frames == 0) break;
      for (UInt32 i = 0; i < frames; ++i) {
        const float left = source.native[static_cast<std::size_t>(i) * 2];
        const float right = source.native[static_cast<std::size_t>(i) * 2 + 1];
        if (!std::isfinite(left) || !std::isfinite(right)) {
          if (error) *error = "audio decode rejected: decoded samples contain NaN or infinity";
          cleanup();
          return false;
        }
        samples->push_back(kStereoEqualPowerScale * (left + right));
      }
    }
    if (samples->size() > kDecodedSamplesLimit) {
      if (error) *error = "audio decode rejected: audio is longer than the 3600-second safety limit";
      cleanup();
      return false;
    }
  }
  cleanup();
  return true;
}

}  // namespace

bool validate_audio_source_reference(const std::string &source, std::string *error) {
  if (source.empty()) {
    if (error) *error = "audio source is empty";
    return false;
  }
  if (starts_with_ci(source, "http://") || starts_with_ci(source, "https://")) {
    if (error) {
      *error = "remote audio URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; "
               "provide a local audio file path or data:audio/...;base64,... URI";
    }
    return false;
  }
  if (starts_with_ci(source, "data:")) {
    if (!starts_with_ci(source, "data:audio/")) {
      if (error) *error = "unsupported audio data URI: only data:audio/...;base64,... is supported";
      return false;
    }
    const std::size_t marker = source.find(";base64,");
    if (marker == std::string::npos) {
      if (error) *error = "audio data URI must declare ;base64, and contain inline base64 media";
      return false;
    }
    return true;
  }
  if (source.rfind("://", 0) != std::string::npos || starts_with_ci(source, "file:")) {
    if (error) {
      *error = "unsupported audio URI scheme: only local file paths and data:audio/...;base64,... data URIs are "
               "supported (HTTP 400)";
    }
    return false;
  }
  return true;
}

bool decode_audio_source(const std::string &source, DecodedAudio *out, std::string *error) {
  if (out == nullptr) {
    if (error) *error = "decoded audio output is null";
    return false;
  }
  *out = DecodedAudio{};
  if (!validate_audio_source_reference(source, error)) return false;

  std::vector<std::uint8_t> data;
  MemoryAudio memory;
  const bool from_memory = starts_with_ci(source, "data:");
  std::string path;
  if (from_memory) {
    const std::size_t marker = source.find(";base64,") + 8;
    if (!decode_audio_base64(source.substr(marker), &data, error)) return false;
    memory.data = data.data();
    memory.size = data.size();
  } else {
    path = source;
    std::string missing = "audio file not found or is not a regular file: '" + source + "'";
    FILE *probe = std::fopen(path.c_str(), "rb");
    if (probe == nullptr) {
      if (error) *error = missing;
      return false;
    }
    std::fclose(probe);
  }

  AudioFileID file_id = nullptr;
  ExtAudioFileRef ext = nullptr;
  OSStatus status = noErr;
  if (from_memory) {
    status = AudioFileOpenWithCallbacks(&memory, memory_read, nullptr, memory_size, nullptr, 0, &file_id);
    if (status != noErr) {
      if (error) *error = "cannot open audio data URI: " + os_status_message("AudioFileOpenWithCallbacks", status);
      return false;
    }
    status = ExtAudioFileWrapAudioFileID(file_id, false, &ext);
  } else {
    CFURLRef url = CFURLCreateFromFileSystemRepresentation(nullptr,
        reinterpret_cast<const UInt8 *>(path.data()), static_cast<CFIndex>(path.size()), false);
    if (url == nullptr) {
      if (error) *error = "cannot create file URL for audio path";
      return false;
    }
    status = ExtAudioFileOpenURL(url, &ext);
    CFRelease(url);
  }
  if (status != noErr || ext == nullptr) {
    free_ext(file_id, ext, from_memory, &memory);
    if (error) *error = "audio decode rejected: cannot open media (" + os_status_message("ExtAudioFileOpen", status) + ")";
    return false;
  }

  std::vector<float> samples;
  if (!read_ext_audio_pcm(ext, file_id, from_memory, &memory, &samples, error)) return false;
  if (samples.size() < 161) {
    if (error) *error = "audio decode rejected: decoded audio has too few samples for one 10 ms mel frame";
    return false;
  }
  out->samples = std::move(samples);
  out->source_kind = from_memory ? "data-uri" : "path";
  return true;
}

bool compute_gemma_mel_spectrogram(const std::vector<float> &samples, std::vector<float> *out, int *out_frames,
                                   std::string *error) {
  if (out == nullptr || out_frames == nullptr) {
    if (error) *error = "mel output is null";
    return false;
  }
  out->clear();
  *out_frames = 0;
  if (samples.size() < 161) {
    if (error) *error = "audio is too short to produce a mel frame";
    return false;
  }
  // Official Gemma4AudioFeatureExtractor.__call__ pads the raw waveform to a
  // multiple of 128 samples (pad_to_multiple_of=128) before mel framing.
  const std::size_t padded_wave = ((samples.size() + 127) / 128) * 128;
  const int frames = static_cast<int>((padded_wave - 161) / kHopLength + 1);
  if (frames <= 0) {
    if (error) *error = "audio produced zero mel frames";
    return false;
  }
  std::array<double, kFrameLength> window{};
  for (int n = 0; n < kFrameLength; ++n) {
    window[static_cast<std::size_t>(n)] = 0.5 - 0.5 * std::cos(2.0 * 3.141592653589793238462643383279502884 *
                                                               n / static_cast<double>(kFrameLength));
  }
  const std::vector<double> &filters = mel_filter_matrix();
  out->assign(static_cast<std::size_t>(frames) * kMelBins, 0.0f);
  std::array<double, 512> re{};
  std::array<double, 512> im{};
  std::array<double, kFftBins> magnitude{};
  for (int f = 0; f < frames; ++f) {
    re.fill(0.0);
    im.fill(0.0);
    for (int n = 0; n < kFrameLength; ++n) {
      const int padded_index = f * kHopLength + n;
      const int sample_index = padded_index - (kFrameLength / 2);
      const double sample = sample_index >= 0 && sample_index < static_cast<int>(samples.size())
                                ? static_cast<double>(samples[static_cast<std::size_t>(sample_index)])
                                : 0.0;
      re[static_cast<std::size_t>(n)] = sample * window[static_cast<std::size_t>(n)];
    }
    cross_fft(re, im, kFftLength);
    for (int b = 0; b < kFftBins; ++b) {
      magnitude[static_cast<std::size_t>(b)] =
          std::sqrt(re[static_cast<std::size_t>(b)] * re[static_cast<std::size_t>(b)] +
                    im[static_cast<std::size_t>(b)] * im[static_cast<std::size_t>(b)]);
    }
    for (int m = 0; m < kMelBins; ++m) {
      double sum = 0.0;
      for (int b = 0; b < kFftBins; ++b) {
        sum += magnitude[static_cast<std::size_t>(b)] * filters[static_cast<std::size_t>(b) * kMelBins + m];
      }
      out->at(static_cast<std::size_t>(f) * kMelBins + m) = static_cast<float>(std::log(sum + kMelFloor));
    }
    // The official feature extractor zeros mel rows whose analysis window is
    // not entirely real audio (right padding and partial last frame).
    if (f * kHopLength + kHopLength >= static_cast<int>(samples.size())) {
      for (int m = 0; m < kMelBins; ++m) out->at(static_cast<std::size_t>(f) * kMelBins + m) = 0.0f;
    }
  }
  *out_frames = frames;
  return true;
}

bool compute_gemma_audio_features(const DecodedAudio &audio, int bucket_tokens, GemmaAudioFeatures *out,
                                  std::string *error) {
  if (out == nullptr) {
    if (error) *error = "audio feature output is null";
    return false;
  }
  *out = GemmaAudioFeatures{};
  if (bucket_tokens <= 0 || bucket_tokens % 32 != 0) {
    if (error) *error = "audio bucket tokens must be a positive multiple of 32";
    return false;
  }
  const int bucket_frames = bucket_tokens * 4;
  const int blocks = ((bucket_tokens + kChunk - 1) / kChunk);
  std::vector<float> mel;
  int frames = 0;
  if (!compute_gemma_mel_spectrogram(audio.samples, &mel, &frames, error)) return false;
  if (frames > bucket_frames) {
    if (error) {
      char buffer[160];
      std::snprintf(buffer, sizeof(buffer),
                    "audio duration exceeds the %d-token static audio bucket (%d mel frames > %d frames; max %.2f s)",
                    bucket_tokens, frames, bucket_frames, static_cast<double>(bucket_frames) / 400.0);
      *error = buffer;
    }
    return false;
  }
  const int valid_frames = static_cast<int>((audio.samples.size() - 161) / kHopLength + 1);
  const int valid_tokens = (valid_frames + 3) / 4;
  out->bucket_tokens = bucket_tokens;
  out->bucket_frames = bucket_frames;
  out->real_frames = frames;
  out->valid_tokens = valid_tokens;
  out->input_features.assign(static_cast<std::size_t>(bucket_frames) * kMelBins, 0.0f);
  std::copy(mel.begin(), mel.end(), out->input_features.begin());
  out->conv_mask0.assign(static_cast<std::size_t>(bucket_frames / 2), 0.0f);
  for (int t = 0; t < bucket_frames / 2; ++t) {
    out->conv_mask0[static_cast<std::size_t>(t)] = (2 * t < valid_frames) ? 1.0f : 0.0f;
  }
  const std::size_t bias_count = static_cast<std::size_t>(blocks) * kChunk * kContext;
  out->attention_bias.assign(bias_count, -10000.0f);
  for (int b = 0; b < blocks; ++b) {
    for (int i = 0; i < kChunk; ++i) {
      const int query = b * kChunk + i;
      if (query >= valid_tokens) continue;
      for (int k = 0; k < kContext; ++k) {
        const int key = b * kChunk + k - kPast;
        // Official sliding_window_mask_function((left-1, 0)) attends
        // distances 0..left-2 => key positions [query-11, query].
        if (key >= 0 && key < valid_tokens && key <= query && key >= query - 11) {
          out->attention_bias[(static_cast<std::size_t>(b) * kChunk + i) * kContext + k] = 0.0f;
        }
      }
    }
  }
  return true;
}

bool decode_video_audio_source(const std::string &video_source, DecodedAudio *out, std::string *error) {
  if (out == nullptr) {
    if (error) *error = "decoded audio output is null";
    return false;
  }
  *out = DecodedAudio{};
  std::string validation_error;
  if (!validate_video_source_reference(video_source, &validation_error)) {
    if (error) *error = validation_error;
    return false;
  }
  struct TempVideo {
    std::string path;
    ~TempVideo() {
      if (!path.empty()) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
      }
    }
  } temp;
  std::string path = video_source;
  const bool from_data_uri = classify_video_source(video_source) == VideoSourceKind::kDataUri;
  if (from_data_uri) {
    const std::size_t comma = video_source.find(',');
    std::vector<std::uint8_t> bytes;
    std::string decode_error;
    if (!::ghostane::decode_base64(video_source.substr(comma + 1), &bytes, &decode_error)) {
      if (error) *error = "invalid video data URI base64 payload: " + decode_error;
      return false;
    }
    std::string header = video_source;
    for (char &c : header) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    const std::string suffix = header.rfind("data:video/mp4", 0) == 0 ? ".mp4"
                               : header.rfind("data:video/m4v", 0) == 0 ? ".m4v"
                                                                       : ".mov";
    std::error_code ec;
    const std::filesystem::path dir = std::filesystem::temp_directory_path(ec);
    if (ec) {
      if (error) *error = "cannot resolve temporary directory for video data URI: " + ec.message();
      return false;
    }
    std::string pattern = (dir / "ghostane-video-audio-XXXXXX").string();
    std::vector<char> buffer(pattern.begin(), pattern.end());
    buffer.push_back('\0');
    const int fd = ::mkstemp(buffer.data());
    if (fd < 0) {
      if (error) *error = std::string("cannot stage video data URI for audio decoding: ") + std::strerror(errno);
      return false;
    }
    temp.path.assign(buffer.data());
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
    const std::string renamed = temp.path + suffix;
    if (::rename(temp.path.c_str(), renamed.c_str()) != 0) {
      if (error) *error = std::string("cannot name temporary video data URI file: ") + std::strerror(errno);
      return false;
    }
    temp.path = renamed;
    path = temp.path;
  } else {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) {
      if (error) *error = "audio-in-video source file not found: " + video_source;
      return false;
    }
    if (!std::filesystem::is_regular_file(path, ec) || ec) {
      if (error) *error = "audio-in-video source path is not a regular file: " + video_source;
      return false;
    }
  }
  ExtAudioFileRef ext = nullptr;
  OSStatus status = noErr;
  @autoreleasepool {
    NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    if (url == nil) {
      if (error) *error = "cannot create file URL for audio-in-video source";
      return false;
    }
    status = ExtAudioFileOpenURL((__bridge CFURLRef)url, &ext);
  }
  if (status != noErr || ext == nullptr) {
    free_ext(nullptr, ext, false, nullptr);
    if (error) {
      *error = std::string(from_data_uri ? "video data URI" : "video file") +
               " has no decodable audio track (cannot open media: " + os_status_message("ExtAudioFileOpen", status) + ")";
    }
    return false;
  }
  std::vector<float> samples;
  AudioStreamBasicDescription source_format{};
  UInt32 source_format_size = sizeof(source_format);
  const bool have_source_format =
      ExtAudioFileGetProperty(ext, kExtAudioFileProperty_FileDataFormat, &source_format_size, &source_format) == noErr;
  const bool stereo_source =
      have_source_format && source_format.mChannelsPerFrame == 2 && std::isfinite(source_format.mSampleRate) &&
      source_format.mSampleRate > 0.0;
  if (stereo_source) {
    if (!read_stereo_to_mono_16k_pcm(ext, source_format.mSampleRate, &samples, error)) return false;
  } else {
    if (!read_ext_audio_pcm(ext, nullptr, false, nullptr, &samples, error)) return false;
  }
  if (samples.size() < 161) {
    if (error) *error = "audio-in-video decode rejected: decoded audio has too few samples for one 10 ms mel frame";
    return false;
  }
  out->samples = std::move(samples);
  out->source_kind = from_data_uri ? "video-data-uri" : "video-path";
  return true;
}

}  // namespace ghostane

