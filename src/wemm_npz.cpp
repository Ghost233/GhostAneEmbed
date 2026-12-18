#include "wemm_npz.h"

#include <zlib.h>

#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace ghostane {
namespace {

std::uint16_t read_u16(const std::string &data, std::size_t offset) {
  if (offset + 2 > data.size()) throw std::runtime_error("npz: truncated u16");
  return static_cast<std::uint16_t>(static_cast<unsigned char>(data[offset])) |
         (static_cast<std::uint16_t>(static_cast<unsigned char>(data[offset + 1])) << 8);
}

std::uint32_t read_u32(const std::string &data, std::size_t offset) {
  if (offset + 4 > data.size()) throw std::runtime_error("npz: truncated u32");
  std::uint32_t value = 0;
  for (int i = 0; i < 4; ++i) {
    value |= static_cast<std::uint32_t>(static_cast<unsigned char>(data[offset + i])) << (8 * i);
  }
  return value;
}

std::string inflate_raw(const std::string &input, std::size_t expected_size) {
  std::string out(expected_size, '\0');
  z_stream stream{};
  stream.next_in = reinterpret_cast<Bytef *>(const_cast<char *>(input.data()));
  stream.avail_in = static_cast<uInt>(input.size());
  stream.next_out = reinterpret_cast<Bytef *>(out.data());
  stream.avail_out = static_cast<uInt>(out.size());
  if (inflateInit2(&stream, -MAX_WBITS) != Z_OK) throw std::runtime_error("npz: inflate init failed");
  const int rc = inflate(&stream, Z_FINISH);
  inflateEnd(&stream);
  if (rc != Z_STREAM_END && rc != Z_OK && rc != Z_BUF_ERROR) {
    throw std::runtime_error("npz: inflate failed");
  }
  out.resize(stream.total_out);
  return out;
}

NpyArray parse_npy(const std::string &data) {
  if (data.size() < 10 || std::memcmp(data.data(), "\x93NUMPY", 6) != 0) {
    throw std::runtime_error("npy: bad magic");
  }
  const unsigned char major = static_cast<unsigned char>(data[6]);
  std::size_t header_length = 0;
  std::size_t header_start = 0;
  if (major == 1) {
    header_length = read_u16(data, 8);
    header_start = 10;
  } else if (major == 2 || major == 3) {
    header_length = read_u32(data, 8);
    header_start = 12;
  } else {
    throw std::runtime_error("npy: unsupported version");
  }
  const std::string header = data.substr(header_start, header_length);
  const std::size_t data_start = header_start + header_length;

  NpyArray array;
  const std::size_t descr_pos = header.find("'descr'");
  if (descr_pos == std::string::npos) throw std::runtime_error("npy: missing descr");
  const std::size_t quote = header.find('\'', header.find(':', descr_pos));
  const std::size_t quote2 = header.find('\'', quote + 1);
  if (quote == std::string::npos || quote2 == std::string::npos) throw std::runtime_error("npy: bad descr");
  array.dtype = header.substr(quote + 1, quote2 - quote - 1);

  const std::size_t shape_pos = header.find("'shape'");
  if (shape_pos == std::string::npos) throw std::runtime_error("npy: missing shape");
  const std::size_t open = header.find('(', shape_pos);
  const std::size_t close = header.find(')', open);
  if (open == std::string::npos || close == std::string::npos) throw std::runtime_error("npy: bad shape");
  const std::string shape_text = header.substr(open + 1, close - open - 1);
  std::size_t i = 0;
  while (i < shape_text.size()) {
    while (i < shape_text.size() && (shape_text[i] == ' ' || shape_text[i] == ',')) ++i;
    if (i >= shape_text.size()) break;
    std::size_t j = i;
    while (j < shape_text.size() && shape_text[j] >= '0' && shape_text[j] <= '9') ++j;
    if (j == i) break;
    array.shape.push_back(static_cast<std::size_t>(std::stoull(shape_text.substr(i, j - i))));
    i = j;
  }
  const std::size_t count = array.element_count();
  if (array.dtype == "<f4" || array.dtype == "|f4") {
    if (data_start + count * 4 > data.size()) throw std::runtime_error("npy: truncated float32 data");
    array.values.resize(count);
    if (count > 0) std::memcpy(array.values.data(), data.data() + data_start, count * 4);
  }
  return array;
}

std::string make_npy(const NpyArray &array) {
  std::string shape = "(";
  for (std::size_t i = 0; i < array.shape.size(); ++i) {
    shape += std::to_string(array.shape[i]);
    shape += array.shape.size() == 1 ? "," : "";
    if (i + 1 < array.shape.size()) shape += " ";
  }
  shape += ")";
  const std::string descr = array.dtype.empty() ? "<f4" : array.dtype;
  std::string header = "{'descr': '" + descr + "', 'fortran_order': False, 'shape': " + shape + ", }";
  // Pad header to a multiple of 64 bytes including the 10-byte prefix.
  const std::size_t prefix = 10;
  std::size_t total = prefix + header.size() + 1;
  const std::size_t pad = (64 - (total % 64)) % 64;
  header.append(pad, ' ');
  header.push_back('\n');
  std::string out;
  out.append("\x93NUMPY\x01\x00", 8);
  const std::uint16_t length = static_cast<std::uint16_t>(header.size());
  out.push_back(static_cast<char>(length & 0xff));
  out.push_back(static_cast<char>((length >> 8) & 0xff));
  out += header;
  out.append(reinterpret_cast<const char *>(array.values.data()), array.values.size() * 4);
  return out;
}

void append_u16(std::string &out, std::uint16_t value) {
  out.push_back(static_cast<char>(value & 0xff));
  out.push_back(static_cast<char>((value >> 8) & 0xff));
}

void append_u32(std::string &out, std::uint32_t value) {
  for (int i = 0; i < 4; ++i) out.push_back(static_cast<char>((value >> (8 * i)) & 0xff));
}

}  // namespace

std::size_t NpyArray::element_count() const {
  std::size_t count = 1;
  for (const std::size_t dim : shape) count *= dim;
  return shape.empty() ? 0 : count;
}

std::map<std::string, NpyArray> read_npz(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open npz '" + path + "'");
  const std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  // Locate end-of-central-directory record.
  const std::size_t min_eocd = 22;
  if (data.size() < min_eocd) throw std::runtime_error("npz: file too small: " + path);
  std::size_t eocd = std::string::npos;
  const std::size_t scan_floor = data.size() > 65557 ? data.size() - 65557 : 0;
  for (std::size_t pos = data.size() - min_eocd + 1; pos-- > scan_floor;) {
    if (read_u32(data, pos) == 0x06054b50u) {
      eocd = pos;
      break;
    }
  }
  if (eocd == std::string::npos) throw std::runtime_error("npz: not a zip archive: " + path);
  const std::uint16_t entries = read_u16(data, eocd + 10);
  const std::uint32_t directory_offset = read_u32(data, eocd + 16);
  std::size_t cursor = directory_offset;
  std::map<std::string, NpyArray> result;
  for (std::uint16_t index = 0; index < entries; ++index) {
    if (cursor + 46 > data.size() || read_u32(data, cursor) != 0x02014b50u) {
      throw std::runtime_error("npz: corrupt central directory in " + path);
    }
    const std::uint16_t method = read_u16(data, cursor + 10);
    const std::uint32_t compressed_size = read_u32(data, cursor + 20);
    const std::uint32_t uncompressed_size = read_u32(data, cursor + 24);
    const std::uint16_t name_length = read_u16(data, cursor + 28);
    const std::uint16_t extra_length = read_u16(data, cursor + 30);
    const std::uint16_t comment_length = read_u16(data, cursor + 32);
    const std::uint32_t local_offset = read_u32(data, cursor + 42);
    const std::string name = data.substr(cursor + 46, name_length);
    cursor += 46 + name_length + extra_length + comment_length;
    if (name.size() < 4 || name.compare(name.size() - 4, 4, ".npy") != 0) continue;
    if (local_offset + 30 > data.size() || read_u32(data, local_offset) != 0x04034b50u) {
      throw std::runtime_error("npz: corrupt local header for " + name);
    }
    const std::uint16_t local_name = read_u16(data, local_offset + 26);
    const std::uint16_t local_extra = read_u16(data, local_offset + 28);
    const std::size_t data_offset = static_cast<std::size_t>(local_offset) + 30 + local_name + local_extra;
    if (data_offset + compressed_size > data.size()) throw std::runtime_error("npz: truncated entry " + name);
    const std::string raw = data.substr(data_offset, compressed_size);
    std::string content;
    if (method == 0) {
      content = raw;
    } else if (method == 8) {
      content = inflate_raw(raw, uncompressed_size);
    } else {
      throw std::runtime_error("npz: unsupported compression method for " + name);
    }
    result.emplace(name.substr(0, name.size() - 4), parse_npy(content));
  }
  return result;
}

void write_npz(const std::string &path, const std::map<std::string, NpyArray> &arrays) {
  std::string out;
  struct Central {
    std::string name;
    std::uint32_t crc = 0;
    std::uint32_t size = 0;
    std::uint32_t offset = 0;
  };
  std::vector<Central> directory;
  for (const auto &entry : arrays) {
    const std::string name = entry.first + ".npy";
    const std::string payload = make_npy(entry.second);
    Central central;
    central.name = name;
    central.crc = static_cast<std::uint32_t>(crc32(0L, reinterpret_cast<const Bytef *>(payload.data()), static_cast<uInt>(payload.size())));
    central.size = static_cast<std::uint32_t>(payload.size());
    central.offset = static_cast<std::uint32_t>(out.size());
    append_u32(out, 0x04034b50u);
    append_u16(out, 20);
    append_u16(out, 0);
    append_u16(out, 0);  // stored
    append_u16(out, 0);
    append_u16(out, 0);
    append_u32(out, central.crc);
    append_u32(out, central.size);
    append_u32(out, central.size);
    append_u16(out, static_cast<std::uint16_t>(name.size()));
    append_u16(out, 0);
    out += name;
    out += payload;
    directory.push_back(central);
  }
  const std::uint32_t directory_offset = static_cast<std::uint32_t>(out.size());
  for (const Central &central : directory) {
    append_u32(out, 0x02014b50u);
    append_u16(out, 20);
    append_u16(out, 20);
    append_u16(out, 0);
    append_u16(out, 0);  // stored
    append_u16(out, 0);
    append_u16(out, 0);
    append_u32(out, central.crc);
    append_u32(out, central.size);
    append_u32(out, central.size);
    append_u16(out, static_cast<std::uint16_t>(central.name.size()));
    append_u16(out, 0);
    append_u16(out, 0);
    append_u16(out, 0);
    append_u16(out, 0);
    append_u32(out, 0);
    append_u32(out, central.offset);
    out += central.name;
  }
  const std::uint32_t directory_size = static_cast<std::uint32_t>(out.size()) - directory_offset;
  append_u32(out, 0x06054b50u);
  append_u16(out, 0);
  append_u16(out, 0);
  append_u16(out, static_cast<std::uint16_t>(directory.size()));
  append_u16(out, static_cast<std::uint16_t>(directory.size()));
  append_u32(out, directory_size);
  append_u32(out, directory_offset);
  append_u16(out, 0);
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  if (!file) throw std::runtime_error("cannot write npz '" + path + "'");
  file.write(out.data(), static_cast<std::streamsize>(out.size()));
  if (!file) throw std::runtime_error("failed writing npz '" + path + "'");
}

}  // namespace ghostane
