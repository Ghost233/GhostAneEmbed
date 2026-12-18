#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace ghostane {

// One numeric array from a .npy/.npz entry. Only little-endian float32
// arrays are decoded (the reference artifacts store float32); other dtypes
// are reported through `dtype` with empty values.
struct NpyArray {
  std::string dtype;
  std::vector<std::size_t> shape;
  std::vector<float> values;
  std::size_t element_count() const;
};

// Reads all arrays from a .npz archive (ZIP stored or deflate entries).
std::map<std::string, NpyArray> read_npz(const std::string &path);

// Serializes float32 arrays into an uncompressed (stored) .npz archive.
void write_npz(const std::string &path, const std::map<std::string, NpyArray> &arrays);

}  // namespace ghostane
