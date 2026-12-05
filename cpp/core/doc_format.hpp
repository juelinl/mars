#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

#include "core/rabitq/rotator_base.hpp"

namespace mars {

// The header of the quantized document files (doc_1bit.bin): magic, version, the fields of
// file_header in order, then the serialized rotator. The *_bytes helpers give the sizes of the
// sections of the quantized payloads for a header.
namespace doc_format {

inline constexpr char kMagic[] = {'M', 'V', 'R', 'I', 'D', 'X', 'v', '1'};
inline constexpr std::uint32_t kVersion = 1;

// num_tokens token vectors of dimension dim, padded to padded_dim for the rotation; num_leaves IVF
// lists; full codes of 1 + ex_bits bits per dimension.
struct file_header {
    size_t num_tokens = 0;
    size_t dim = 0;
    size_t num_leaves = 0;
    size_t ex_bits = 0;
    size_t padded_dim = 0;
    mars::rabitq::RotatorType rotator_type = mars::rabitq::RotatorType::FhtKacRotator;
};

// Write or read one field in native byte order; throw std::runtime_error naming the field.
template <typename T>
inline void write_value(std::ofstream& output,
                        const T& value,
                        const char* field_name,
                        const std::string& filename) {
    output.write(reinterpret_cast<const char*>(&value), sizeof(T));
    if (!output) {
        throw std::runtime_error("Failed to write " + std::string(field_name) +
                                 " to index file: " + filename);
    }
}

template <typename T>
inline T read_value(std::ifstream& input, const char* field_name, const std::string& filename) {
    T value{};
    input.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!input) {
        throw std::runtime_error("Failed to read " + std::string(field_name) +
                                 " from index file: " + filename);
    }
    return value;
}

inline void write_header(std::ofstream& output,
                         const file_header& header,
                         const std::string& filename) {
    output.write(kMagic, sizeof(kMagic));
    if (!output) {
        throw std::runtime_error("Failed to write index magic to: " + filename);
    }

    write_value(output, kVersion, "version", filename);
    write_value(output, header.num_tokens, "num_tokens", filename);
    write_value(output, header.dim, "dim", filename);
    write_value(output, header.num_leaves, "num_leaves", filename);
    write_value(output, header.ex_bits, "ex_bits", filename);
    write_value(output, header.padded_dim, "padded_dim", filename);
    write_value(output, header.rotator_type, "rotator_type", filename);
}

// Throws std::runtime_error on a bad magic (a file without the embedded rotator) or version.
inline file_header read_header(std::ifstream& input, const std::string& filename) {
    char magic[sizeof(kMagic)] = {};
    input.read(magic, sizeof(magic));
    if (!input) {
        throw std::runtime_error("Failed to read index header from: " + filename);
    }
    if (std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
        throw std::runtime_error(
            "Legacy index format detected for " + filename +
            ". Rebuild the index so the rotator is embedded; rotator.bin is no longer used.");
    }

    const auto version = read_value<std::uint32_t>(input, "version", filename);
    if (version != kVersion) {
        throw std::runtime_error("Unsupported index format version " + std::to_string(version) +
                                 " for " + filename);
    }

    file_header header;
    header.num_tokens = read_value<size_t>(input, "num_tokens", filename);
    header.dim = read_value<size_t>(input, "dim", filename);
    header.num_leaves = read_value<size_t>(input, "num_leaves", filename);
    header.ex_bits = read_value<size_t>(input, "ex_bits", filename);
    header.padded_dim = read_value<size_t>(input, "padded_dim", filename);
    header.rotator_type = read_value<mars::rabitq::RotatorType>(input, "rotator_type", filename);
    return header;
}

inline void save_rotator(std::ofstream& output,
                         const mars::rabitq::Rotator<float>& rotator,
                         const std::string& filename) {
    rotator.save(output);
    if (!output) {
        throw std::runtime_error("Failed to write rotator to index file: " + filename);
    }
}

// Returns a new rotator the caller owns and deletes (core/doc_format.cpp).
mars::rabitq::Rotator<float>* load_rotator(std::ifstream& input,
                                           const file_header& header,
                                           const std::string& filename);

}  // namespace doc_format

}  // namespace mars
