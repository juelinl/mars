// The rotation and the bundle's rotation.bin (rotation.hpp).
#include "search/rotation.hpp"
#include <fstream>
#include <stdexcept>
#include "core/doc_format.hpp"
#include "core/rabitq/rotator.hpp"

namespace mars {
rotation::rotation(std::unique_ptr<rabitq::Rotator<float>> rotator) : rotator_(std::move(rotator)) {
    if (!rotator_)
        throw std::invalid_argument("rotation: no rotator");
}

rotation::rotation(rotation&&) noexcept = default;
rotation& rotation::operator=(rotation&&) noexcept = default;
rotation::~rotation() = default;

rotation_file load_rotation_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("cannot open " + path);
    const auto header = doc_format::read_header(in, path);
    mars::rotation rotation(
        std::unique_ptr<rabitq::Rotator<float>>(doc_format::load_rotator(in, header, path)));
    rotation_file file{corpus_shape{}, header.ex_bits, std::move(rotation)};
    file.shape.num_tokens = header.num_tokens;
    file.shape.dim = header.dim;
    file.shape.padded_dim = header.padded_dim;
    file.shape.num_leaves = header.num_leaves;
    return file;
}
}  // namespace mars
