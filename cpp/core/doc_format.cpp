// The out-of-line part of core/doc_format.hpp: constructing a rotator needs the rotator
// implementations (core/rabitq/rotator.hpp), which only this file includes.
#include "core/doc_format.hpp"
#include "core/rabitq/rotator.hpp"

namespace mars::doc_format {
mars::rabitq::Rotator<float>* load_rotator(std::ifstream& input,
                                           const file_header& header,
                                           const std::string& filename) {
    auto* rotator =
        mars::rabitq::choose_rotator<float>(header.dim, header.rotator_type, header.padded_dim);
    rotator->load(input);
    if (!input) {
        delete rotator;
        throw std::runtime_error("Failed to read rotator from index file: " + filename);
    }
    return rotator;
}
}  // namespace mars::doc_format
