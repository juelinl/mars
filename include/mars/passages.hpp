#pragma once
// Batch lookup in the optional passage file written by the Python builder.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "mars/version.hpp"

namespace mars {
class MARS_API passage_reader {
public:
    passage_reader(const std::string& path, const std::string& bundle_id, size_t documents);
    ~passage_reader();

    // Fetches zero-based document IDs and returns UTF-8 strings in the supplied order.
    // Concurrent callers share the reader's I/O queue.
    std::vector<std::string> read(const std::vector<int64_t>& ids);

private:
    struct impl;
    std::unique_ptr<impl> state_;
};
}  // namespace mars
