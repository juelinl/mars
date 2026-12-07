#pragma once
// Looking at an index without opening it: its shape and files, a check of its files, and the
// DRAM each placement needs.
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>
#include "mars/index.hpp"
#include "mars/version.hpp"

namespace mars {
struct index_file {
    std::string path;  // relative to the index directory
    std::string kind, layout, bits;
    uint64_t bytes = 0;
    std::string crc32c;  // the recorded hash; empty when none was recorded
};

struct index_contents {
    std::string id;
    size_t dim = 0, num_documents = 0, num_tokens = 0, num_leaves = 0;
    std::vector<index_file> files;
    // The parts searches read, each with the layout served: router_leaves, ivf, flat,
    // residual_hi, residual_lo.
    std::vector<std::pair<std::string, std::string>> tiers;
};

// Reads the index's manifest and checks that its files exist with the recorded sizes.
MARS_API index_contents describe_index(const std::string& path);

// Also recomputes every recorded hash; with require_hashes, a file without one is an error.
// Throws mars::error on the first mismatch.
MARS_API void verify_index(const std::string& path, bool require_hashes = false);

// The DRAM an open index holds, from its files' sizes (within 100 MiB of the measured resident
// set). Add the working memory: about 400 MiB plus about 40 MiB per query in flight (lane). While
// opening, an IVF placed in DRAM briefly takes about twice its size.
struct memory_estimate {
    uint64_t ivf = 0, flat = 0, residual = 0;  // each part's bytes, resident in DRAM
    uint64_t always = 0;                       // the router, document table and rotation

    // The bytes resident under a placement.
    uint64_t resident(const placement& where) const {
        return always + (where.ivf == location::kDram ? ivf : 0) +
               (where.flat == location::kDram ? flat : 0) +
               (where.residual == location::kDram ? residual : 0);
    }
};

MARS_API memory_estimate estimate_memory(const std::string& path);
}  // namespace mars
