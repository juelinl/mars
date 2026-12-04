// mars_build: builds index bundles from raw token embeddings, and the tools around a build.
//
//   mars_build --defaults DATA DOCLENS
//       Prints a complete configuration, every default filled in.
//   mars_build --rotation D SEED OUT
//       Writes the rotation as a d x padded float32 matrix.
//   mars_build --place BUNDLE ORDER|- OUT [BITS,...] [FLAT] [IVF_ORDER] [IVF_PLACEMENT]
//       BUNDLE with its flat and residual tiers placed in ORDER (a uint32 permutation, file
//       position -> document id; - keeps them), their records copied. BITS: the residual tiers to
//       write (default 4,8). FLAT: TOKENS-PLACEMENT, one of 32-aligned (default), 32-compact,
//       8-aligned, 8-compact (8: token-major records padded to 8 tokens; aligned: no record
//       crosses a page; compact: back to back; page, packed, page8 and packed8 are aliases).
//       IVF_ORDER: the IVF clusters stored in that order. IVF_PLACEMENT: packed (default, back to
//       back) | aligned (each cluster in the fewest 4 KiB pages), either one with -delta for
//       delta-coded document IDs. FLAT and IVF_PLACEMENT also take -fp16 (factors as fp16) or
//       -nofactor (sign codes only), e.g. 8-aligned-nofactor, aligned-delta-nofactor.
//   mars_build --onepass CONFIG OUT [SHARD_ROOT...]
//       Raw embeddings to the placed bundle in one process (construction/onepass_build.hpp; the
//       configuration's "onepass" object holds the orders, layouts, stripe unit, kNN and chain
//       settings, and ivf_lookup: false to skip the ivf_lookup tier). The tier files are
//       striped over the shard roots (SHARD_ROOT/<OUT name>/..., described by
//       OUT/<file>.stripes); with no shard root they are plain files in OUT.
//   mars_build --ivf-lookup BUNDLE
//       Adds the ivf_lookup tier (token -> IVF position, for mars_search --tiers ram,ivf,...) to
//       BUNDLE, derived from its IVF and flat tiers, then checks every gathered record.
//   mars_build --ivf-lookup-check BUNDLE
//       Gathers every record through BUNDLE's ivf_lookup tier and compares it with the flat
//       file's, byte for byte.
//   mars_build --router-leaves BUNDLE ENCODED_DIR
//       Adds the int8 IVF router (tier router_leaves) to a BUNDLE that lacks it, from
//       ENCODED_DIR's representatives.f32, coarse.f32 and leaf_parent.u32 (the encoder's leaves,
//       in the rotated basis).
#include <fmt/format.h>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include "construction/bundle_build.hpp"
#include "construction/ivf_lookup_build.hpp"
#include "construction/onepass_build.hpp"
#include "core/json.hpp"
#include "core/print.hpp"
#include "search/stages/routing/ivf_router_builder.hpp"
#include "storage/bundle.hpp"
namespace fs = std::filesystem;
using namespace mars;
using namespace fmt::literals;

namespace mars::app {

namespace {
// The command line as one string, recorded in the manifest as provenance.
std::string joined(int argc, char** argv) {
    std::string command;
    for (int i = 0; i < argc; ++i)
        command += (i ? " " : "") + std::string(argv[i]);
    return command;
}

}  // namespace

}  // namespace mars::app

int main(int argc, char** argv) try {
    using namespace mars::app;
    if (argc == 4 && std::string(argv[1]) == "--defaults") {
        const std::string text =
            "{\"data\": " + json::quote(argv[2]) + ", \"doclens\": " + json::quote(argv[3]) + "}";
        print_line("{config}",
                   "config"_a = construction::to_json(construction::parse_build_config(text)));
        return 0;
    }
    if (argc == 5 && std::string(argv[1]) == "--rotation") {
        const auto m = construction::rotation_matrix(std::stoull(argv[2]), std::stoull(argv[3]));
        std::ofstream out(argv[4], std::ios::binary);
        out.write(reinterpret_cast<const char*>(m.data()),
                  std::streamsize(m.size() * sizeof(float)));
        if (!out)
            throw std::runtime_error(std::string("cannot write ") + argv[4]);
        return 0;
    }
    if (argc >= 4 && std::string(argv[1]) == "--onepass") {
        std::ifstream in(argv[2]);
        if (!in)
            throw std::invalid_argument(std::string("cannot open ") + argv[2]);
        std::ostringstream text;
        text << in.rdbuf();
        const auto config = construction::parse_onepass_config(
            text.str(), fs::absolute(argv[2]).parent_path().string());
        std::vector<std::string> roots(argv + 4, argv + argc);
        construction::build_onepass(config, argv[3], roots, joined(argc, argv));
        return 0;
    }
    if (argc == 3 && std::string(argv[1]) == "--ivf-lookup") {
        print_line("{report}", "report"_a = construction::add_ivf_lookup(argv[2]).json());
        return 0;
    }
    if (argc == 4 && std::string(argv[1]) == "--router-leaves") {
        const fs::path enc = argv[3];
        auto rows_of = [&](const fs::path& p,
                           size_t row_bytes) {  // the rows after an encoded file's 4 KiB page
            std::ifstream in(p, std::ios::binary);
            std::vector<char> bytes(fs::file_size(p) - construction::kEncodedHeader);
            in.seekg(std::streamoff(construction::kEncodedHeader));
            in.read(bytes.data(), std::streamsize(bytes.size()));
            if (!in || bytes.size() % row_bytes)
                throw std::runtime_error("cannot read " + p.string());
            return bytes;
        };
        const storage::bundle b(argv[2]);
        if (!b.tier_file("router_leaves").empty())
            throw std::invalid_argument("the bundle already has router_leaves");
        const auto parent_bytes = rows_of(enc / "leaf_parent.u32", 4);
        const size_t leaves = parent_bytes.size() / 4, dim = b.dim();
        if (b.partitions() && b.partitions() != leaves)
            throw std::invalid_argument("the encoded leaves are not the bundle's partitions");
        const auto rep_bytes = rows_of(enc / "representatives.f32", dim * 4);
        const auto coarse_bytes = rows_of(enc / "coarse.f32", dim * 4);
        if (rep_bytes.size() != leaves * dim * 4)
            throw std::invalid_argument("representatives and leaves differ");
        const size_t parents = coarse_bytes.size() / (dim * 4);
        std::vector<uint32_t> parent(leaves);
        std::vector<float> reps(leaves * dim), coarse(parents * dim);
        std::memcpy(parent.data(), parent_bytes.data(), parent_bytes.size());
        std::memcpy(reps.data(), rep_bytes.data(), rep_bytes.size());
        std::memcpy(coarse.data(), coarse_bytes.data(), coarse_bytes.size());
        search::build_ivf_router(b.file(search::kIvfRouterPath),
                                 reps.data(),
                                 leaves,
                                 dim,
                                 coarse.data(),
                                 parents,
                                 parent.data());
        storage::add_to_bundle(argv[2],
                               {search::kIvfRouterPath,
                                "router_leaves",
                                "8",
                                search::kIvfRouterLayout,
                                "router_leaves"});
        print_line("router_leaves: {leaves} leaves, {parents} parents, dimension {dim}",
                   "leaves"_a = leaves,
                   "parents"_a = parents,
                   "dim"_a = dim);
        return 0;
    }
    if (argc == 3 && std::string(argv[1]) == "--ivf-lookup-check") {
        print_line("{report}", "report"_a = construction::check_ivf_lookup(argv[2]).json());
        return 0;
    }
    if ((argc >= 5 && argc <= 9) && std::string(argv[1]) == "--place") {
        std::string command;
        for (int i = 0; i < argc; ++i)
            command += (i ? " " : "") + std::string(argv[i]);
        std::vector<std::string> bits = {"4", "8"};
        if (argc >= 6) {
            bits.clear();
            std::stringstream list(argv[5]);
            for (std::string b; std::getline(list, b, ',');)
                bits.push_back(b);
        }
        construction::place_bundle(argv[2],
                                   argv[3],
                                   argv[4],
                                   command,
                                   bits,
                                   argc >= 7 ? argv[6] : "32-aligned",
                                   argc >= 8 ? argv[7] : "",
                                   argc == 9 ? argv[8] : "packed");
        return 0;
    }
    throw std::invalid_argument(
        "usage: mars_build --onepass CONFIG.json OUT [SHARD_ROOT...] | --defaults DATA DOCLENS | --rotation D SEED "
        "OUT | --place BUNDLE ORDER OUT | --ivf-lookup BUNDLE | --ivf-lookup-check BUNDLE | --router-leaves BUNDLE "
        "ENCODED_DIR");

} catch (const std::exception& e) {
    print_stderr("mars_build: {error}", "error"_a = e.what());
    return 1;
}
