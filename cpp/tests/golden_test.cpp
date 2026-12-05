// The golden end-to-end test: a small synthetic corpus built with mars_build's library at fixed
// orders, then searched at fixed settings in all three placements (every tier in DRAM, the hybrid,
// every tier on SSD). Every tier file's CRC32C and every query's top-k ids must equal the files
// checked in under cpp/tests/golden/, and the three placements must return the same ids.
//
// The build runs at given document and IVF orders (the computed document order depends on thread
// timing) with the fp32 partition backend, and the search pins its kernels to AVX-512 (refinement
// lut, reranking blocked, coarse router fp32, leaf router scalar), so the stored results hold on
// every AVX-512 CPU this engine builds on. The int8 router leaves on AMX or VNNI give the same
// integers, so the test also checks that their ids match.
//
// Usage: golden_test GOLDEN_DIR [--update]. --update rewrites GOLDEN_DIR/files.tsv and ids.tsv
// from this build: run it on purpose when a change is meant to alter the index files or results,
// and say why in the commit.
#include <fmt/format.h>
#include <unistd.h>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "construction/build_config.hpp"
#include "construction/onepass_build.hpp"
#include "core/print.hpp"
#include "exec/team.hpp"
#include "search/searcher.hpp"
#include "storage/bundle.hpp"
namespace fs = std::filesystem;
using namespace mars;
using namespace fmt::literals;

namespace {
constexpr int kDim = 128, kTokens = 6000, kCentres = 32, kLeaves = 64, kQueries = 24,
              kQueryTokens = 32, kK = 10;

void check(bool ok, const std::string& what) {
    if (!ok)
        throw std::runtime_error(what);
}

// kTokens tokens around kCentres centres, documents of 1..40 tokens, and kQueries queries of 32
// tokens drawn the same way. All values are fixed by the seed.
void write_inputs(const fs::path& dir, std::vector<float>& queries, size_t& documents) {
    std::mt19937_64 rng(11);
    std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<float> centre(size_t(kCentres) * kDim);
    for (auto& x : centre)
        x = normal(rng);
    auto token = [&](float* out) {
        const int c = int(rng() % kCentres);
        float norm = 0;
        for (int j = 0; j < kDim; ++j) {
            out[j] = centre[size_t(c) * kDim + j] + 0.4f * normal(rng);
            norm += out[j] * out[j];
        }
        norm = std::sqrt(norm);
        for (int j = 0; j < kDim; ++j)
            out[j] /= norm;
    };
    std::vector<int> lens;
    for (int n = 0; n < kTokens;) {
        const int len = std::min(1 + int(rng() % 40), kTokens - n);
        lens.push_back(len);
        n += len;
    }
    std::vector<float> data(size_t(kTokens) * kDim);
    for (int t = 0; t < kTokens; ++t)
        token(data.data() + size_t(t) * kDim);
    queries.resize(size_t(kQueries) * kQueryTokens * kDim);
    for (int t = 0; t < kQueries * kQueryTokens; ++t)
        token(queries.data() + size_t(t) * kDim);
    const int n = kTokens, d = kDim, docs = int(lens.size());
    documents = lens.size();
    std::ofstream raw(dir / "raw.bin", std::ios::binary);
    raw.write(reinterpret_cast<const char*>(&n), 4).write(reinterpret_cast<const char*>(&d), 4);
    raw.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size() * 4));
    std::ofstream doclens(dir / "doclens.bin", std::ios::binary);
    doclens.write(reinterpret_cast<const char*>(&docs), 4);
    doclens.write(reinterpret_cast<const char*>(lens.data()), std::streamsize(lens.size() * 4));
}

// A fixed permutation of 0 .. n - 1 (a stride walk), written as uint32.
void write_order(const fs::path& path, size_t n, size_t stride) {
    std::vector<uint32_t> order(n);
    for (size_t i = 0; i < n; ++i)
        order[i] = uint32_t(i * stride % n);
    std::ofstream(path, std::ios::binary)
        .write(reinterpret_cast<const char*>(order.data()), std::streamsize(n * 4));
}

std::map<std::string, std::string> read_tsv(const fs::path& path) {
    std::map<std::string, std::string> out;
    std::ifstream in(path);
    check(bool(in), "cannot read " + path.string() + " (run with --update to create it)");
    std::string line;
    while (std::getline(in, line)) {
        const auto tab = line.find('\t');
        if (!line.empty() && line[0] != '#' && tab != std::string::npos)
            out[line.substr(0, tab)] = line.substr(tab + 1);
    }
    return out;
}

void write_tsv(const fs::path& path,
               const std::string& header,
               const std::map<std::string, std::string>& rows) {
    std::ofstream out(path);
    out << "# " << header << "\n";
    for (const auto& [key, value] : rows)
        out << key << '\t' << value << '\n';
    check(bool(out), "cannot write " + path.string());
}

// Every difference between `want` and `got`, one per line (at most 10).
std::string differences(const std::map<std::string, std::string>& want,
                        const std::map<std::string, std::string>& got) {
    std::string out;
    size_t n = 0;
    auto note = [&](const std::string& key, const std::string& a, const std::string& b) {
        if (n++ < 10)
            out += fmt::format("\n  {key}: want {a}, got {b}", "key"_a = key, "a"_a = a, "b"_a = b);
    };
    for (const auto& [key, value] : want) {
        auto it = got.find(key);
        if (it == got.end())
            note(key, value, "(missing)");
        else if (it->second != value)
            note(key, value, it->second);
    }
    for (const auto& [key, value] : got)
        if (!want.count(key))
            note(key, "(missing)", value);
    if (n > 10)
        out += fmt::format("\n  ... {n} differences in all", "n"_a = n);
    return out;
}

struct setting {
    const char* name;
    int nprobe, k_doc;
    double c_shortlist;
};

struct tiers {
    const char* name;
    bool ivf_ram, flat_ram, residual_ram;
};
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_stderr("usage: golden_test GOLDEN_DIR [--update]");
        return 2;
    }
    const fs::path golden = argv[1];
    const bool update = argc > 2 && std::string(argv[2]) == "--update";
    const fs::path dir = fs::temp_directory_path() / ("mars_golden_" + std::to_string(getpid()));
    try {
        fs::create_directories(dir);
        std::vector<float> queries;
        size_t documents = 0;
        write_inputs(dir, queries, documents);
        write_order(dir / "doc.u32", documents, 7);
        write_order(dir / "ivf.u32", kLeaves, 5);
        const auto config = construction::parse_build_config(
            "{\"data\": \"raw.bin\", \"doclens\": \"doclens.bin\", \"partition\": {\"sample\": "
            "6000, \"holdout\": 300, \"parents\": 8, \"leaves\": " +
                std::to_string(kLeaves) +
                ", \"coarse_points\": 64, \"backend\": \"fp32\"}, \"doc_order\": \"doc.u32\", "
                "\"ivf_order\": \"ivf.u32\", \"hash\": true, \"threads\": 4}",
            dir.string());
        const std::string index = (dir / "index").string();
        construction::build_onepass(config, index, {}, "golden_test");

        // The tier files' hashes (the manifest itself holds a random bundle id).
        std::map<std::string, std::string> files;
        {
            const storage::bundle b(index);
            for (const auto& f : b.files())
                files[f.path] =
                    fmt::format("{bytes} {hash}", "bytes"_a = f.bytes, "hash"_a = f.hash);
        }

        const setting settings[] = {{"n8-k100-c95", 8, 100, 0.95},
                                    {"n16-k300-c99", 16, 300, 0.99},
                                    {"n32-k200-s100", 32, 200, 0}};
        const tiers placements[] = {
            {"ram,ram,ram", true, true, true},
            {"ram,ram,ssd", true, true, false},
            {"ssd,ssd,ssd", false, false, false},
        };
        std::map<std::string, std::string> ids;
        const exec::team team(2);
        auto run = [&](const tiers& p, std::optional<kernels::leaf_int8::kernel> leaf_kernel) {
            const auto bundle = search::resolve_bundle(index);
            using search::placement;
            search::engine_config config;
            config.ivf = p.ivf_ram ? placement::kDram : placement::kSsd;
            config.flat = p.flat_ram ? placement::kDram : placement::kSsd;
            config.residual = p.residual_ram ? placement::kDram : placement::kSsd;
            config.router_coarse = search::ivf_coarse::backend::kFp32;
            config.router_leaf_kernel = leaf_kernel;
            config.kernels = {"lut", "blocked"};
            const search::searcher s(bundle.inputs, config);
            std::map<std::string, std::string> out;
            for (const auto& st : settings) {
                auto query = search::setting(kK, st.nprobe, st.k_doc, st.c_shortlist);
                if (!st.c_shortlist)
                    query.shortlist = 100;
                for (int q = 0; q < kQueries; ++q) {
                    const auto top = s.search(team,
                                              queries.data() + size_t(q) * kQueryTokens * kDim,
                                              kQueryTokens,
                                              query);
                    std::string line;
                    for (size_t id : top)
                        line += (line.empty() ? "" : ",") + std::to_string(id);
                    out[fmt::format("{s}/q{q:02}", "s"_a = st.name, "q"_a = q)] = line;
                }
            }
            return out;
        };
        for (const auto& p : placements) {
            const auto got = run(p, kernels::leaf_int8::kernel::kScalar);
            if (ids.empty())
                ids = got;
            else
                check(got == ids,
                      fmt::format("placement {p} returns other ids than {first}:{diff}",
                                  "p"_a = p.name,
                                  "first"_a = placements[0].name,
                                  "diff"_a = differences(ids, got)));
        }
        // The int8 router leaves on the best kernel this CPU has (AMX, VNNI or scalar) compute
        // the same integers.
        check(run(placements[0], std::nullopt) == ids,
              "the auto router leaf kernel changes the ids");

        if (update) {
            fs::create_directories(golden);
            write_tsv(
                golden / "files.tsv", "tier file\tbytes crc32c (golden_test --update)", files);
            write_tsv(golden / "ids.tsv", "setting/query\ttop-k ids (golden_test --update)", ids);
            print_line("golden files written to {dir}", "dir"_a = golden.string());
        } else {
            const auto want_files = read_tsv(golden / "files.tsv");
            check(want_files == files,
                  "index files differ from golden/files.tsv:" + differences(want_files, files));
            const auto want_ids = read_tsv(golden / "ids.tsv");
            check(want_ids == ids,
                  "search ids differ from golden/ids.tsv:" + differences(want_ids, ids));
        }
        fs::remove_all(dir);
        print_line(
            "PASS golden: {files} index files and {ids} queries x settings, identical in three "
            "placements",
            "files"_a = files.size(),
            "ids"_a = ids.size());
        return 0;
    } catch (const std::exception& e) {
        fs::remove_all(dir);
        print_stderr("FAIL golden: {error}", "error"_a = e.what());
        return 1;
    }
}
