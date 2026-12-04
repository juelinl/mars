// search/stages/doc_filter/flat_store.hpp: flat records on disk. Refinement scores must equal the
// scalar reference (kernels/refine/one_bit_scalar.hpp) bit for bit for every layout and scale
// format and through every fetch mode, coalesced reads included; signs must unpack exactly; records
// up to a page must not cross a page; and a store opened with another index must be rejected.
#include "search/stages/doc_filter/flat_store.hpp"
#include <fmt/format.h>
#include <immintrin.h>
#include <omp.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include "config/settings.hpp"
#include "core/print.hpp"
#include "core/query.hpp"
#include "exec/team.hpp"
#include "io/uring_reader.hpp"
#include "kernels/query_luts.hpp"
#include "kernels/refine/one_bit_scalar.hpp"
#include "kernels/refine/refine_tables.hpp"
#include "search/index.hpp"
using namespace mars;
using namespace fmt::literals;

namespace mars::test {

void check(bool x, const char* what) {
    if (!x)
        throw std::runtime_error(what);
}

template <class F>
void fails(F f) {
    bool failed = false;
    try {
        f();
    } catch (const std::exception&) {
        failed = true;
    }
    check(failed, "expected failure");
}

mvr_index make_index(const std::vector<int>& lens, size_t dim, uint32_t seed) {
    const size_t n = std::accumulate(lens.begin(), lens.end(), size_t(0));
    mvr_index index(n, dim, 1, 3);
    std::vector<float> data(n * dim);
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.f, 1.f);
    for (size_t t = 0; t < n; ++t) {
        float norm = 0;
        for (size_t d = 0; d < dim; ++d) {
            auto& x = data[t * dim + d];
            x = normal(rng);
            norm += x * x;
        }
        for (size_t d = 0; d < dim; ++d)
            data[t * dim + d] /= std::sqrt(norm);
    }
    index.quantize(data.data());
    index.set_doc_mapping(lens);
    return index;
}

}  // namespace mars::test

int main(int argc, char** argv) {
    using namespace mars::test;
    // Settings given as MARS_* KEY=VALUE arguments (CMakeLists.txt runs a fetch mode this way).
    std::map<std::string, std::string> values;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto eq = arg.find('=');
        if (eq == std::string::npos)
            return 2;
        values[arg.substr(0, eq)] = arg.substr(eq + 1);
    }
    const settings base_settings = settings::from_values(values);
    {  // layout names TOKENS-PLACEMENT and their aliases give the same block and placement
        const std::pair<const char*, const char*> names[] = {{"32-aligned", "32-aligned"},
                                                             {"32-compact", "32-compact"},
                                                             {"8-aligned", "8-aligned"},
                                                             {"8-compact", "8-compact"},
                                                             {"page", "32-aligned"},
                                                             {"packed", "32-compact"},
                                                             {"page8", "8-aligned"},
                                                             {"packed8", "8-compact"}};
        for (const auto& [name, want] : names) {
            std::string canonical;
            const auto o = search::flat_layout_options(name, &canonical);
            const std::string w = want;
            if (canonical != w || o.block != (w[0] == '8' ? 8u : 32u) ||
                o.placement != w.substr(w.find('-') + 1))
                throw std::runtime_error(std::string("flat layout name ") + name);
        }
        // Scale suffixes.
        for (const auto& [name, want, scales] :
             {std::tuple<const char*, const char*, const char*>{
                  "8-aligned-nofactor", "8-aligned-nofactor", "none"},
              {"page8-fp16", "8-aligned-fp16", "fp16"},
              {"32-compact-fp16", "32-compact-fp16", "fp16"}}) {
            std::string canonical;
            const auto o = search::flat_layout_options(name, &canonical);
            if (canonical != want || o.scales != scales)
                throw std::runtime_error(std::string("flat layout ") + name);
        }
        bool rejected = false;
        try {
            search::flat_layout_options("16-aligned");
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("unknown flat layout accepted");
    }
    char directory[] = "/tmp/mars-flat-XXXXXX";
    if (!mkdtemp(directory))
        return 1;
    const std::string base = directory;
    int status = 0;
    try {
        // Empty documents, block boundaries, a document larger than a page.
        const std::vector<int> lens{1, 0, 31, 32, 33, 5, 64, 65, 200, 2, 0, 17, 96, 300, 3, 1};
        for (size_t dim : {64, 128}) {
            auto index = make_index(lens, dim, 7 + unsigned(dim));
            const auto path = base + "/flat-" + std::to_string(dim);
            search::build_disk_flat(index, path);
            fails([&] { search::build_disk_flat(index, path); });
            // Page-sized build chunks must give the same file; records share pages across chunks.
            search::build_disk_flat(index, path + ".chunked", nullptr, {"page", 4096});
            {
                std::ifstream a(path, std::ios::binary), b(path + ".chunked", std::ios::binary);
                check(std::string(std::istreambuf_iterator<char>(a), {}) ==
                          std::string(std::istreambuf_iterator<char>(b), {}),
                      "chunked build differs");
            }
            check(std::filesystem::file_size(path) % 4096 == 0, "file is page aligned");
            search::flat_store store(path, index);
            std::vector<float> rotated(32 * index.padded_dim);
            std::mt19937 rng(11);
            std::normal_distribution<float> normal(0.f, 1.f);
            for (auto& x : rotated)
                x = normal(rng);
            std::vector<query_object> queries;
            for (size_t q = 0; q < 32; ++q)
                queries.emplace_back(rotated.data() + q * index.padded_dim, index.padded_dim, 4);
            kernels::query_lut_context luts(queries.data(), 32, index.padded_dim);
            kernels::refine_tables tables;  // the store's default: the same 16-bit FastScan tables
            store.prepare_refine(queries.data(), 32, tables);
            std::vector<size_t> docs;
            for (size_t d = 0; d < lens.size(); ++d)
                if (lens[d])
                    docs.push_back(d);
            std::vector<float> expected;
            for (auto doc : docs)
                expected.push_back(kernels::scalar::score_document_1bit(
                    reinterpret_cast<const uint8_t*>(index.one_bit_codes.data()) +
                        size_t(index.doc_offsets[doc]) * index.padded_dim / 8,
                    index.one_bit_factors.data() + index.doc_offsets[doc],
                    size_t(lens[doc]),
                    index.padded_dim,
                    luts.tables(),
                    queries.data(),
                    32));
            for (auto doc : docs)
                check(store.record_bytes(doc) ==
                          (size_t(lens[doc]) + 31) / 32 * 32 * (index.padded_dim / 8 + 4),
                      "record size");
            // Format v4 (scales as fp16 or none), built directly or relaid out from the fp32 file:
            // scores match the scalar reference over the stored factors (fp16-rounded, or 1), and
            // the signs are unchanged.
            for (const char* layout : {"32-aligned", "8-aligned", "8-compact"})
                for (const char* suffix : {"-fp16", "-nofactor"}) {
                    const std::string name = std::string(layout) + suffix,
                                      built = path + "." + name;
                    const auto options = search::flat_layout_options(name);
                    search::build_disk_flat(index, built, nullptr, options);
                    std::vector<uint32_t> identity(lens.size());
                    std::iota(identity.begin(), identity.end(), 0u);
                    search::relayout_disk_flat(index, path, built + ".relaid", identity, options);
                    {
                        std::ifstream a(built, std::ios::binary),
                            b(built + ".relaid", std::ios::binary);
                        check(std::string(std::istreambuf_iterator<char>(a), {}) ==
                                  std::string(std::istreambuf_iterator<char>(b), {}),
                              "v4 relayout differs from the direct build");
                    }
                    search::flat_store v4(built, index);
                    kernels::refine_tables t4;
                    v4.prepare_refine(queries.data(), 32, t4);
                    const exec::team team(2);
                    auto got = v4.fetch_and_score(team, docs, t4, queries.data(), 32, false);
                    const size_t block = options.block, scale = options.scales == "fp16" ? 2 : 0;
                    for (size_t i = 0; i < docs.size(); ++i) {
                        const size_t doc = docs[i], n = size_t(lens[doc]);
                        check(v4.record_bytes(doc) ==
                                  (n + block - 1) / block * block * (index.padded_dim / 8 + scale),
                              "v4 record size");
                        std::vector<float> f(
                            index.one_bit_factors.begin() + index.doc_offsets[doc],
                            index.one_bit_factors.begin() + index.doc_offsets[doc] + n);
                        for (auto& x : f)
                            x = scale ? _cvtsh_ss(_cvtss_sh(x, _MM_FROUND_TO_NEAREST_INT)) : 1.0f;
                        const float want = kernels::scalar::score_document_1bit(
                            reinterpret_cast<const uint8_t*>(index.one_bit_codes.data()) +
                                size_t(index.doc_offsets[doc]) * index.padded_dim / 8,
                            f.data(),
                            n,
                            index.padded_dim,
                            luts.tables(),
                            queries.data(),
                            32);
                        check(!std::memcmp(&got.scores[i], &want, 4),
                              "v4 score differs from the scalar reference");
                        std::vector<uint8_t> signs(n * index.padded_dim / 8);
                        v4.unpack_signs(doc, got.records[i], signs.data());
                        check(
                            !std::memcmp(signs.data(),
                                         index.one_bit_codes.data() +
                                             size_t(index.doc_offsets[doc]) * index.padded_dim / 8,
                                         signs.size()),
                            "v4 signs");
                    }
                    // A file without scales cannot be relaid out with fp16 or fp32 scales.
                    if (options.scales == "none")
                        fails([&] {
                            search::relayout_disk_flat(index, built, built + ".back", identity, {});
                        });
                    std::filesystem::remove(built);
                    std::filesystem::remove(built + ".relaid");
                }
            {
                auto order = docs;
                std::reverse(order.begin(), order.end());
                order.push_back(docs.front());
                // Every fetch mode (io/fetch.hpp), tiny stream chunks.
                const settings& before_modes = base_settings;
                for (const char* backend : {"pread", "inline", "stream", "cross"})
                    for (int threads : {1, 3, 8})
                        for (bool overlap : {false, true}) {
                            settings mode = before_modes;
                            mode.disk.fetch_backend = backend;
                            mode.disk.fetch_chunk = 3;
                            mode.disk.fetch_ahead = 1;
                            store.use_fetch(io::fetch_config_from(mode));
                            const exec::team team(threads);
                            auto got = store.fetch_and_score(
                                team, order, tables, queries.data(), 32, overlap);
                            check(got.scores.size() == order.size() &&
                                      got.records.size() == order.size(),
                                  "result sizes");
                            for (size_t i = 0; i < order.size(); ++i) {
                                const size_t at =
                                    std::find(docs.begin(), docs.end(), order[i]) - docs.begin();
                                check(!std::memcmp(&got.scores[i], &expected[at], 4),
                                      "disk flat score differs from the scalar reference");
                                const float again = store.score_record(
                                    order[i], got.records[i], tables, queries.data(), 32);
                                check(!std::memcmp(&again, &expected[at], 4),
                                      "record rescoring differs");
                                std::vector<uint8_t> signs(size_t(lens[order[i]]) *
                                                           index.padded_dim / 8);
                                store.unpack_signs(order[i], got.records[i], signs.data());
                                check(!std::memcmp(signs.data(),
                                                   index.one_bit_codes.data() +
                                                       size_t(index.doc_offsets[order[i]]) *
                                                           index.padded_dim / 8,
                                                   signs.size()),
                                      "signs");
                            }
                            // Records up to a page never cross a page boundary: one page read each.
                            size_t pages = 0;
                            for (auto doc : order) {
                                const size_t b = store.record_bytes(doc);
                                pages += b <= 4096 ? 1 : (b + 4095) / 4096 + 1;
                            }
                            check(got.metrics.reads == order.size() &&
                                      got.metrics.bytes <= pages * 4096,
                                  "page placement");
                            // The split form (cross-query pipeline) reads the same records.
                            io::fetch_job job;
                            job.submit(team,
                                       store.direct_fd(),
                                       store.extents(order),
                                       io::fetch_slot::flat_alt,
                                       store.fetch());
                            std::vector<float> split(order.size());
                            const auto score = store.scorer(tables, queries.data(), 32);
                            job.consume(team, [&](size_t i, const uint8_t* record, size_t) {
                                split[i] = score(order[i], record);
                            });
                            check(!std::memcmp(split.data(), got.scores.data(), 4 * split.size()),
                                  "fetch_job scores");
                        }
                store.use_fetch(io::fetch_config_from(before_modes));
                // Coalesced reads (MARS_DISK_COALESCE): records whose pages touch, and the
                // repeated document, share reads; scores are unchanged.
                {
                    settings coalesce = before_modes;
                    coalesce.disk.coalesce_reads = true;
                    store.use_fetch(io::fetch_config_from(coalesce));
                    const exec::team team(3);  // its buffers hold the records: keep it alive
                    auto got = store.fetch_and_score(team, order, tables, queries.data(), 32, true);
                    for (size_t i = 0; i < order.size(); ++i) {
                        const size_t at =
                            std::find(docs.begin(), docs.end(), order[i]) - docs.begin();
                        check(!std::memcmp(&got.scores[i], &expected[at], 4),
                              "coalesced score differs");
                        const float again = store.score_record(
                            order[i], got.records[i], tables, queries.data(), 32);
                        check(!std::memcmp(&again, &expected[at], 4), "coalesced record differs");
                    }
                    check(got.metrics.reads < order.size(), "coalescing merged no reads");
                    // Reads through gaps (MARS_DISK_COALESCE_GAP): no more reads, same scores.
                    coalesce.disk.coalesce_gap_bytes = size_t(1) << 20;
                    store.use_fetch(io::fetch_config_from(coalesce));
                    auto gapped =
                        store.fetch_and_score(team, order, tables, queries.data(), 32, true);
                    for (size_t i = 0; i < order.size(); ++i) {
                        const size_t at =
                            std::find(docs.begin(), docs.end(), order[i]) - docs.begin();
                        check(!std::memcmp(&gapped.scores[i], &expected[at], 4),
                              "gap-coalesced score differs");
                    }
                    check(gapped.metrics.reads <= got.metrics.reads &&
                              gapped.metrics.bytes >= got.metrics.bytes,
                          "gap coalescing");
                    coalesce.disk.coalesce_gap_bytes = 0;
                    coalesce.disk.coalesce_reads = false;
                    store.use_fetch(io::fetch_config_from(coalesce));
                }
                // Empty documents (1 and 10) score -inf and cost no read.
                std::vector<size_t> with_empty{1, 0, 10};
                auto mixed = store.fetch_and_score(
                    exec::team(2), with_empty, tables, queries.data(), 32, true);
                check(std::isinf(mixed.scores[0]) && std::isinf(mixed.scores[2]) &&
                          mixed.metrics.reads == 1,
                      "empty documents");
            }
            fails([&] { store.record_bytes(lens.size()); });
            // A different index (other codes) must be rejected.
            auto other = make_index(lens, dim, 99);
            fails([&] { search::flat_store wrong(path, other); });
        }
    } catch (const std::exception& e) {
        mars::print_stderr("{error}", "error"_a = e.what());
        status = 1;
    }
    std::filesystem::remove_all(base);
    return status;
}
