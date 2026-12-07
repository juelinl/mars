// search/stages/doc_filter/flat_store.hpp: flat records on disk. Refinement scores must equal the
// scalar reference (kernels/refine/one_bit_scalar.hpp, factors 1) bit for bit through every fetch
// mode, coalesced reads included; signs must unpack exactly; records up to a page must not cross a
// page; and a store opened with another index must be rejected.
#include "search/stages/doc_filter/flat_store.hpp"
#include <fmt/format.h>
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
#include "config/settings.hpp"
#include "core/print.hpp"
#include "core/query.hpp"
#include "exec/team.hpp"
#include "io/uring_reader.hpp"
#include "kernels/query_luts.hpp"
#include "kernels/refine/one_bit_scalar.hpp"
#include "kernels/refine/refine_tables.hpp"
#include "search/one_bit_index.hpp"
#include "tests/test_index.hpp"
#include "tests/test_team.hpp"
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

one_bit_index make_index(const std::vector<int>& lens, size_t dim, uint32_t seed) {
    const size_t n = std::accumulate(lens.begin(), lens.end(), size_t(0));
    auto index = mars::test::test_one_bit_index(n, dim, 1);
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
    mars::test::encode_rows(index, data.data());
    index.set_document_lengths(lens);
    return index;
}

}  // namespace mars::test

int main(int argc, char** argv) {
    using namespace mars::test;
    // Settings given as MARS_* KEY=VALUE arguments.
    std::map<std::string, std::string> values;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto eq = arg.find('=');
        if (eq == std::string::npos)
            return 2;
        values[arg.substr(0, eq)] = arg.substr(eq + 1);
    }
    const device_settings base_settings = device_settings::from_values(values);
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
            search::build_disk_flat(index, path, mars::test::loading_team());
            fails([&] { search::build_disk_flat(index, path, mars::test::loading_team()); });
            check(std::filesystem::file_size(path) % 4096 == 0, "file is page aligned");
            search::flat_store store(path, index, mars::test::loading_team());
            std::vector<float> rotated(32 * index.shape.padded_dim);
            std::mt19937 rng(11);
            std::normal_distribution<float> normal(0.f, 1.f);
            for (auto& x : rotated)
                x = normal(rng);
            std::vector<query_object> queries;
            for (size_t q = 0; q < 32; ++q)
                queries.emplace_back(
                    rotated.data() + q * index.shape.padded_dim, index.shape.padded_dim, 4);
            // The store's default refinement: 8-bit FastScan tables of the query; the reference
            // scores with the same tables and factors of 1 (the records store none).
            kernels::refine_tables tables;
            store.prepare_refine(queries.data(), 32, tables);
            const auto& lut_tables = tables.luts;
            std::vector<size_t> docs;
            for (size_t d = 0; d < lens.size(); ++d)
                if (lens[d])
                    docs.push_back(d);
            std::vector<float> expected;
            for (auto doc : docs) {
                const std::vector<float> ones(size_t(lens[doc]), 1.0f);
                expected.push_back(kernels::scalar::score_document_1bit(
                    reinterpret_cast<const uint8_t*>(index.codes.data()) +
                        size_t(index.shape.document_offsets[doc]) * index.shape.padded_dim / 8,
                    ones.data(),
                    size_t(lens[doc]),
                    index.shape.padded_dim,
                    lut_tables,
                    queries.data(),
                    32));
            }
            for (auto doc : docs)
                check(store.record_bytes(doc) ==
                          (size_t(lens[doc]) + 7) / 8 * 8 * (index.shape.padded_dim / 8),
                      "record size");
            {
                auto order = docs;
                std::reverse(order.begin(), order.end());
                order.push_back(docs.front());
                // The team's rings at 1, 3 and 8 threads, reads consumed as they complete or after
                // the last one.
                const device_settings& before_modes = base_settings;
                for (int threads : {1, 3, 8})
                    for (bool overlap : {false, true}) {
                        device_settings mode = before_modes;
                        mode.disk.coalesce_reads = false;  // one read per record; coalescing below
                        store.use_fetch(io::fetch_config_from(mode));
                        const exec::team team(threads);
                        auto got =
                            store.fetch_and_score(team, order, tables, queries.data(), 32, overlap);
                        check(
                            got.scores.size() == order.size() && got.records.size() == order.size(),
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
                                                       index.shape.padded_dim / 8);
                            store.unpack_signs(order[i], got.records[i], signs.data());
                            check(!std::memcmp(signs.data(),
                                               index.codes.data() +
                                                   size_t(index.shape.document_offsets[order[i]]) *
                                                       index.shape.padded_dim / 8,
                                               signs.size()),
                                  "signs");
                        }
                        // Records up to a page never cross a page boundary: one page read each.
                        size_t pages = 0;
                        for (auto doc : order) {
                            const size_t b = store.record_bytes(doc);
                            pages += b <= 4096 ? 1 : (b + 4095) / 4096 + 1;
                        }
                        check(
                            got.metrics.reads == order.size() && got.metrics.bytes <= pages * 4096,
                            "page placement");
                        // The split form (fetch_job, as early reads use it) reads the same records.
                        io::fetch_job job;
                        job.submit(team,
                                   store.direct_file(),
                                   store.extents(order),
                                   io::fetch_slot::kFlatAlt,
                                   store.fetch());
                        std::vector<float> split(order.size());
                        job.consume(team, [&](size_t i, const uint8_t* record, size_t) {
                            split[i] =
                                store.score_record(order[i], record, tables, queries.data(), 32);
                        });
                        check(!std::memcmp(split.data(), got.scores.data(), 4 * split.size()),
                              "fetch_job scores");
                    }
                store.use_fetch(io::fetch_config_from(before_modes));
                // Coalesced reads (MARS_DISK_COALESCE): records whose pages touch, and the
                // repeated document, share reads; scores are unchanged.
                {
                    device_settings coalesce = before_modes;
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
            fails([&] { search::flat_store wrong(path, other, mars::test::loading_team()); });
        }
    } catch (const std::exception& e) {
        mars::print_stderr("{error}", "error"_a = e.what());
        status = 1;
    }
    std::filesystem::remove_all(base);
    return status;
}
