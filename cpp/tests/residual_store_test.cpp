// The residual store (search/stages/rerank/residual_store.hpp) against a float oracle that
// decodes the 4- and 8-bit records from the file and scores them by MaxSim. The files are written
// as the builders write them (encode_residual_record, then grouped_residual_image). Also checked:
// the streamed image equals the one in memory; resident, buffered, O_DIRECT and batched io_uring
// reads score bit for bit alike, grouped and placed (documents in a given order), with and without
// coalescing; identity, corruption and truncation failures are rejected. (Until 2026-11 the files
// came from the v1 builder, build_disk_residual, and were repacked into every layout; v1 and the
// aligned and tails layouts were removed.)
#include "search/stages/rerank/residual_store.hpp"
#include <fcntl.h>
#include <omp.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include "config/settings.hpp"
#include "core/print.hpp"
#include "core/query.hpp"
#include "exec/team.hpp"
#include "io/uring_reader.hpp"
#include "search/ivf_store.hpp"
#include "search/one_bit_index.hpp"
#include "search/stages/ivf_scan/scan_profile.hpp"
#include "search/stages/rerank/rerank.hpp"
#include "tests/test_index.hpp"
#include "tests/test_team.hpp"

namespace mars::test {

void check(bool b, int line = __builtin_LINE()) {
    if (!b)
        throw std::runtime_error("disk residual assertion failed at line " + std::to_string(line));
}

template <class Fn>
void fails(Fn fn) {
    bool failed = false;
    try {
        fn();
    } catch (const std::exception&) {
        failed = true;
    }
    check(failed);
}

// Every token's record, rotated by the index's rotation from the raw rows (n x d floats), with its
// sign bits from the index's one-bit codes, as the builders encode them.
std::vector<uint8_t> encode_records(const mars::one_bit_index& index,
                                    const std::vector<float>& data,
                                    size_t bits) {
    const size_t dim = index.shape.padded_dim, record = dim * bits / 8 + 4;
    std::vector<uint8_t> records(index.shape.num_tokens * record);
    std::vector<float> rotated(dim);
    for (size_t t = 0; t < index.shape.num_tokens; ++t) {
        index.rotation.rotate(data.data() + t * index.shape.dim, rotated.data());
        mars::search::encode_residual_record(
            rotated.data(),
            dim,
            reinterpret_cast<const uint8_t*>(index.codes.data()) + t * dim / 8,
            bits,
            mars::scale_search::kSorted,
            records.data() + t * record);
    }
    return records;
}

// Writes the grouped residual file of `records` to `path`: documents in `order`, or grouped by
// size without one.
void write_grouped(const mars::one_bit_index& index,
                   const std::vector<uint8_t>& records,
                   size_t bits,
                   const std::string& path,
                   const std::vector<uint32_t>* order = nullptr) {
    std::vector<int> lens(index.shape.num_docs);
    for (size_t doc = 0; doc < index.shape.num_docs; ++doc)
        lens[doc] = int(index.shape.doc_len(doc));
    const auto image = mars::search::grouped_residual_image(
        mars::search::index_identity(index, mars::test::loading_team()),
        lens,
        index.shape.padded_dim,
        bits,
        order,
        records.data());
    std::ofstream(path, std::ios::binary)
        .write(reinterpret_cast<const char*>(image.data()), std::streamsize(image.size()));
}

struct identity_rotator : mars::rabitq::Rotator<float> {
    explicit identity_rotator(size_t d) : Rotator(d, d) {}

    void rotate(const float* src, float* dst) const override { std::copy(src, src + dim_, dst); }

    void load(std::ifstream&) override {}

    void save(std::ofstream&) const override {}
};

}  // namespace mars::test

int main() {
    using namespace mars::test;
    char directory[] = "/tmp/mars-res4-XXXXXX";
    if (!mkdtemp(directory))
        return 1;
    std::string base = directory;
    try {
        for (size_t dim : {64, 128, 256}) {
            auto stem = base + "/" + std::to_string(dim);
            std::vector<int> lens{1, 2, 0, 5, 3, 7, 2, 60, 61, 120, 121, 1024, 1, 2, 7, 3, 1};
            size_t n = std::accumulate(lens.begin(), lens.end(), 0);
            auto index = mars::test::test_one_bit_index(n, dim, 1);
            std::vector<float> data(n * dim), queries(3 * dim);
            std::mt19937 rng(47);
            std::uniform_real_distribution<float> random(-1, 1);
            for (size_t t = 0; t < n; ++t) {
                float norm = 0;
                for (size_t d = 0; d < dim; ++d) {
                    auto& x = data[t * dim + d];
                    x = random(rng);
                    norm += x * x;
                }
                for (size_t d = 0; d < dim; ++d)
                    data[t * dim + d] /= std::sqrt(norm);
            }
            for (auto& q : queries)
                q = random(rng);
            mars::test::encode_rows(index, data.data());
            index.set_document_lengths(lens);
            // An external copy of the sign codes, as given to an index that holds none itself.
            const std::vector<uint8_t> sign_copy(index.codes.begin(), index.codes.end());
            const uint8_t* const sign_codes = sign_copy.data();
            const auto records = encode_records(index, data, 4);
            write_grouped(index, records, 4, stem + ".res");
            mars::search::residual_store store(stem + ".res", index, mars::test::loading_team());
            {
                // The file streamed window by window (two pages at a time) equals the image.
                std::ifstream a(stem + ".res", std::ios::binary);
                const std::string image(std::istreambuf_iterator<char>(a), {});
                std::string streamed;
                const size_t record = dim / 2 + 4;
                const uint64_t bytes = mars::search::grouped_residual_stream(
                    mars::search::index_identity(index, mars::test::loading_team()),
                    lens,
                    dim,
                    4,
                    nullptr,
                    8192,
                    [&](size_t first, size_t tokens, uint8_t* dst) {
                        std::memcpy(dst, records.data() + first * record, tokens * record);
                    },
                    [&](uint64_t offset, const uint8_t* window, uint64_t length) {
                        check(offset == streamed.size());
                        streamed.append(reinterpret_cast<const char*>(window), length);
                    });
                check(bytes == image.size() && streamed == image);
            }
            check(store.bytes_per_token() == dim / 2 + 4);
            std::vector<float> rotated(queries.size());
            std::vector<mars::query_object> qs;
            for (size_t q = 0; q < 3; ++q) {
                index.rotation.rotate(queries.data() + q * dim, rotated.data() + q * dim);
                qs.emplace_back(rotated.data() + q * dim, dim, 4);
            }
            std::vector<float> oracle(lens.size());
            for (size_t doc = 0; doc < lens.size(); ++doc) {
                const auto bytes = store.read_document(doc);
                check(bytes.size() == size_t(lens[doc]) * (dim / 2 + 4));
                float total = 0;
                for (size_t q = 0; q < 3; ++q) {
                    float best = -INFINITY;
                    for (size_t t = 0; t < size_t(lens[doc]); ++t) {
                        float factor;
                        std::memcpy(&factor, bytes.data() + size_t(lens[doc]) * dim / 2 + t * 4, 4);
                        float dot = 0;
                        for (size_t d = 0; d < dim; ++d) {
                            auto packed = bytes[t * dim / 2 + (d / 16) * 8 + d % 8];
                            unsigned residual = (packed >> (d % 16 < 8 ? 0 : 4)) & 15;
                            size_t tid = index.shape.document_offsets[doc] + t;
                            unsigned sign =
                                (uint8_t(index.codes[tid * dim / 8 + d / 8]) >> (d % 8)) & 1;
                            dot += (float(16 * sign + residual) - 15.5f) * rotated[q * dim + d];
                        }
                        best = std::max(best, dot * factor);
                    }
                    total += best;
                }
                oracle[doc] = total;
                double read = 0, score = 0;
                float actual = store.score(doc, qs.data(), 3, read, score);
                check((std::isinf(total) && actual == total) ||
                      std::abs(actual - total) < 2e-5f * (1 + std::abs(total)));
                float copied =
                    mars::search::score_disk_residual_buffer(index,
                                                             index.shape.document_offsets[doc],
                                                             lens[doc],
                                                             bytes.data(),
                                                             qs.data(),
                                                             3,
                                                             sign_codes);
                check(!std::memcmp(&actual, &copied, sizeof(float)));
            }
            {  // 8-bit residuals: same format with one code byte per dimension; float oracle.
                write_grouped(index, encode_records(index, data, 8), 8, stem + ".res8");
                mars::search::residual_store store8(
                    stem + ".res8", index, mars::test::loading_team());
                check(store8.residual_bits() == 8 && store8.bytes_per_token() == dim + 4);
                std::vector<float> rotated8(3 * dim);
                std::vector<mars::query_object> qs8;
                for (size_t q = 0; q < 3; ++q) {
                    index.rotation.rotate(queries.data() + q * dim, rotated8.data() + q * dim);
                    qs8.emplace_back(rotated8.data() + q * dim, dim, 8);
                }
                for (size_t doc = 0; doc < lens.size(); ++doc) {
                    auto bytes = store8.read_document(doc);
                    float total = 0;
                    for (size_t q = 0; q < 3; ++q) {
                        float best = -INFINITY;
                        for (size_t t = 0; t < size_t(lens[doc]); ++t) {
                            float factor;
                            std::memcpy(&factor, bytes.data() + size_t(lens[doc]) * dim + t * 4, 4);
                            float dot = 0;
                            for (size_t d2 = 0; d2 < dim; ++d2) {
                                unsigned residual = bytes[t * dim + d2];
                                size_t tid = index.shape.document_offsets[doc] + t;
                                unsigned sign =
                                    (uint8_t(index.codes[tid * dim / 8 + d2 / 8]) >> (d2 % 8)) & 1;
                                dot += (float(256 * sign + residual) - 255.5f) *
                                       rotated8[q * dim + d2];
                            }
                            best = std::max(best, dot * factor);
                        }
                        total += best;
                    }
                    double r = 0, sc = 0;
                    float actual = store8.score(doc, qs8.data(), 3, r, sc);
                    check((std::isinf(total) && actual == total) ||
                          std::abs(actual - total) < 2e-5f * (1 + std::abs(total)));
                }
                // One code byte per dimension makes the 8-bit file larger than the 4-bit one.
                check(std::filesystem::file_size(stem + ".res8") >
                      std::filesystem::file_size(stem + ".res"));
            }
            std::vector<size_t> ids(lens.size());
            std::iota(ids.begin(), ids.end(), 0);
            auto expected = ids;
            std::sort(expected.begin(), expected.end(), [&](size_t a, size_t b) {
                return oracle[a] != oracle[b] ? oracle[a] > oracle[b] : a < b;
            });
            expected.resize(5);
            fails([&] { store.resident_document(0); });
            store.load_resident(mars::test::loading_team());
            auto address = store.resident_document(0);
            store.load_resident(mars::test::loading_team());
            check(address == store.resident_document(0));
            check(store.resident_document(2) == nullptr);
            fails([&] { store.resident_document(lens.size()); });
            for (auto doc : ids) {
                auto bytes = store.read_document(doc);
                if (!bytes.empty())
                    check(!std::memcmp(bytes.data(), store.resident_document(doc), bytes.size()));
                double r, t;
                float a = store.score(doc, qs.data(), 3, r, t),
                      b = store.score_resident(doc, qs.data(), 3);
                check(!std::memcmp(&a, &b, 4));
            }
            // The per-document reference scores rank the documents as the oracle does.
            {
                std::vector<float> exact;
                double r, t;
                for (auto d : ids)
                    exact.push_back(store.score(d, qs.data(), 3, r, t));
                check(mars::search::top_k(exact, ids, 5) == expected);
                check(store.bytes_per_token() == dim / 2 + 4);
            }
            // The grouped file, and the file placed in reverse document order (as a build at
            // that order places it), read and score as the store, over empty, sub-page, page-crossing,
            // multi-page and exact-page payloads.
            std::vector<uint32_t> reversed(lens.size());
            for (size_t i = 0; i < reversed.size(); ++i)
                reversed[i] = uint32_t(reversed.size() - 1 - i);
            write_grouped(index, records, 4, stem + ".placed", &reversed);
            for (const std::string layout : {"grouped", "placed"}) {
                const auto packed = layout == "grouped" ? stem + ".grouped" : stem + ".placed";
                if (layout == "grouped")
                    std::filesystem::copy_file(stem + ".res", packed);
                mars::search::residual_store paged(packed, index, mars::test::loading_team());
                std::vector<float> baseline;
                for (auto doc : ids) {
                    check(store.read_document(doc) == paged.read_document(doc));
                    double a, b, c, d;
                    float x = store.score(doc, qs.data(), 3, a, b),
                          y = paged.score(doc, qs.data(), 3, c, d);
                    check(x == y);
                    baseline.push_back(x);
                }
                {
                    paged.load_resident(mars::test::loading_team());
#ifdef O_DIRECT
                    paged.enable_direct_reads();
                    for (auto doc : ids)
                        check(paged.read_document(doc) == store.read_document(doc));
                    {  // io_uring is always built
                        // Batched io_uring reads: every order, repeated documents, both modes,
                        // several team sizes; same scores as the resident path, bit for bit.
                        auto shuffled = ids;
                        std::reverse(shuffled.begin(), shuffled.end());
                        shuffled.push_back(ids.front());
                        // Coalescing (MARS_DISK_COALESCE, _GAP): documents whose pages touch or lie
                        // within the gap share reads; the repeated document always does.
                        const mars::device_settings saved;
                        const std::pair<bool, size_t> modes[] = {
                            {false, 0}, {true, 0}, {true, size_t(1) << 16}};
                        // Coalescing off, on, and through gaps, at 1, 3 and 8 threads.
                        for (auto [coalesce, gap] : modes)
                            for (int threads : {1, 3, 8})
                                for (bool overlap : {false, true}) {
                                    auto config = saved;
                                    config.disk.coalesce_reads = coalesce;
                                    config.disk.coalesce_gap_bytes = gap;
                                    paged.use_fetch(mars::io::fetch_config_from(config));
                                    const mars::exec::team team(threads);
                                    mars::io::fetch_timing m;
                                    std::vector<float> got(shuffled.size());
                                    mars::io::fetch_batch(
                                        team,
                                        paged.direct_file(),
                                        paged.extents(shuffled),
                                        mars::io::fetch_slot::kResidual,
                                        paged.fetch(),
                                        overlap,
                                        [&](size_t i, const uint8_t* record, size_t) {
                                            got[i] = paged.score_record(
                                                shuffled[i], record, qs.data(), 3);
                                        },
                                        &m);
                                    for (size_t i = 0; i < shuffled.size(); ++i) {
                                        auto want = paged.score_resident(shuffled[i], qs.data(), 3);
                                        check(!std::memcmp(&got[i], &want, 4));
                                    }
                                    size_t nonempty = 0;
                                    for (auto doc : shuffled)
                                        nonempty += lens[doc] > 0;
                                    // Reads are at least 512-byte aligned (MARS_DIRECT_ALIGN).
                                    check(m.bytes % 512 == 0);
                                    check(config.disk.coalesce_reads ? m.reads < nonempty
                                                                     : m.reads == nonempty);
                                    // The split form (fetch_job, as early reads use it): submit, other
                                    // team work, then consume.
                                    mars::io::fetch_job job;
                                    job.submit(team,
                                               paged.direct_file(),
                                               paged.extents(shuffled),
                                               mars::io::fetch_slot::kResidual,
                                               paged.fetch());
                                    team.for_each(64, [](size_t, size_t) {});
                                    std::vector<float> split(shuffled.size());
                                    job.consume(team, [&](size_t i, const uint8_t* record, size_t) {
                                        split[i] =
                                            paged.score_record(shuffled[i], record, qs.data(), 3);
                                    });
                                    check(!std::memcmp(split.data(), got.data(), 4 * got.size()));
                                }
                    }
#endif
                    const mars::exec::team readers(4);
                    readers.for_each(ids.size(), [&](size_t i, size_t) {
                        auto got = paged.score_resident(ids[i], qs.data(), 3);
                        check(!std::memcmp(&got, &baseline[i], 4));
                    });
                }
                {
                    // A document spans no more pages than its bytes need, grouped or placed.
                    const auto spans = paged.extents(ids);
                    for (size_t i = 0; i < ids.size(); ++i) {
                        // The pages its data spans (reads may be sub-page, MARS_DIRECT_ALIGN).
                        const uint64_t data = spans[i].start + spans[i].skip,
                                       bytes = uint64_t(lens[ids[i]]) * (dim / 2 + 4);
                        if (!bytes) {
                            check(spans[i].bytes == 0);  // empty documents are not read
                            continue;
                        }
                        check((data + bytes - 1) / 4096 - data / 4096 + 1 == (bytes + 4095) / 4096);
                    }
                }
                {
                    // A document location with a split tail (the removed tails layout) is
                    // rejected.
                    const auto split = packed + ".split";
                    std::filesystem::copy_file(packed, split);
                    {
                        std::fstream f(split, std::ios::binary | std::ios::in | std::ios::out);
                        uint64_t tail = 4096;
                        f.seekp(128 + 8);
                        f.write((char*)&tail, 8);
                    }
                    fails([&] {
                        mars::search::residual_store invalid(
                            split, index, mars::test::loading_team());
                    });
                }
                check(truncate(packed.c_str(), std::filesystem::file_size(packed) - 1) == 0);
                fails([&] {
                    mars::search::residual_store truncated(
                        packed, index, mars::test::loading_team());
                });
            }
            // A file from another index, or with a corrupt bit width, is rejected.
            index.codes[0] ^= 1;
            fails([&] {
                mars::search::residual_store wrong(
                    stem + ".res", index, mars::test::loading_team());
            });
            index.codes[0] ^= 1;
            {
                std::fstream corrupt(stem + ".res",
                                     std::ios::binary | std::ios::in | std::ios::out);
                uint64_t bad_bits = 3;
                corrupt.seekp(8 + 2 * 8);
                corrupt.write((char*)&bad_bits, 8);
            }
            fails([&] {
                mars::search::residual_store wrong(
                    stem + ".res", index, mars::test::loading_team());
            });
            std::vector<float> before;
            for (auto doc : ids) {
                double a, b;
                before.push_back(store.score(doc, qs.data(), 3, a, b));
            }
            // Concurrent scoring keeps the scores on every thread.
            for (size_t repeat = 0; repeat < 3; ++repeat) {
                const mars::exec::team pool(4);
                pool.for_each(ids.size(), [&](size_t doc, size_t) {
                    double a, b;
                    auto actual = store.score(doc, qs.data(), 3, a, b);
                    check(!std::memcmp(&actual, &before[doc], sizeof(float)));
                    auto resident = store.score_resident(doc, qs.data(), 3);
                    check(!std::memcmp(&resident, &actual, 4));
                });
            }
        }
        // Exact zero coordinates take the negative side's top code (15), and a zero row is
        // rejected.
        {
            auto index = mars::test::test_one_bit_index(1, 64, 1);
            index.rotation = mars::rotation(std::make_unique<identity_rotator>(64));
            std::vector<float> x(64);
            x[0] = 1;
            mars::test::encode_rows(index, x.data());
            index.set_document_lengths({1});
            const auto encoded = base + "/zero.res";
            const auto records = encode_records(index, x, 4);
            write_grouped(index, records, 4, encoded);
            mars::search::residual_store store(encoded, index, mars::test::loading_team());
            const auto record = store.read_document(0);
            check(record.size() == 36 && record == records);
            for (size_t d = 1; d < 64; ++d) {
                auto byte = record[(d / 16) * 8 + d % 8];
                check(((byte >> (d % 16 < 8 ? 0 : 4)) & 15) == 15);
            }
            mars::query_object q(x.data(), 64, 4);
            double read, score;
            check(std::abs(store.score(0, &q, 1, read, score) - 1) < 1e-5f);
            check(truncate(encoded.c_str(), std::filesystem::file_size(encoded) - 1) == 0);
            fails([&] {
                mars::search::residual_store truncated(encoded, index, mars::test::loading_team());
            });
            x[0] = 0;
            fails([&] { encode_records(index, x, 4); });
        }
        std::filesystem::remove_all(base);
        mars::print_line(
            "disk residual: 64/128/256D scalar reconstruction, bulk rankings, byte accounting, "
            "coverage and identity failures passed");
    } catch (...) {
        std::filesystem::remove_all(base);
        throw;
    }
}
