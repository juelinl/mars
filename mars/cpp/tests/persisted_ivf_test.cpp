// Persisted IVF files (storage/persisted_ivf.hpp): built from a cluster producer, relaid out in
// another cluster order (packed or page-aligned, delta-coded IDs, fp16 or no factors) and read back
// through the resident and partition backends, search::ivf_tier and the partition prefetcher. Every
// cluster must read back as the producer wrote it, byte for byte; identity mismatches, corrupt or
// truncated files and invalid relayouts must be rejected.
#include "storage/persisted_ivf.hpp"
#include <fmt/format.h>
#include <immintrin.h>
#include <omp.h>
#include <unistd.h>
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <future>
#include <numeric>
#include <random>
#include "config/settings.hpp"
#include "core/print.hpp"
#include "exec/team.hpp"
#include "search/index.hpp"
#include "search/ivf_tier.hpp"
#include "search/stages/ivf_scan/direct_cluster_scan.hpp"
#include "storage/partition_prefetch.hpp"
using namespace fmt::literals;

namespace mars::test {

// Partition loader settings with the given workers and coalescing cap (the rest default), as the
// searcher builds them.
mars::partition_settings partition_with(size_t workers, size_t coalesce) {
    mars::partition_settings p;
    p.io_workers = workers;
    p.coalesce_bytes = coalesce;
    return p;
}

void check(bool x, const char* msg) {
    if (!x)
        throw std::runtime_error(msg);
}

template <class F>
void rejects(F f) {
    bool yes = false;
    try {
        f();
    } catch (const std::exception&) {
        yes = true;
    }
    check(yes, "expected rejection");
}

}  // namespace mars::test

int main() {
    using namespace mars::test;
    char name[] = "/tmp/mars-ivf-file-XXXXXX";
    if (!mkdtemp(name))
        return 1;
    std::string dir = name;
    try {
        {
            // An empty cluster stored before a cluster with a smaller id, as IVF chain orders
            // produce: both start at the same offset, and the file still tiles.
            const std::vector<size_t> sizes{33, 0, 1};
            const size_t n = 34, dim = 64;
            mars::mvr_index index(n, dim, sizes.size(), 3);
            index.one_bit_codes.resize(n * dim / 8, 7);
            index.one_bit_factors.assign(n, 1.0f);
            index.set_doc_mapping(std::vector<int>(n, 1));
            index.ivf->inv_list.resize(n);
            std::iota(index.ivf->inv_list.begin(), index.ivf->inv_list.end(), 0);
            index.ivf->cluster_pos = {0, 33, 33, 34};
            auto produce = [&](size_t cid, mars::storage::ivf_cluster_buffer& b) {
                b.tokens = sizes[cid];
                b.padded_tokens = (b.tokens + 31) / 32 * 32;
                b.code_stride = dim / 8;
                b.bytes.assign(b.padded_tokens * (b.code_stride + 8), 0);
                auto factors = const_cast<float*>(b.factors());
                auto ids = const_cast<int*>(b.doc_ids());
                for (size_t i = 0; i < b.padded_tokens; ++i) {
                    factors[i] = i < b.tokens ? 0.5f : 0;
                    ids[i] = i < b.tokens ? int(index.ivf->cluster_pos[cid] + i) : -1;
                }
            };
            const auto path = dir + "/empty-first.ivf", moved = path + ".moved";
            mars::storage::build_persisted_ivf(path, index, produce);
            mars::storage::relayout_persisted_ivf(path, moved, {1, 0, 2});
            mars::storage::persisted_ivf file(
                moved, index, mars::storage::ivf_backend::resident, true);
            for (size_t c = 0; c < sizes.size(); ++c) {
                mars::storage::ivf_cluster_buffer expected, actual;
                produce(c, expected);
                file.read_cluster(c, actual);
                check(actual.tokens == expected.tokens && actual.bytes == expected.bytes,
                      "empty-first relayout");
            }
        }
        {
            // Delta-coded IDs (file version 4): sorted IDs with repeats and gaps of every width,
            // relaid out packed and page-aligned. Resident loads expand them; partition views keep
            // them coded until decode_delta_ids.
            const std::vector<size_t> sizes{0, 1, 2, 31, 32, 33, 64, 65, 100, 4097};
            const size_t n = std::accumulate(sizes.begin(), sizes.end(), size_t(0)), dim = 128;
            const size_t docs = size_t(1) << 22;  // room for gaps up to ~21 bits
            mars::mvr_index index(n, dim, sizes.size(), 3);
            index.one_bit_codes.resize(n * dim / 8, 13);
            index.one_bit_factors.assign(n, 1.0f);
            std::vector<int> lengths(docs, 0);  // `docs` documents (IDs up to docs - 1), n tokens
            std::fill(lengths.begin(), lengths.begin() + n, 1);
            index.set_doc_mapping(lengths);
            index.ivf->inv_list.resize(n);
            std::iota(index.ivf->inv_list.begin(), index.ivf->inv_list.end(), 0);
            index.ivf->cluster_pos = {0};
            for (auto size : sizes)
                index.ivf->cluster_pos.push_back(index.ivf->cluster_pos.back() + size);
            auto ids_of = [&](size_t cid) {  // sorted, repeats, gaps 0 .. ~2^20
                std::vector<int> ids(sizes[cid]);
                uint64_t id = cid * 7, step = 1;
                for (size_t i = 0; i < ids.size(); ++i) {
                    ids[i] = int(std::min<uint64_t>(id, docs - 1));
                    id += (i % 5 == 0) ? 0 : step;
                    step = step * 3 % (uint64_t(1) << 20) + (i % 3);
                }
                return ids;
            };
            auto produce = [&](size_t cid, mars::storage::ivf_cluster_buffer& b) {
                b.tokens = sizes[cid];
                b.padded_tokens = (b.tokens + 31) / 32 * 32;
                b.code_stride = dim / 8;
                b.bytes.assign(b.padded_tokens * (b.code_stride + 8), 0);
                for (size_t i = 0; i < b.padded_tokens * b.code_stride; ++i)
                    b.bytes[i] = uint8_t((i * 37 + cid) % 256);
                auto factors = const_cast<float*>(b.factors());
                auto ids = const_cast<int*>(b.doc_ids());
                const auto want = ids_of(cid);
                for (size_t i = 0; i < b.padded_tokens; ++i) {
                    factors[i] = i < b.tokens ? float(i % 7 + 1) / 8 : 0;
                    ids[i] = i < b.tokens ? want[i] : -1;
                }
            };
            const auto path = dir + "/delta.ivf";
            mars::storage::build_persisted_ivf(path, index, produce);
            std::vector<uint32_t> order(sizes.size());
            std::iota(order.rbegin(), order.rend(), 0u);
            for (bool aligned : {false, true}) {
                const auto moved = path + (aligned ? ".aligned-delta" : ".packed-delta");
                mars::storage::relayout_persisted_ivf(path, moved, order, aligned, true);
                check(std::filesystem::file_size(moved) <=
                          std::filesystem::file_size(path) + 4096 * sizes.size(),
                      "delta file size");
                for (auto mode : {mars::storage::ivf_backend::resident,
                                  mars::storage::ivf_backend::partition}) {
                    mars::storage::persisted_ivf file(moved, index, mode, true);
                    std::vector<unsigned char> buf(size_t(1) << 21);
                    auto* data = reinterpret_cast<unsigned char*>(
                        (reinterpret_cast<uintptr_t>(buf.data()) + 4095) / 4096 * 4096);
                    for (size_t c = 0; c < sizes.size(); ++c) {
                        mars::storage::ivf_cluster_buffer expected, actual;
                        produce(c, expected);
                        if (mode == mars::storage::ivf_backend::resident) {
                            file.read_cluster(c, actual);
                            check(
                                actual.tokens == expected.tokens && actual.bytes == expected.bytes,
                                "delta resident payload expands exactly");
                            continue;
                        }
                        auto view = file.read_partition(c, data, buf.size() - 4096);
                        check(view.tokens == expected.tokens, "delta partition tokens");
                        if (!view.tokens)
                            continue;
                        check(view.has_delta_ids() && !view.doc_ids(),
                              "partition view keeps IDs coded");
                        const size_t fixed = expected.padded_tokens * (expected.code_stride + 4);
                        check(!std::memcmp(view.codes(), expected.bytes.data(), fixed),
                              "delta codes and factors");
                        std::vector<int> ids;
                        mars::storage::decode_delta_ids(view, ids);
                        check(!std::memcmp(ids.data(),
                                           expected.doc_ids(),
                                           expected.padded_tokens * sizeof(int)),
                              "decoded IDs");
                        view.separate_doc_ids = ids.data();
                        check(view.doc_ids() == ids.data() && !view.has_delta_ids(),
                              "decoded view");
                    }
                }
                // A version 4 file relaid out again keeps its coded payloads.
                mars::storage::relayout_persisted_ivf(
                    moved, moved + ".again", order, aligned, false);
                mars::storage::persisted_ivf again(
                    moved + ".again", index, mars::storage::ivf_backend::resident, true);
                for (size_t c = 0; c < sizes.size(); ++c) {
                    mars::storage::ivf_cluster_buffer expected, actual;
                    produce(c, expected);
                    again.read_cluster(c, actual);
                    check(actual.bytes == expected.bytes, "v4 relaid out again");
                }
                std::filesystem::remove(moved);
                std::filesystem::remove(moved + ".again");
            }
            // Version 5: factors stored as fp16 or not at all, IDs int32 or delta-coded. Resident
            // loads expand them (fp16 to fp32, none to 1); partition views keep them as stored and
            // expand_factors converts.
            using mars::storage::factor_format;
            for (auto factors : {factor_format::fp16, factor_format::none})
                for (bool delta : {false, true}) {
                    const auto moved = path + ".v5-" + mars::storage::factor_format_name(factors) +
                                       (delta ? "-delta" : "");
                    mars::storage::relayout_persisted_ivf(path, moved, order, true, delta, factors);
                    auto stored = [&](float f) {
                        return factors == factor_format::fp16
                                   ? _cvtsh_ss(_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT))
                                   : 1.0f;
                    };
                    for (auto mode : {mars::storage::ivf_backend::resident,
                                      mars::storage::ivf_backend::partition}) {
                        mars::storage::persisted_ivf file(moved, index, mode, true);
                        check(file.info().version == 5 && file.info().factors == factors &&
                                  file.info().delta_ids == delta,
                              "v5 file info");
                        std::vector<unsigned char> buf(size_t(1) << 21);
                        auto* data = reinterpret_cast<unsigned char*>(
                            (reinterpret_cast<uintptr_t>(buf.data()) + 4095) / 4096 * 4096);
                        for (size_t c = 0; c < sizes.size(); ++c) {
                            mars::storage::ivf_cluster_buffer expected, actual;
                            produce(c, expected);
                            auto* want = const_cast<float*>(expected.factors());
                            for (size_t i = 0; i < expected.padded_tokens; ++i)
                                want[i] = factors == factor_format::none ? 1.0f : stored(want[i]);
                            if (mode == mars::storage::ivf_backend::resident) {
                                file.read_cluster(c, actual);
                                check(actual.tokens == expected.tokens &&
                                          actual.bytes == expected.bytes,
                                      "v5 resident payload expands to fp32 factors and int32 IDs");
                                continue;
                            }
                            auto view = file.read_partition(c, data, buf.size() - 4096);
                            check(view.tokens == expected.tokens, "v5 partition tokens");
                            if (!view.tokens)
                                continue;
                            check(view.factors_stored == factors && !view.factors(),
                                  "v5 view keeps factors as stored");
                            check(!std::memcmp(view.codes(),
                                               expected.bytes.data(),
                                               expected.padded_tokens * expected.code_stride),
                                  "v5 codes");
                            std::vector<float> scratch, ones;
                            mars::storage::expand_factors(view, scratch, ones);
                            check(!std::memcmp(view.factors(),
                                               expected.factors(),
                                               expected.tokens * sizeof(float)),
                                  "v5 expanded factors");
                            std::vector<int> ids;
                            if (delta) {
                                check(view.has_delta_ids() && !view.doc_ids(), "v5 delta view");
                                mars::storage::decode_delta_ids(view, ids);
                                view.separate_doc_ids = ids.data();
                            }
                            check(!std::memcmp(view.doc_ids(),
                                               expected.doc_ids(),
                                               expected.tokens * sizeof(int)),
                                  "v5 IDs");
                            check(view.payload_bytes() <= file.cluster_extent(c).bytes,
                                  "v5 payload bytes");
                        }
                    }
                    // Relaying out in the same factor format is allowed. Any other format is
                    // refused, since only fp32 factors can be converted.
                    mars::storage::relayout_persisted_ivf(
                        moved, moved + ".again", order, false, delta, factors);
                    mars::storage::persisted_ivf again(
                        moved + ".again", index, mars::storage::ivf_backend::resident, true);
                    check(again.info().factors == factors, "v5 relaid out again");
                    rejects([&] {
                        mars::storage::relayout_persisted_ivf(moved, moved + ".fp32", order);
                    });
                    if (factors == factor_format::none)
                        rejects([&] {
                            mars::storage::relayout_persisted_ivf(
                                moved, moved + ".fp16", order, false, delta, factor_format::fp16);
                        });
                    std::filesystem::remove(moved);
                    std::filesystem::remove(moved + ".again");
                }
            std::filesystem::remove(path);
        }
        for (size_t dim : {64, 128, 256}) {
            const std::vector<size_t> sizes{0, 1, 31, 33, 65, 4097};
            const size_t n = std::accumulate(sizes.begin(), sizes.end(), size_t(0));
            mars::mvr_index index(n, dim, sizes.size(), 3);
            index.one_bit_codes.resize(n * dim / 8, 13);
            index.one_bit_factors.assign(n, 1.0f);
            index.set_doc_mapping(std::vector<int>(n, 1));
            index.ivf->inv_list.resize(n);
            std::iota(index.ivf->inv_list.begin(), index.ivf->inv_list.end(), 0);
            index.ivf->cluster_pos.clear();
            index.ivf->cluster_pos.reserve(sizes.size() + 1);
            index.ivf->cluster_pos.push_back(0);
            for (auto size : sizes)
                index.ivf->cluster_pos.push_back(index.ivf->cluster_pos.back() + size);
            auto produce = [&](size_t cid, mars::storage::ivf_cluster_buffer& b) {
                b.tokens = sizes[cid];
                b.padded_tokens = (b.tokens + 31) / 32 * 32;
                b.code_stride = dim / 8;
                b.bytes.assign(b.padded_tokens * (b.code_stride + 8), 0);
                auto codes = b.bytes.data();
                for (size_t i = 0; i < b.padded_tokens * b.code_stride; ++i)
                    codes[i] = uint8_t((i * 37 + cid) % 256);
                auto factors = const_cast<float*>(b.factors());
                auto ids = const_cast<int*>(b.doc_ids());
                for (size_t i = 0; i < b.padded_tokens; ++i) {
                    factors[i] = i < b.tokens ? float(i % 7 + 1) / 8 : 0;
                    ids[i] = i < b.tokens ? int(index.ivf->cluster_pos[cid] + i) : -1;
                }
            };
            const auto path = dir + "/" + std::to_string(dim) + ".ivf";
            mars::storage::build_persisted_ivf(path, index, produce);
            // Building over an existing file is refused.
            rejects([&] { mars::storage::build_persisted_ivf(path, index, produce); });
            {
                // Clusters stored in another order (relayout_persisted_ivf): the same ids, payloads
                // and identity through every backend. Non-permutations and an existing output are
                // rejected.
                std::vector<uint32_t> order(sizes.size());
                std::iota(order.rbegin(), order.rend(), 0u);
                const auto moved = path + ".reversed";
                mars::storage::relayout_persisted_ivf(path, moved, order);
                check(std::filesystem::file_size(moved) == std::filesystem::file_size(path),
                      "relayout keeps the size");
                for (auto mode : {mars::storage::ivf_backend::resident,
                                  mars::storage::ivf_backend::partition}) {
                    mars::storage::persisted_ivf file(moved, index, mode, true);
                    for (size_t c = 0; c < sizes.size(); ++c) {
                        mars::storage::ivf_cluster_buffer expected, actual;
                        produce(c, expected);
                        if (mode == mars::storage::ivf_backend::partition) {
                            std::vector<unsigned char> buf(size_t(1) << 20);
                            auto* data = reinterpret_cast<unsigned char*>(
                                (reinterpret_cast<uintptr_t>(buf.data()) + 4095) / 4096 * 4096);
                            const auto view = file.read_partition(c, data, buf.size() - 4096);
                            check(view.tokens == expected.tokens, "relaid partition tokens");
                            if (!expected.bytes.empty())
                                check(
                                    !std::memcmp(
                                        view.codes(), expected.bytes.data(), expected.bytes.size()),
                                    "relaid partition payload");
                        } else {
                            file.read_cluster(c, actual);
                            check(
                                actual.tokens == expected.tokens && actual.bytes == expected.bytes,
                                "relaid payload");
                        }
                    }
                }
                std::vector<uint32_t> duplicate(sizes.size(), 0u);
                rejects([&] {
                    mars::storage::relayout_persisted_ivf(path, moved + ".bad", duplicate);
                });
                rejects(
                    [&] { mars::storage::relayout_persisted_ivf(path, moved, order); });  // exists
                std::filesystem::remove(moved);
            }
            // Resident backend, buffered and O_DIRECT, adapted as search::ivf_tier: exact payloads,
            // stable view addresses, concurrent readers, and an out-of-range cluster rejected.
            for (bool direct : {false, true}) {
                auto owner = std::make_shared<mars::storage::persisted_ivf>(
                    path, index, mars::storage::ivf_backend::resident, direct);
                auto& file = *owner;
                mars::search::ivf_tier adapted(index, owner);
                auto moved = std::move(adapted);
                adapted = std::move(moved);
                for (size_t c = 0; c < sizes.size(); ++c) {
                    mars::storage::ivf_cluster_buffer expected, actual;
                    produce(c, expected);
                    file.read_cluster(c, actual);
                    {
                        auto view = file.resident_view(c);
                        check(view.tokens == expected.tokens, "view token count");
                        check(view.codes() == file.resident_view(c).codes(),
                              "stable resident address");
                        if (!expected.bytes.empty())
                            check(!std::memcmp(
                                      view.codes(), expected.bytes.data(), expected.bytes.size()),
                                  "view exact payload");
                        else
                            check(!view.codes() && !view.factors() && !view.doc_ids(),
                                  "empty resident view");
                        check(adapted.packed_cluster_codes(c) == view.codes(),
                              "cache returns resident pointer");
                    }
                    check(expected.bytes == actual.bytes, "exact persisted bytes");
                    check(actual.tokens == sizes[c], "token count");
                    check(adapted.packed_cluster_padded_tokens(c) == expected.padded_tokens,
                          "adapted padding");
                    if (expected.tokens) {
                        check(!std::memcmp(adapted.packed_cluster_codes(c),
                                           expected.codes(),
                                           expected.padded_tokens * expected.code_stride),
                              "adapted codes");
                        check(!std::memcmp(adapted.packed_cluster_factors(c),
                                           expected.factors(),
                                           expected.padded_tokens * 4),
                              "adapted scales");
                        check(!std::memcmp(adapted.packed_cluster_doc_ids(c),
                                           expected.doc_ids(),
                                           expected.padded_tokens * 4),
                              "adapted IDs");
                    }
                }
                std::vector<std::future<void>> jobs;
                for (size_t t = 0; t < 4; ++t)
                    jobs.push_back(std::async(std::launch::async, [&] {
                        for (int repeat = 0; repeat < 2; ++repeat)
                            for (size_t c = 1; c < sizes.size(); ++c) {
                                mars::storage::ivf_cluster_buffer a, b;
                                produce(c, a);
                                file.read_cluster(c, b);
                                check(a.bytes == b.bytes, "concurrent cluster reads");
                                check(!std::memcmp(a.bytes.data(),
                                                   file.resident_view(c).codes(),
                                                   a.bytes.size()),
                                      "concurrent resident views");
                            }
                    }));
                for (auto& job : jobs)
                    job.get();
                rejects([&] {
                    mars::storage::ivf_cluster_buffer b;
                    file.read_cluster(sizes.size(), b);
                });
                check(file.resident_payload_bytes() == file.info().payload_bytes,
                      "resident payload size");
            }
            {
                // Deferred payload: no resident data until load_payload, which still works after
                // the index's codes and mapping have been released, and may be called twice.
                mars::storage::persisted_ivf file(
                    path, index, mars::storage::ivf_backend::resident, false, true);
                check(file.resident_payload_bytes() == 0, "deferred allocation");
                check(!file.has_resident_view(), "view unavailable before load");
                rejects([&] { file.resident_view(1); });
                mars::storage::ivf_cluster_buffer b, a;
                produce(1, a);
                rejects([&] { file.read_cluster(1, b); });
                auto codes = std::move(index.one_bit_codes);
                auto scales = std::move(index.one_bit_factors);
                auto ids = index.doc_ids;
                auto tokens = index.ivf->inv_list;
                std::vector<int>().swap(index.doc_ids);
                std::vector<mars::token_id_t>().swap(index.ivf->inv_list);
                check(index.doc_ids.capacity() == 0 && index.ivf->inv_list.capacity() == 0,
                      "mapping allocations released");
                file.load_payload();
                file.load_payload();
                file.read_cluster(1, b);
                check(a.bytes == b.bytes, "activate after source release");
                index.one_bit_codes = std::move(codes);
                index.one_bit_factors = std::move(scales);
                index.doc_ids = std::move(ids);
                index.ivf->inv_list = std::move(tokens);
            }
            {
                // A resident load is a snapshot: later writes to the file do not change it.
                // Reopening the changed file fails its checksum.
                const auto snapshot_path = path + ".snapshot";
                std::filesystem::copy_file(path, snapshot_path);
                mars::storage::persisted_ivf snapshot(
                    snapshot_path, index, mars::storage::ivf_backend::resident);
                auto view = snapshot.resident_view(1);
                const auto first = view.codes()[0];
                {
                    std::fstream f(snapshot_path, std::ios::binary | std::ios::in | std::ios::out);
                    char changed = char(first ^ 1);
                    f.seekp(4096);
                    f.write(&changed, 1);
                }
                check(view.codes()[0] == first,
                      "resident snapshot independent of backing-file changes");
                snapshot.load_payload();
                check(snapshot.resident_view(1).codes() == view.codes(),
                      "idempotent load preserves views");
                rejects([&] { snapshot.resident_view(sizes.size()); });
                rejects([&] {
                    mars::storage::persisted_ivf broken(
                        snapshot_path, index, mars::storage::ivf_backend::resident);
                });
            }
            // Partition prefetcher at coalescing caps of 0, one page and 256 KiB: exact payloads,
            // reads that match the plan and lie between the union of pages and the per-partition
            // total, leases that outlive finish, and every buffer returned after finish,
            // cancellation and read errors.
            for (bool direct : {false, true})
                for (size_t cap : {size_t(0), size_t(4096), size_t(262144)}) {
                    using namespace mars::io;
                    using namespace mars::storage;
                    using namespace mars::search;
                    persisted_ivf file(path, index, ivf_backend::partition, direct);
                    partition_prefetch loader(file, partition_with(3, cap));
                    std::vector<size_t> ids(sizes.size());
                    std::iota(ids.begin(), ids.end(), 0);
                    for (int repeat = 0; repeat < 3; ++repeat) {
                        loader.begin(ids);
                        if (repeat == 1) {
                            loader.wait_loaded();
                            check(loader.stats().reads == loader.stats().planned_reads,
                                  "fetch barrier completes every read");
                        }
                        std::vector<bool> seen(ids.size());
                        std::vector<partition_prefetch::item> retained;
                        for (size_t i = 0; i < ids.size(); ++i) {
                            auto item = loader.take();
                            check(!seen[item.ordinal], "unique partition ownership");
                            seen[item.ordinal] = true;
                            ivf_cluster_buffer expected;
                            produce(ids[item.ordinal], expected);
                            if (!expected.bytes.empty())
                                check(!std::memcmp(expected.bytes.data(),
                                                   item.view.codes(),
                                                   expected.bytes.size()),
                                      "direct extent view exact bytes");
                            if (item.owner)
                                check(reinterpret_cast<uintptr_t>(item.owner->data) % 4096 == 0,
                                      "direct read alignment");
                            retained.push_back(std::move(item));
                        }
                        loader.finish();
                        auto stats = loader.stats();
                        std::vector<uint64_t> pages;
                        size_t independent = 0;
                        for (auto cid : ids) {
                            const auto extent = file.cluster_extent(cid, 4096);
                            independent += extent.bytes;
                            for (uint64_t p = extent.offset / 4096;
                                 p < (extent.offset + extent.bytes) / 4096;
                                 ++p)
                                pages.push_back(p);
                        }
                        std::sort(pages.begin(), pages.end());
                        pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
                        check(stats.independent_bytes == independent, "independent page estimate");
                        check(stats.unique_bytes == pages.size() * 4096, "unique page estimate");
                        check(stats.read_bytes == stats.planned_bytes &&
                                  stats.reads == stats.planned_reads,
                              "actual reads match plan");
                        check(stats.read_bytes <= independent &&
                                  stats.read_bytes >= stats.unique_bytes,
                              "coalescing page bounds");
                        if (cap == 262144) {
                            check(stats.read_bytes == stats.unique_bytes,
                                  "large cap reads union once");
                            bool shared = false;
                            for (size_t i = 0; i < retained.size(); ++i)
                                for (size_t j = i + 1; j < retained.size(); ++j)
                                    if (retained[i].owner && retained[i].owner == retained[j].owner)
                                        shared = true;
                            check(shared, "neighbor partitions share allocation");
                        }
                        // Leases survive finish, and releasing one view must not recycle another's
                        // payload.
                        for (auto& item : retained) {
                            ivf_cluster_buffer expected;
                            produce(ids[item.ordinal], expected);
                            if (!expected.bytes.empty())
                                check(!std::memcmp(expected.bytes.data(),
                                                   item.view.codes(),
                                                   expected.bytes.size()),
                                      "retained shared payload");
                            item.owner.reset();
                        }
                        check(loader.stats().pool.in_use_bytes == 0, "all buffers recycled");
                    }
                    loader.begin(ids);
                    loader.finish(true);
                    check(loader.stats().pool.in_use_bytes == 0, "cancellation drains buffers");
                    loader.begin({});
                    loader.finish();
                    auto bad = path + ".extentbad";
                    std::filesystem::copy_file(
                        path, bad, std::filesystem::copy_options::overwrite_existing);
                    persisted_ivf broken(bad, index, ivf_backend::partition, direct);
                    partition_prefetch errors(broken, partition_with(2, cap));
                    std::filesystem::resize_file(bad, 4096);
                    errors.begin(ids);
                    rejects([&] {
                        for (size_t i = 0; i < ids.size(); ++i)
                            errors.take();
                    });
                    rejects([&] { errors.finish(true); });
                    check(errors.stats().pool.in_use_bytes == 0, "failed extent buffers drained");
                    std::filesystem::remove(bad);
                }
            // A file built from another index (a changed code) and a flipped byte in the header or
            // the payload are rejected by both backends.
            index.one_bit_codes[0] ^= 1;
            rejects([&] {
                mars::storage::persisted_ivf wrong(
                    path, index, mars::storage::ivf_backend::resident);
            });
            index.one_bit_codes[0] ^= 1;
            for (size_t offset : {size_t(0), size_t(96), size_t(4096)}) {
                auto bad = path + ".bad";
                std::filesystem::copy_file(
                    path, bad, std::filesystem::copy_options::overwrite_existing);
                {
                    std::fstream f(bad, std::ios::binary | std::ios::in | std::ios::out);
                    char b;
                    f.seekg(offset);
                    f.read(&b, 1);
                    b ^= 1;
                    f.seekp(offset);
                    f.write(&b, 1);
                }
                rejects([&] {
                    mars::storage::persisted_ivf broken(
                        bad, index, mars::storage::ivf_backend::resident);
                });
                rejects([&] {
                    mars::storage::persisted_ivf broken(
                        bad, index, mars::storage::ivf_backend::partition);
                    std::vector<unsigned char> buf(size_t(1) << 20);
                    auto* data = reinterpret_cast<unsigned char*>(
                        (reinterpret_cast<uintptr_t>(buf.data()) + 4095) / 4096 * 4096);
                    broken.read_partition(1, data, buf.size() - 4096);
                });
                if (offset == 4096) {
                    // A read error inside the scan's workers must reach the caller.
                    auto owner = std::make_shared<mars::storage::persisted_ivf>(
                        bad, index, mars::storage::ivf_backend::partition);
                    mars::search::ivf_tier cache(index, owner);
                    std::vector<float> input(32 * dim, 0.25f);
                    std::vector<mars::query_object> queries;
                    for (size_t q = 0; q < 32; ++q)
                        queries.emplace_back(input.data() + q * dim, dim, 0);
                    std::vector<std::vector<size_t>> routes(32, std::vector<size_t>{1});
                    std::vector<size_t> ids;
                    mars::search::search_profile profile;
                    const mars::exec::team team(2);
                    rejects([&] {
                        mars::search::rank_direct_cluster_routes(
                            team,
                            cache,
                            {routes, queries.data(), dim, n, 10, 2},
                            mars::search::ivf_scan_variant::cluster_compact,
                            ids,
                            profile);
                    });
                }
            }
            // A truncated file is rejected, and a producer that writes a wrong token count leaves
            // no output.
            auto bad = path + ".bad";
            check(truncate(bad.c_str(), std::filesystem::file_size(bad) - 1) == 0,
                  "truncate fixture");
            rejects([&] {
                mars::storage::persisted_ivf broken(
                    bad, index, mars::storage::ivf_backend::resident);
            });
            rejects([&] {
                mars::storage::build_persisted_ivf(
                    path + ".invalid",
                    index,
                    [&](size_t cid, mars::storage::ivf_cluster_buffer& b) {
                        produce(cid, b);
                        b.tokens += 1;
                    });
            });
            check(!std::filesystem::exists(path + ".invalid"), "failed output removed");
        }
        std::filesystem::remove_all(dir);
        mars::print_line(
            "PASS persisted IVF: dimensions 64/128/256, empty/tail/multipage clusters, exact bytes, "
            "concurrent reads, resident and partition backends, identity and corruption checks");
    } catch (const std::exception& e) {
        std::filesystem::remove_all(dir);
        mars::print_stderr("{error}", "error"_a = e.what());
        return 1;
    }
}
