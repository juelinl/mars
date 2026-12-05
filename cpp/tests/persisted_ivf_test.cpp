// Persisted IVF files (storage/persisted_ivf.hpp): written from a leaf producer in a given leaf
// order (persisted_ivf_image) and read back through the resident and partition backends,
// search::ivf_store and the leaf scan. Every leaf must read back as the producer wrote it, byte
// for byte, and touch no more pages than its size needs; identity mismatches, corrupt or truncated
// files, files in other formats and invalid orders must be rejected.
#include "storage/persisted_ivf.hpp"
#include <fmt/format.h>
#include <immintrin.h>
#include <omp.h>
#include <unistd.h>
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <numeric>
#include <random>
#include "config/settings.hpp"
#include "core/print.hpp"
#include "exec/team.hpp"
#include "search/ivf_store.hpp"
#include "search/one_bit_index.hpp"
#include "search/stages/ivf_scan/direct_leaf_scan.hpp"
#include "tests/test_index.hpp"
#include "tests/test_team.hpp"
using namespace fmt::literals;

namespace mars::test {
using produce_fn = std::function<void(size_t, storage::ivf_leaf_buffer&)>;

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

// Writes the IVF file of `index`'s leaves, as `produce` fills them, stored in `order` (identity
// order when empty).
void write_ivf(const std::string& path,
               const one_bit_index& index,
               const produce_fn& produce,
               std::vector<uint32_t> order = {}) {
    storage::ivf_image_source s;
    s.num_tokens = index.shape.num_tokens;
    s.dim = index.shape.dim;
    s.padded_dim = index.shape.padded_dim;
    s.num_docs = index.shape.num_docs;
    s.num_leaves = index.shape.num_leaves;
    s.identity = storage::ivf_fingerprint(index, mars::test::loading_team());
    for (size_t c = 0; c < index.shape.num_leaves; ++c)
        s.tokens.push_back(index.leaf_offsets[c + 1] - index.leaf_offsets[c]);
    s.payload = [&](size_t c, storage::ivf_leaf_buffer& scratch) {
        produce(c, scratch);
        storage::validate_ivf_leaf(scratch, s.tokens[c], s.padded_dim / 8, s.num_docs);
        return scratch.bytes.data();
    };
    if (order.empty()) {
        order.resize(index.shape.num_leaves);
        std::iota(order.begin(), order.end(), 0u);
    }
    const auto image = storage::persisted_ivf_image(s, order);
    check(image.size() % 4096 == 0, "image of whole pages");
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(image.data()), std::streamsize(image.size()));
    check(bool(out), "write IVF fixture");
}

// CRC-32C as the file stores it (from 0, not inverted).
uint64_t crc(const uint8_t* p, size_t bytes) {
    uint64_t value = 0;
    for (; bytes >= 8; p += 8, bytes -= 8) {
        uint64_t word;
        std::memcpy(&word, p, 8);
        value = _mm_crc32_u64(value, word);
    }
    while (bytes--)
        value = _mm_crc32_u8(uint32_t(value), *p++);
    return value;
}

// Sets the 8-byte header field at `offset` of the file at `path` and reseals the header checksum
// (its last 8 bytes), so only the field's meaning is wrong.
void patch_header(const std::string& path, size_t offset, uint64_t value) {
    std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
    uint8_t header[128];
    f.read(reinterpret_cast<char*>(header), 128);
    std::memcpy(header + offset, &value, 8);
    const uint64_t sum = crc(header, 120);
    std::memcpy(header + 120, &sum, 8);
    f.seekp(0);
    f.write(reinterpret_cast<const char*>(header), 128);
}

// A 4 KiB-aligned buffer of `bytes` inside `storage`.
unsigned char* aligned_buffer(std::vector<unsigned char>& storage, size_t bytes) {
    storage.resize(bytes + 4096);
    return reinterpret_cast<unsigned char*>((reinterpret_cast<uintptr_t>(storage.data()) + 4095) /
                                            4096 * 4096);
}
}  // namespace mars::test

int main() {
    using namespace mars::test;
    namespace storage = mars::storage;
    char name[] = "/tmp/mars-ivf-file-XXXXXX";
    if (!mkdtemp(name))
        return 1;
    std::string dir = name;
    try {
        {
            // An empty leaf stored before a leaf with a smaller id, as IVF chain orders
            // produce: both start at the same offset, and the file still tiles.
            const std::vector<size_t> sizes{33, 0, 1};
            const size_t n = 34, dim = 64;
            auto index = mars::test::test_one_bit_index(n, dim, sizes.size());
            index.codes.resize(n * dim / 8, 7);
            index.factors.assign(n, 1.0f);
            index.set_document_lengths(std::vector<int>(n, 1));
            index.inverted_lists.resize(n);
            std::iota(index.inverted_lists.begin(), index.inverted_lists.end(), 0);
            index.leaf_offsets = {0, 33, 33, 34};
            produce_fn produce = [&](size_t cid, storage::ivf_leaf_buffer& b) {
                b.tokens = sizes[cid];
                b.padded_tokens = (b.tokens + 31) / 32 * 32;
                b.code_stride = dim / 8;
                b.bytes.assign(storage::ivf_payload_bytes(b.tokens, b.code_stride), 0);
                auto ids = const_cast<int*>(b.doc_ids());
                for (size_t i = 0; i < b.padded_tokens; ++i)
                    ids[i] = i < b.tokens ? int(index.leaf_offsets[cid] + i) : -1;
            };
            const auto path = dir + "/empty-first.ivf";
            write_ivf(path, index, produce, {1, 0, 2});
            storage::persisted_ivf file(
                path, index, storage::ivf_backend::kResident, mars::test::loading_team(), true);
            for (size_t c = 0; c < sizes.size(); ++c) {
                storage::ivf_leaf_buffer expected, actual;
                produce(c, expected);
                file.read_leaf(c, actual);
                check(actual.tokens == expected.tokens && actual.bytes == expected.bytes,
                      "empty-first order");
            }
        }
        for (size_t dim : {64, 128, 256}) {
            const std::vector<size_t> sizes{0, 1, 31, 33, 65, 4097};
            const size_t n = std::accumulate(sizes.begin(), sizes.end(), size_t(0));
            auto index = mars::test::test_one_bit_index(n, dim, sizes.size());
            index.codes.resize(n * dim / 8, 13);
            index.factors.assign(n, 1.0f);
            index.set_document_lengths(std::vector<int>(n, 1));
            index.inverted_lists.resize(n);
            std::iota(index.inverted_lists.begin(), index.inverted_lists.end(), 0);
            index.leaf_offsets = {0};
            for (auto size : sizes)
                index.leaf_offsets.push_back(index.leaf_offsets.back() + size);
            produce_fn produce = [&](size_t cid, storage::ivf_leaf_buffer& b) {
                b.tokens = sizes[cid];
                b.padded_tokens = (b.tokens + 31) / 32 * 32;
                b.code_stride = dim / 8;
                b.bytes.assign(storage::ivf_payload_bytes(b.tokens, b.code_stride), 0);
                for (size_t i = 0; i < b.padded_tokens * b.code_stride; ++i)
                    b.bytes[i] = uint8_t((i * 37 + cid) % 256);
                auto ids = const_cast<int*>(b.doc_ids());
                for (size_t i = 0; i < b.padded_tokens; ++i)
                    ids[i] = i < b.tokens ? int(index.leaf_offsets[cid] + i) : -1;
            };
            const auto path = dir + "/" + std::to_string(dim) + ".ivf";
            write_ivf(path, index, produce);
            {
                // Leaves stored in another order: the same ids and payloads through both
                // backends, and each leaf touches only the pages its size needs.
                // Non-permutations are rejected.
                std::vector<uint32_t> order(sizes.size());
                std::iota(order.rbegin(), order.rend(), 0u);
                const auto moved = path + ".reversed";
                write_ivf(moved, index, produce, order);
                for (auto mode :
                     {storage::ivf_backend::kResident, storage::ivf_backend::kPartition}) {
                    storage::persisted_ivf file(
                        moved, index, mode, mars::test::loading_team(), true);
                    for (size_t c = 0; c < sizes.size(); ++c) {
                        storage::ivf_leaf_buffer expected, actual;
                        produce(c, expected);
                        const auto extent = file.leaf_extent(c);
                        check(extent.bytes == (expected.bytes.size() + 4095) / 4096 * 4096,
                              "a leaf touches the fewest pages");
                        if (mode == storage::ivf_backend::kPartition) {
                            std::vector<unsigned char> buf;
                            auto* data = aligned_buffer(buf, size_t(1) << 20);
                            const auto view = file.read_partition(c, data, size_t(1) << 20);
                            check(view.tokens == expected.tokens, "reordered partition tokens");
                            if (!expected.bytes.empty())
                                check(
                                    !std::memcmp(
                                        view.codes(), expected.bytes.data(), expected.bytes.size()),
                                    "reordered partition payload");
                        } else {
                            file.read_leaf(c, actual);
                            check(
                                actual.tokens == expected.tokens && actual.bytes == expected.bytes,
                                "reordered payload");
                        }
                    }
                }
                std::vector<uint32_t> duplicate(sizes.size(), 0u);
                rejects([&] { write_ivf(moved + ".bad", index, produce, duplicate); });
                rejects([&] { write_ivf(moved + ".bad", index, produce, {0, 1}); });
                std::filesystem::remove(moved);
            }
            // Resident backend, buffered and O_DIRECT, adapted as search::ivf_store: exact payloads,
            // stable view addresses, concurrent readers, and an out-of-range leaf rejected.
            for (bool direct : {false, true}) {
                auto owner =
                    std::make_shared<storage::persisted_ivf>(path,
                                                             index,
                                                             storage::ivf_backend::kResident,
                                                             mars::test::loading_team(),
                                                             direct);
                auto& file = *owner;
                mars::search::ivf_store adapted(index.shape, *owner);
                auto moved = std::move(adapted);
                adapted = std::move(moved);
                size_t payload = 0;
                for (size_t c = 0; c < sizes.size(); ++c) {
                    storage::ivf_leaf_buffer expected, actual;
                    produce(c, expected);
                    payload += expected.bytes.size();
                    file.read_leaf(c, actual);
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
                            check(!view.codes() && !view.doc_ids(), "empty resident view");
                    }
                    check(expected.bytes == actual.bytes, "exact persisted bytes");
                    check(actual.tokens == sizes[c], "token count");
                    check(adapted.packed_leaf_padded_tokens(c) == expected.padded_tokens,
                          "adapted padding");
                }
                std::vector<std::future<void>> jobs;
                for (size_t t = 0; t < 4; ++t)
                    jobs.push_back(std::async(std::launch::async, [&] {
                        for (int repeat = 0; repeat < 2; ++repeat)
                            for (size_t c = 1; c < sizes.size(); ++c) {
                                storage::ivf_leaf_buffer a, b;
                                produce(c, a);
                                file.read_leaf(c, b);
                                check(a.bytes == b.bytes, "concurrent leaf reads");
                                check(!std::memcmp(a.bytes.data(),
                                                   file.resident_view(c).codes(),
                                                   a.bytes.size()),
                                      "concurrent resident views");
                            }
                    }));
                for (auto& job : jobs)
                    job.get();
                rejects([&] {
                    storage::ivf_leaf_buffer b;
                    file.read_leaf(sizes.size(), b);
                });
                check(file.resident_payload_bytes() == payload,
                      "resident payload: the leaves without page padding");
            }
            {
                // Deferred payload: no resident data until load_payload, which still works after
                // the index's codes and mapping have been released, and may be called twice.
                storage::persisted_ivf file(path,
                                            index,
                                            storage::ivf_backend::kResident,
                                            mars::test::loading_team(),
                                            false,
                                            true);
                check(file.resident_payload_bytes() == 0, "deferred allocation");
                check(!file.has_resident_view(), "view unavailable before load");
                rejects([&] { file.resident_view(1); });
                storage::ivf_leaf_buffer b, a;
                produce(1, a);
                rejects([&] { file.read_leaf(1, b); });
                auto codes = std::move(index.codes);
                auto scales = std::move(index.factors);
                auto ids = index.token_documents;
                auto tokens = index.inverted_lists;
                std::vector<int>().swap(index.token_documents);
                std::vector<mars::token_id_t>().swap(index.inverted_lists);
                check(index.token_documents.capacity() == 0 && index.inverted_lists.capacity() == 0,
                      "mapping allocations released");
                file.load_payload(mars::test::loading_team());
                file.load_payload(mars::test::loading_team());
                file.read_leaf(1, b);
                check(a.bytes == b.bytes, "activate after source release");
                index.codes = std::move(codes);
                index.factors = std::move(scales);
                index.token_documents = std::move(ids);
                index.inverted_lists = std::move(tokens);
            }
            {
                // A resident load is a snapshot: later writes to the file do not change it.
                // Reopening the changed file fails its checksum.
                const auto snapshot_path = path + ".snapshot";
                std::filesystem::copy_file(path, snapshot_path);
                storage::persisted_ivf snapshot(snapshot_path,
                                                index,
                                                storage::ivf_backend::kResident,
                                                mars::test::loading_team());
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
                snapshot.load_payload(mars::test::loading_team());
                check(snapshot.resident_view(1).codes() == view.codes(),
                      "idempotent load preserves views");
                rejects([&] { snapshot.resident_view(sizes.size()); });
                rejects([&] {
                    storage::persisted_ivf broken(snapshot_path,
                                                  index,
                                                  storage::ivf_backend::kResident,
                                                  mars::test::loading_team());
                });
            }
            // Files in the formats of earlier engines are refused, even with a valid checksum:
            // version 3 or 4, fp32 or fp16 factors, delta-coded IDs.
            for (auto [offset, value] : std::vector<std::pair<size_t, uint64_t>>{
                     {8, 3}, {8, 4}, {88, 0}, {88, 1}, {96, 1}, {112, 5}}) {
                const auto old = path + ".old";
                std::filesystem::copy_file(
                    path, old, std::filesystem::copy_options::overwrite_existing);
                patch_header(old, offset, value);
                rejects([&] {
                    storage::persisted_ivf refused(
                        old, index, storage::ivf_backend::kResident, mars::test::loading_team());
                });
            }
            {
                // The resealed header itself is accepted when nothing changed.
                const auto same = path + ".same";
                std::filesystem::copy_file(path, same);
                patch_header(same, 8, 5);
                storage::persisted_ivf file(
                    same, index, storage::ivf_backend::kResident, mars::test::loading_team());
            }
            // A file built from another index (a changed code) and a flipped byte in the header or
            // the payload are rejected by both backends.
            index.codes[0] ^= 1;
            rejects([&] {
                storage::persisted_ivf wrong(
                    path, index, storage::ivf_backend::kResident, mars::test::loading_team());
            });
            index.codes[0] ^= 1;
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
                    storage::persisted_ivf broken(
                        bad, index, storage::ivf_backend::kResident, mars::test::loading_team());
                });
                rejects([&] {
                    storage::persisted_ivf broken(
                        bad, index, storage::ivf_backend::kPartition, mars::test::loading_team());
                    std::vector<unsigned char> buf;
                    auto* data = aligned_buffer(buf, size_t(1) << 20);
                    broken.read_partition(1, data, size_t(1) << 20);
                });
                if (offset == 4096) {
                    // A read error inside the scan's workers must reach the caller.
                    auto owner = std::make_shared<storage::persisted_ivf>(
                        bad, index, storage::ivf_backend::kPartition, mars::test::loading_team());
                    mars::search::ivf_store cache(index.shape, *owner);
                    std::vector<float> input(32 * dim, 0.25f);
                    std::vector<mars::query_object> queries;
                    for (size_t q = 0; q < 32; ++q)
                        queries.emplace_back(input.data() + q * dim, dim, 0);
                    std::vector<std::vector<size_t>> routes(32, std::vector<size_t>{1});
                    std::vector<size_t> ids;
                    mars::search::search_profile profile;
                    const mars::exec::team team(2);
                    rejects([&] {
                        mars::search::rank_direct_leaf_routes(
                            team, cache, {routes, queries.data(), dim, n, 10, 2}, ids, profile);
                    });
                }
            }
            // A truncated file is rejected.
            auto bad = path + ".bad";
            check(truncate(bad.c_str(), std::filesystem::file_size(bad) - 1) == 0,
                  "truncate fixture");
            rejects([&] {
                storage::persisted_ivf broken(
                    bad, index, storage::ivf_backend::kResident, mars::test::loading_team());
            });
        }
        std::filesystem::remove_all(dir);
        mars::print_line(
            "PASS persisted IVF: dimensions 64/128/256, empty/tail/multipage leaves, exact bytes, "
            "page-aligned placement, concurrent reads, resident and partition backends, identity, "
            "corruption and old-format checks");
    } catch (const std::exception& e) {
        std::filesystem::remove_all(dir);
        mars::print_stderr("{error}", "error"_a = e.what());
        return 1;
    }
}
