#include "construction/ivf_lookup_build.hpp"
#include <fmt/format.h>
#include <omp.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <exception>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include "core/io.hpp"
#include "search/stages/doc_filter/flat_store.hpp"
#include "storage/bundle.hpp"
#include "storage/ivf_lookup.hpp"
#include "storage/persisted_ivf.hpp"
namespace fs = std::filesystem;
using namespace fmt::literals;

namespace mars::construction {
namespace {
using clock_type = std::chrono::steady_clock;

double since(clock_type::time_point t) {
    return std::chrono::duration<double>(clock_type::now() - t).count();
}

constexpr uint32_t unset = std::numeric_limits<uint32_t>::max();

// The matching key of token `lane` of a 32-token FastScan block with `stride` code bytes per token:
// its 2 * stride nibbles, then the factor's bits. Equal keys mean equal code bytes and factor.
void key_of(const uint8_t* block, size_t lane, size_t stride, float factor, uint8_t* key) {
    const size_t column = 2 * (lane % 8) + (lane % 16) / 8;
    const unsigned shift = lane >= 16 ? 4 : 0;
    for (size_t g = 0; g < 2 * stride; ++g)
        key[g] = (block[g * 16 + column] >> shift) & 15;
    std::memcpy(key + 2 * stride, &factor, sizeof(float));
}

// The parts of a bundle the lookup needs: the routing-only index with the document mapping, the
// flat store and the resident IVF.
struct bundle_view {
    storage::bundle b;
    mvr_index index;
    std::unique_ptr<search::flat_store> flat;
    std::shared_ptr<storage::persisted_ivf> ivf;

    explicit bundle_view(const std::string& dir)
        : b(dir), index(b.file("rotation.bin"), quantized_payload_mode::RoutingOnly) {
        index.set_doc_mapping(load_doclens(b.file("documents.bin")));
        if (b.tier_file("ivf").empty() || b.tier_file("flat").empty())
            throw std::invalid_argument("the IVF lookup needs the bundle's ivf and flat tiers");
        flat = std::make_unique<search::flat_store>(
            b.tier_file("flat"), index, search::flat_store::verify::lean);
        const uint64_t identity = flat->ivf_identity();
        if (!identity)
            throw std::invalid_argument(
                "the flat file records no IVF fingerprint; rebuild the bundle");
        ivf = std::make_shared<storage::persisted_ivf>(
            b.tier_file("ivf"), index, storage::ivf_backend::resident, false, true, &identity);
        ivf->load_payload();
    }
};

// Gathers every document's record through `lookup` and compares it with the resident flat file.
// Returns the number of documents; throws if any record differs.
uint64_t compare_records(const bundle_view& v,
                         const search::flat_store& resident,
                         std::shared_ptr<const storage::ivf_lookup> lookup) {
    search::flat_store gathered(v.b.tier_file("flat"), v.index, search::flat_store::verify::lean);
    gathered.use_ivf(v.ivf, std::move(lookup));
    std::atomic<uint64_t> differ{0}, first{std::numeric_limits<uint64_t>::max()};
    const size_t docs = v.index.num_docs;
#pragma omp parallel
    {
        std::vector<uint8_t> out;
#pragma omp for schedule(dynamic, 1024)
        for (size_t doc = 0; doc < docs; ++doc) {
            const size_t bytes = gathered.record_bytes(doc);
            if (!bytes)
                continue;
            out.assign(bytes, 0xA5);
            gathered.gather_record(doc, out.data());
            if (std::memcmp(out.data(), resident.resident_record(doc), bytes)) {
                differ.fetch_add(1);
                uint64_t f = first.load();
                while (doc < f && !first.compare_exchange_weak(f, doc)) {
                }
            }
        }
    }
    if (differ)
        throw std::runtime_error("IVF-gathered flat records differ from the flat file: " +
                                 std::to_string(differ.load()) + " documents (first " +
                                 std::to_string(first.load()) + ")");
    return docs;
}
}  // namespace

std::string ivf_lookup_report::json() const {
    return fmt::format(
        R"({{"tokens":{tokens},"documents":{documents},"spare_entries":{spare_entries},)"
        R"("file_bytes":{file_bytes},"checked_documents":{checked_documents},)"
        R"("seconds":{{"load":{load:g},"derive":{derive:g},"write":{write:g},"check":{check:g}}}}})",
        "tokens"_a = tokens,
        "documents"_a = documents,
        "spare_entries"_a = spare_entries,
        "file_bytes"_a = file_bytes,
        "checked_documents"_a = checked_documents,
        "load"_a = load_s,
        "derive"_a = derive_s,
        "write"_a = write_s,
        "check"_a = check_s);
}

void write_ivf_lookup_from_lists(const mvr_index& index, const std::string& output) {
    if (!index.ivf || index.ivf->cluster_pos.size() != index.n_clusters + 1)
        throw std::invalid_argument("the IVF lookup needs the index's inverted lists");
    const auto& pos = index.ivf->cluster_pos;
    const auto& inv = index.ivf->inv_list;
    std::vector<uint64_t> starts(index.n_clusters + 1, 0);
    for (size_t c = 0; c < index.n_clusters; ++c)
        starts[c + 1] = starts[c] + (pos[c + 1] - pos[c] + 31) / 32 * 32;
    if (starts.back() > std::numeric_limits<uint32_t>::max())
        throw std::overflow_error(
            "IVF padded positions exceed uint32 (the lookup index stores 32-bit positions)");
    // Position p of bucket c holds inv[pos[c] + p], as pack_cluster lays it out (packed_ivf.cpp).
    // A spilled token keeps its first entry.
    std::vector<uint32_t> positions(index.n, unset);
    for (size_t c = 0; c < index.n_clusters; ++c)
        for (size_t i = pos[c]; i < pos[c + 1]; ++i) {
            const token_id_t token = inv[i];
            if (token < 0 || size_t(token) >= index.n)
                throw std::invalid_argument("inverted list names a token outside the index");
            if (positions[token] == unset)
                positions[token] = uint32_t(starts[c] + (i - pos[c]));
        }
    for (uint32_t p : positions)
        if (p == unset)
            throw std::invalid_argument("a token is in no inverted list");
    storage::write_ivf_lookup(
        output, storage::ivf_fingerprint(index), index.n_clusters, starts.back(), positions);
}

ivf_lookup_report add_ivf_lookup(const std::string& dir, bool check) {
    ivf_lookup_report r;
    auto t = clock_type::now();
    if (!storage::bundle(dir).tier_file("ivf_lookup").empty())
        throw std::invalid_argument(dir + " already has an ivf_lookup tier");
    const std::string output = (fs::path(dir) / ivf_lookup_path).string();
    if (fs::exists(output))
        throw std::invalid_argument("refusing to overwrite " + output);
    bundle_view v(dir);
    v.flat->load_resident();
    r.load_s = since(t);

    t = clock_type::now();
    const auto& ivf = *v.ivf;
    const auto& index = v.index;
    const size_t docs = index.num_docs, n = size_t(index.doc_offsets.back()),
                 buckets = ivf.info().clusters;
    const size_t stride = index.padded_dim / 8, key_bytes = 2 * stride + sizeof(float);
    const auto starts = storage::ivf_bucket_starts(ivf);
    // Group the IVF entries by document: counts, offsets, then the positions. They are sorted
    // within each document below, so the grouping does not depend on the thread schedule.
    std::vector<std::atomic<uint32_t>> count(docs);
#pragma omp parallel for schedule(dynamic, 1024)
    for (size_t c = 0; c < buckets; ++c) {
        const auto view = ivf.resident_view(c);
        for (size_t p = 0; p < view.tokens; ++p)
            count[size_t(view.doc_ids()[p])].fetch_add(1, std::memory_order_relaxed);
    }
    std::vector<uint64_t> first(docs + 1, 0);
    for (size_t d = 0; d < docs; ++d)
        first[d + 1] = first[d] + count[d].load(std::memory_order_relaxed);
    const uint64_t entries = first[docs];
    if (entries != ivf.info().tokens)
        throw std::runtime_error("IVF entry count mismatch");
    if (entries < n)
        throw std::runtime_error("the IVF holds fewer entries than the documents have tokens");
    std::vector<uint32_t> grouped(entries);
    for (size_t d = 0; d < docs; ++d)
        count[d].store(0, std::memory_order_relaxed);
#pragma omp parallel for schedule(dynamic, 1024)
    for (size_t c = 0; c < buckets; ++c) {
        const auto view = ivf.resident_view(c);
        for (size_t p = 0; p < view.tokens; ++p) {
            const size_t d = size_t(view.doc_ids()[p]);
            grouped[first[d] + count[d].fetch_add(1, std::memory_order_relaxed)] =
                uint32_t(starts[c] + p);
        }
    }
    count = std::vector<std::atomic<uint32_t>>();
    std::vector<uint32_t> positions(n, unset);
    std::atomic<uint64_t> spare{0};
    std::exception_ptr error;
    std::mutex error_mutex;
#pragma omp parallel
    {
        std::vector<uint8_t> flat_keys, ivf_keys;
        std::vector<uint32_t> flat_order, ivf_order;
#pragma omp for schedule(dynamic, 256)
        for (size_t d = 0; d < docs; ++d) {
            try {
                const size_t tokens = index.doc_len(d), token0 = size_t(index.doc_offsets[d]);
                const size_t m = size_t(first[d + 1] - first[d]);
                if (m < tokens)
                    throw std::runtime_error("document " + std::to_string(d) + " has " +
                                             std::to_string(tokens) + " tokens but " +
                                             std::to_string(m) + " IVF entries");
                if (!tokens) {
                    if (m)
                        throw std::runtime_error("IVF entries for empty document " +
                                                 std::to_string(d));
                    continue;
                }
                const uint8_t* record = v.flat->resident_record(d);
                const size_t blocks = (tokens + 31) / 32;
                const auto* factors = reinterpret_cast<const float*>(record + blocks * 32 * stride);
                flat_keys.resize(tokens * key_bytes);
                for (size_t t = 0; t < tokens; ++t)
                    key_of(record + (t / 32) * 32 * stride,
                           t % 32,
                           stride,
                           factors[t],
                           &flat_keys[t * key_bytes]);
                ivf_keys.resize(m * key_bytes);
                const uint32_t* entry = grouped.data() + first[d];
                std::sort(grouped.begin() + first[d], grouped.begin() + first[d + 1]);
                for (size_t j = 0; j < m; ++j) {
                    const uint32_t p = entry[j];
                    const size_t c =
                        size_t(std::upper_bound(starts.begin(), starts.end(), uint64_t(p)) -
                               starts.begin()) -
                        1;
                    const auto view = ivf.resident_view(c);
                    const size_t at = p - starts[c];
                    key_of(view.codes() + (at & ~size_t(31)) * stride,
                           at & 31,
                           stride,
                           view.factors()[at],
                           &ivf_keys[j * key_bytes]);
                }
                auto by_key = [&](const std::vector<uint8_t>& keys) {
                    return [&keys, key_bytes](uint32_t a, uint32_t b) {
                        const int c =
                            std::memcmp(&keys[a * key_bytes], &keys[b * key_bytes], key_bytes);
                        return c < 0 || (c == 0 && a < b);
                    };
                };
                flat_order.resize(tokens);
                std::iota(flat_order.begin(), flat_order.end(), 0u);
                std::sort(flat_order.begin(), flat_order.end(), by_key(flat_keys));
                ivf_order.resize(m);
                std::iota(ivf_order.begin(), ivf_order.end(), 0u);
                std::sort(ivf_order.begin(), ivf_order.end(), by_key(ivf_keys));
                // Merge the two sorted lists: equal keys pair up in order. An entry whose key is
                // below the next token's must be a spilled copy of the last matched entry.
                size_t i = 0, j = 0, left = 0;
                const uint8_t* matched = nullptr;
                while (i < tokens && j < m) {
                    const uint8_t* fk = &flat_keys[flat_order[i] * key_bytes];
                    const uint8_t* ik = &ivf_keys[ivf_order[j] * key_bytes];
                    const int cmp = std::memcmp(fk, ik, key_bytes);
                    if (cmp == 0) {
                        positions[token0 + flat_order[i]] = entry[ivf_order[j]];
                        matched = ik;
                        ++i;
                        ++j;
                    } else if (cmp > 0 && matched && !std::memcmp(ik, matched, key_bytes)) {
                        ++left;
                        ++j;
                    } else
                        throw std::runtime_error(
                            "document " + std::to_string(d) + ": token " +
                            std::to_string(flat_order[i]) +
                            (cmp < 0 ? " has no IVF entry with its code and factor"
                                     : ": an IVF entry matches none of its tokens"));
                }
                if (i < tokens)
                    throw std::runtime_error("document " + std::to_string(d) + ": token " +
                                             std::to_string(flat_order[i]) +
                                             " has no IVF entry with its code and factor");
                for (; j < m; ++j, ++left)
                    if (!matched ||
                        std::memcmp(&ivf_keys[ivf_order[j] * key_bytes], matched, key_bytes))
                        throw std::runtime_error("document " + std::to_string(d) +
                                                 ": an IVF entry matches none of its tokens");
                spare.fetch_add(left, std::memory_order_relaxed);
            } catch (...) {
                std::lock_guard<std::mutex> lock(error_mutex);
                if (!error)
                    error = std::current_exception();
            }
        }
    }
    if (error)
        std::rethrow_exception(error);
    if (spare != entries - n)
        throw std::runtime_error("IVF lookup: spare IVF entries do not account for the spill");
    for (uint32_t p : positions)
        if (p == unset)
            throw std::runtime_error("IVF lookup: a token was not matched");
    grouped = std::vector<uint32_t>();
    r.derive_s = since(t);

    t = clock_type::now();
    fs::create_directories(fs::path(output).parent_path());
    storage::write_ivf_lookup(output, ivf.info().index_identity, buckets, starts.back(), positions);
    positions = std::vector<uint32_t>();
    storage::add_to_bundle(dir,
                           {ivf_lookup_path, "ivf_lookup", "", ivf_lookup_layout, "ivf_lookup"});
    r.write_s = since(t);
    r.tokens = n;
    r.documents = docs;
    r.spare_entries = spare;
    r.file_bytes = fs::file_size(output);
    if (check) {
        t = clock_type::now();
        r.checked_documents =
            compare_records(v, *v.flat, std::make_shared<const storage::ivf_lookup>(output, ivf));
        r.check_s = since(t);
    }
    return r;
}

ivf_lookup_report check_ivf_lookup(const std::string& dir) {
    ivf_lookup_report r;
    auto t = clock_type::now();
    bundle_view v(dir);
    const std::string path = v.b.tier_file("ivf_lookup");
    if (path.empty())
        throw std::invalid_argument(dir + " has no ivf_lookup tier");
    v.flat->load_resident();
    auto lookup = std::make_shared<const storage::ivf_lookup>(path, *v.ivf);
    r.load_s = since(t);
    r.tokens = lookup->tokens();
    r.documents = v.index.num_docs;
    r.file_bytes = fs::file_size(path);
    t = clock_type::now();
    r.checked_documents = compare_records(v, *v.flat, std::move(lookup));
    r.check_s = since(t);
    return r;
}
}  // namespace mars::construction
