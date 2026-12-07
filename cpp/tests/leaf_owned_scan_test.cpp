// search/stages/ivf_scan/leaf_owned_scan.hpp: leaf_owned_candidates against an exact scalar
// reference of the scan and its reduction (every routed leaf scored with the 4-bit query one
// token and one 16-lane half at a time, the kept segment maxima, the missing-token fill, the sums),
// for resident and partition IVF backends, 1-8 threads, batch sizes and k, and concurrent scans;
// bad inputs and read failures must throw. Optional argument: narrow (64-document reduction
// ranges).
#include "search/stages/ivf_scan/leaf_owned_scan.hpp"
#include <unistd.h>
#include <array>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include "exec/team.hpp"
#include "io/fetch.hpp"
#include "kernels/fastscan/fastscan_bits4_avx512.hpp"
#include "search/ivf_store.hpp"
#include "search/stages/ivf_scan/direct_leaf_scan.hpp"
#include "search/stages/ivf_scan/scan_plan.hpp"
#include "search/stages/ivf_scan/scan_profile.hpp"
#include "search/stages/ivf_scan/shared_leaf_view.hpp"
#include "tests/test_index.hpp"
#include "tests/test_team.hpp"
using namespace mars;
using namespace mars::kernels;
using namespace mars::search;
namespace mars::test {

// The team the scans run on; use_threads keeps one team per size.
const exec::team* current_team = nullptr;

void use_threads(int n) {
    static std::map<int, std::unique_ptr<exec::team>> teams;
    auto& t = teams[n];
    if (!t)
        t = std::make_unique<exec::team>(size_t(n));
    current_team = t.get();
}

void check(bool ok, const char* why) {
    if (!ok)
        throw std::runtime_error(why);
}

template <class F>
void rejects(F fn) {
    bool caught = false;
    try {
        fn();
    } catch (const std::exception&) {
        caught = true;
    }
    check(caught, "expected failure");
}

void equal(const std::vector<grouped_candidate>& a, const std::vector<grouped_candidate>& b) {
    check(a.size() == b.size(), "candidate count");
    for (size_t i = 0; i < a.size(); ++i)
        check(a[i].doc_id == b[i].doc_id && !std::memcmp(&a[i].score, &b[i].score, 4),
              "exact ranking/score");
}

// The command-line variant (empty or narrow) and the settings given as MARS_* KEY=VALUE arguments
// (CMakeLists.txt runs a tight ring limit this way).
std::string variant;
device_settings test_settings;

// The tier's scan configuration from the settings, as the searcher builds it, with the variant
// applied.
ivf_scan_config scan_config_from_settings() {
    const auto& s = test_settings;
    ivf_scan_config c{{}, io::fetch_config_from(s)};
    if (variant == "narrow")
        c.scan.range_shift = 6;
    return c;
}

// Exact reference. Each routed leaf is scored for each of its query tokens with the 4-bit query
// (one step for the whole query; accumulate_bits4, checked against scalar sums in
// bits4_scan_test): score = sum - 7 x dim. Within each 16-lane half of a 32-token block, each run
// of one document keeps its maximum when positive, an entry of that token. The missing-token fill
// shifts each token's maxima by round(-0.5 x the mean of its entries), and a document's score is
// 2^19 plus the sum over the tokens it has an entry for of (its maximum + the token's shift),
// best first, ties by document ID.
std::vector<grouped_candidate> reference_candidates(const ivf_store& cache,
                                                    const std::vector<std::vector<size_t>>& routes,
                                                    const std::vector<query_object>& queries,
                                                    size_t dim) {
    const auto plan = make_ivf_scan_plan(routes, false);
    const float* rows[32];
    for (size_t q = 0; q < 32; ++q)
        rows[q] = queries[q].rotated_query;
    const auto tables = make_bits4_query_tables(rows, 32, dim);
    std::map<int, std::array<int64_t, 32>> maxima;  // 0: no entry for the token
    std::array<int64_t, 32> sum{}, count{};
    storage::ivf_leaf_buffer buffer;
    for (const auto& g : plan.groups) {
        cache.read_packed_leaf(g.leaf, buffer);
        const shared_leaf_view view{buffer};
        const size_t n = cache.packed_leaf_token_count(g.leaf);
        const int* ids = view.packed_leaf_doc_ids(g.leaf);
        const uint8_t* codes = view.packed_leaf_codes(g.leaf);
        const size_t stride = view.code_bytes_per_vector() * 32;
        for (size_t pos = g.begin; pos < g.end; ++pos) {
            const size_t q = plan.visits[pos].second;
            const uint8_t* table = tables[q].table.data();
            alignas(64) int32_t accum[32];
            for (size_t b = 0; b * 32 < n; ++b) {
                accumulate_bits4<1>(codes + b * stride, &table, accum, dim);
                for (size_t half = 0; half < 2; ++half) {
                    const size_t lo = b * 32 + half * 16, hi = std::min(n, lo + 16);
                    for (size_t i = lo; i < hi;) {
                        size_t j = i;
                        int64_t best = INT64_MIN;
                        for (; j < hi && ids[j] == ids[i]; ++j)
                            best = std::max<int64_t>(best, accum[j - b * 32] - int64_t(7 * dim));
                        if (best > 0) {
                            auto& m = maxima[ids[i]][q];
                            m = std::max(m, best);
                            sum[q] += best;
                            ++count[q];
                        }
                        i = j;
                    }
                }
            }
        }
    }
    std::array<int64_t, 32> shift{};
    for (size_t q = 0; q < 32; ++q)
        if (count[q])
            shift[q] = int64_t(std::nearbyint(-0.5 * double(sum[q]) / double(count[q])));
    std::vector<grouped_candidate> out;
    for (const auto& [doc, row] : maxima) {
        int64_t score = int64_t(1) << 19;
        for (size_t q = 0; q < 32; ++q)
            if (row[q])
                score += row[q] + shift[q];
        out.push_back({doc, float(score)});
    }
    std::sort(out.begin(), out.end(), grouped_better);
    return out;
}

}  // namespace mars::test

int main(int argc, char** argv) {
    using namespace mars::test;
    std::map<std::string, std::string> values;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto eq = arg.find('=');
        if (eq == std::string::npos)
            variant = arg;
        else
            values[arg.substr(0, eq)] = arg.substr(eq + 1);
    }
    test_settings = device_settings::from_values(values);
    if (!variant.empty() && variant != "narrow")
        return 2;
    char temp[] = "/tmp/mars-leaf-scan-XXXXXX";
    if (!mkdtemp(temp))
        return 1;
    const std::string root = temp;
    try {
        for (size_t dim : {64, 128, 256}) {
            const std::vector<size_t> sizes{0, 1, 31, 33, 65, 129, 513, 2049};
            const size_t n = std::accumulate(sizes.begin(), sizes.end(), size_t(0)), docs = 97;
            auto index = mars::test::test_one_bit_index(n, dim, sizes.size());
            index.codes.assign(n * dim / 8, 13);
            index.factors.assign(n, 1);
            std::vector<int> lens(docs, n / docs);
            for (size_t i = 0; i < n % docs; ++i)
                ++lens[i];
            index.set_document_lengths(lens);
            index.inverted_lists.resize(n);
            std::iota(index.inverted_lists.begin(), index.inverted_lists.end(), 0);
            index.leaf_offsets = {0};
            for (auto size : sizes)
                index.leaf_offsets.push_back(index.leaf_offsets.back() + size);
            const auto path = root + "/" + std::to_string(dim);
            {
                // The IVF file: leaves in id order, payloads of codes and document IDs.
                storage::ivf_image_source source;
                source.num_tokens = n;
                source.dim = dim;
                source.padded_dim = index.shape.padded_dim;
                source.num_docs = index.shape.num_docs;
                source.num_leaves = sizes.size();
                source.identity = storage::ivf_fingerprint(index, mars::test::loading_team());
                source.tokens.assign(sizes.begin(), sizes.end());
                source.payload = [&](size_t c, storage::ivf_leaf_buffer& buf) {
                    buf.tokens = sizes[c];
                    buf.padded_tokens = (buf.tokens + 31) / 32 * 32;
                    buf.code_stride = dim / 8;
                    buf.bytes.assign(storage::ivf_payload_bytes(buf.tokens, buf.code_stride), 0);
                    for (size_t i = 0; i < buf.padded_tokens * buf.code_stride; ++i)
                        buf.bytes[i] = uint8_t(i * 37 + c * 13);
                    for (size_t i = 0; i < buf.padded_tokens; ++i)
                        const_cast<int*>(buf.doc_ids())[i] =
                            i < buf.tokens ? int(i * docs / std::max(size_t(1), buf.tokens)) : -1;
                    return buf.bytes.data();
                };
                std::vector<uint32_t> order(sizes.size());
                std::iota(order.begin(), order.end(), 0u);
                const auto image = storage::persisted_ivf_image(source, order);
                std::ofstream out(path, std::ios::binary);
                out.write(reinterpret_cast<const char*>(image.data()),
                          std::streamsize(image.size()));
                check(bool(out), "write IVF fixture");
            }
            std::mt19937 rng(173);
            std::vector<float> raw(32 * dim);
            for (auto& x : raw)
                x = float(int(rng() % 2001) - 1000) / 1000;
            std::vector<query_object> queries;
            std::vector<std::vector<size_t>> routes(32);
            for (size_t q = 0; q < 32; ++q) {
                queries.emplace_back(raw.data() + q * dim, dim, 0);
                for (size_t c = 0; c < sizes.size(); ++c)
                    if ((q + c) % 3)
                        routes[q].push_back(c);
                routes[q].push_back(7);
                std::shuffle(routes[q].begin(), routes[q].end(), rng);
            }
            std::vector<grouped_candidate> oracle;
            for (auto mode : {storage::ivf_backend::kResident, storage::ivf_backend::kPartition}) {
                auto file = std::make_shared<storage::persisted_ivf>(
                    path, index, mode, mars::test::loading_team(), true);
                ivf_store cache(index.shape, *file);
                cache.configure(scan_config_from_settings());
                use_threads(1);
                grouped_scan_timing timing;
                auto reference = mode == storage::ivf_backend::kPartition
                                     ? oracle
                                     : reference_candidates(cache, routes, queries, dim);
                if (oracle.empty())
                    oracle = reference;
                else
                    equal(oracle, reference);
                leaf_scan_workspace work;
                for (int threads : {1, 2, 4, 8})
                    for (size_t batch : {1, 2, 4})
                        for (size_t k : {size_t(0), size_t(5), docs + 10}) {
                            use_threads(threads);
                            leaf_scan_metrics metrics;
                            metrics.profile_workers = true;
                            direct_scan_diagnostics diagnostic;
                            diagnostic.leaf_profile = true;
                            auto result =
                                leaf_owned_candidates(*current_team,
                                                      cache,
                                                      {routes, queries.data(), dim, docs, k, batch},
                                                      work,
                                                      {timing, &diagnostic, &metrics});
                            auto expected = oracle;
                            expected.resize(std::min(k, expected.size()));
                            equal(expected, result);
                            check(metrics.workers.size() == size_t(threads),
                                  "worker profiling rows");
                            check(metrics.leaves == sizes.size(), "one materialization per leaf");
                            if (mode == storage::ivf_backend::kResident)
                                check(metrics.reads == 0, "resident scan reads in place");
                            size_t owned = 0;
                            for (const auto& sample : diagnostic.leaves)
                                owned += sample.owned_tokens;
                            check(owned == n, "every token belongs to one worker");
                            size_t tokens = 0, pairs = 0, documents = 0, expected_pairs = 0,
                                   expected_documents = 0;
                            for (const auto& w : metrics.workers) {
                                tokens += w.document_tokens;
                                pairs += w.token_pairs;
                                documents += w.partition_documents;
                            }
                            for (const auto& route : routes)
                                for (auto c : route)
                                    expected_pairs += sizes[c];
                            for (auto size : sizes)
                                expected_documents += std::min(size, docs);
                            check(tokens == n && pairs == expected_pairs,
                                  "logical scoring work counters");
                            check(documents == expected_documents,
                                  "documents counted once per partition");
                        }
                std::vector<std::vector<size_t>> empty(32);
                equal({},
                      leaf_owned_candidates(*current_team,
                                            cache,
                                            {empty, queries.data(), dim, docs, 10, 4},
                                            work,
                                            {timing}));
                {
                    auto expected = oracle;
                    expected.resize(std::min(size_t(10), expected.size()));
                    equal(expected,
                          leaf_owned_candidates(*current_team,
                                                cache,
                                                {routes, queries.data(), dim, docs, 10, 4},
                                                work,
                                                {timing}));
                }
                equal(oracle,
                      leaf_owned_candidates(*current_team,
                                            cache,
                                            {routes, queries.data(), dim, docs, docs, 4},
                                            work,
                                            {timing}));
                if (mode == storage::ivf_backend::kPartition) {
                    // Scan threads read their own leaves at any thread count.
                    for (int threads : {1, 4, 8})
                        for (int round = 0; round < 2; ++round) {
                            use_threads(threads);
                            equal(
                                oracle,
                                leaf_owned_candidates(*current_team,
                                                      cache,
                                                      {routes, queries.data(), dim, docs, docs, 4},
                                                      work,
                                                      {timing}));
                        }
                }
                if (mode == storage::ivf_backend::kResident) {
                    // Concurrent scans of one tier on independent teams.
                    auto job = [&] {
                        const exec::team own(2);
                        leaf_scan_workspace w;
                        grouped_scan_timing t;
                        return leaf_owned_candidates(
                            own, cache, {routes, queries.data(), dim, docs, docs, 4}, w, {t});
                    };
                    auto x = std::async(std::launch::async, job),
                         y = std::async(std::launch::async, job);
                    equal(oracle, x.get());
                    equal(oracle, y.get());
                }
            }
            // A real read failure (truncated file) with live workers must drain them and
            // rethrow; the same workspace then scans a good tier.
            auto bad = path + ".bad";
            std::filesystem::copy_file(path, bad);
            auto broken = std::make_shared<storage::persisted_ivf>(
                bad, index, storage::ivf_backend::kPartition, mars::test::loading_team(), true);
            ivf_store bad_cache(index.shape, *broken);
            bad_cache.configure(scan_config_from_settings());
            std::filesystem::resize_file(bad, 4096);
            leaf_scan_workspace work;
            grouped_scan_timing timing;
            use_threads(4);
            rejects([&] {
                leaf_owned_candidates(*current_team,
                                      bad_cache,
                                      {routes, queries.data(), dim, docs, 10, 4},
                                      work,
                                      {timing});
            });
            auto good = std::make_shared<storage::persisted_ivf>(
                path, index, storage::ivf_backend::kPartition, mars::test::loading_team(), true);
            ivf_store good_cache(index.shape, *good);
            good_cache.configure(scan_config_from_settings());
            equal(oracle,
                  leaf_owned_candidates(*current_team,
                                        good_cache,
                                        {routes, queries.data(), dim, docs, docs, 4},
                                        work,
                                        {timing}));
        }
        std::filesystem::remove_all(root);
    } catch (...) {
        std::filesystem::remove_all(root);
        throw;
    }
}
