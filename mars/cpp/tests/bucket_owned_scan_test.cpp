// search/stages/ivf_scan/bucket_owned_scan.hpp: bucket_owned_candidates against an exact reference
// (every routed bucket scored with the tile kernel, one query token at a time), for resident and
// partition IVF backends, 1-8 threads, batch sizes and k, streamed fetches and concurrent scans;
// bad inputs and read failures must throw. Optional argument: scalar (scalar scan epilogue), narrow
// (64-document partitioned-reduction ranges) or barrier (every bucket loaded before the scan).
#include "search/stages/ivf_scan/bucket_owned_scan.hpp"
#include <unistd.h>
#include <array>
#include <filesystem>
#include <future>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include "exec/team.hpp"
#include "io/fetch.hpp"
#include "kernels/scan/bucket_tile_avx512.hpp"
#include "search/ivf_tier.hpp"
#include "search/stages/ivf_scan/direct_cluster_scan.hpp"
#include "search/stages/ivf_scan/scan_plan.hpp"
#include "search/stages/ivf_scan/scan_profile.hpp"
#include "search/stages/ivf_scan/shared_cluster_materialization.hpp"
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

// The command-line variant (empty, scalar, narrow or barrier) and the settings given as MARS_*
// KEY=VALUE arguments (CMakeLists.txt runs the fetch modes and reductions this way).
std::string variant;
settings test_settings;

// The tier's scan configuration from the settings, as the searcher builds it, with the variant
// applied.
ivf_scan_config scan_config_from_settings() {
    const auto& s = test_settings;
    ivf_scan_config c{s.ivf, s.partition, io::fetch_config_from(s), s.disk.stream};
    if (variant == "scalar")
        c.scan.scan_epilogue = "scalar";
    if (variant == "narrow")
        c.scan.range_shift = 6;
    if (variant == "barrier")
        c.partition.fetch_barrier = true;
    return c;
}

// Exact reference: per-document maxima of each query token over every routed bucket (the scan
// emits positive scores only), summed in ascending token order, best first.
std::vector<grouped_candidate> reference_candidates(const ivf_tier& cache,
                                                    const std::vector<std::vector<size_t>>& routes,
                                                    const std::vector<query_object>& queries,
                                                    size_t dim) {
    const auto plan = make_ivf_scan_plan(routes, false);
    query_lut_context luts(queries.data(), 32, dim);
    std::map<int, std::array<float, 32>> maxima;
    storage::ivf_cluster_buffer buffer;
    for (const auto& g : plan.groups) {
        cache.read_packed_cluster(g.cid, buffer);
        const shared_cluster_view view{buffer};
        const size_t n = cache.packed_cluster_token_count(g.cid);
        for (size_t pos = g.begin; pos < g.end; ++pos)
            scan_bucket_tile<1>(view,
                                g.cid,
                                plan.visits.data() + pos,
                                luts.tables(),
                                queries.data(),
                                dim,
                                0,
                                n,
                                [&](int doc, size_t token, float value) {
                                    auto& best = maxima[doc][token];
                                    if (value > best)
                                        best = value;
                                });
    }
    std::vector<grouped_candidate> out;
    for (const auto& [doc, row] : maxima) {
        float sum = 0;
        for (float value : row)
            sum += value;
        out.push_back({doc, sum});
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
    test_settings = settings::from_values(values);
    if (!variant.empty() && variant != "scalar" && variant != "narrow" && variant != "barrier")
        return 2;
    char temp[] = "/tmp/mars-bucket-scan-XXXXXX";
    if (!mkdtemp(temp))
        return 1;
    const std::string root = temp;
    try {
        for (size_t dim : {64, 128, 256}) {
            const std::vector<size_t> sizes{0, 1, 31, 33, 65, 129, 513, 2049};
            const size_t n = std::accumulate(sizes.begin(), sizes.end(), size_t(0)), docs = 97;
            mvr_index index(n, dim, sizes.size(), 3);
            index.one_bit_codes.assign(n * dim / 8, 13);
            index.one_bit_factors.assign(n, 1);
            std::vector<int> lens(docs, n / docs);
            for (size_t i = 0; i < n % docs; ++i)
                ++lens[i];
            index.set_doc_mapping(lens);
            index.ivf->inv_list.resize(n);
            std::iota(index.ivf->inv_list.begin(), index.ivf->inv_list.end(), 0);
            index.ivf->cluster_pos = {0};
            for (auto size : sizes)
                index.ivf->cluster_pos.push_back(index.ivf->cluster_pos.back() + size);
            const auto path = root + "/" + std::to_string(dim);
            storage::build_persisted_ivf(
                path, index, [&](size_t c, storage::ivf_cluster_buffer& buf) {
                    buf.tokens = sizes[c];
                    buf.padded_tokens = (buf.tokens + 31) / 32 * 32;
                    buf.code_stride = dim / 8;
                    buf.bytes.assign(buf.padded_tokens * (buf.code_stride + 8), 0);
                    for (size_t i = 0; i < buf.padded_tokens * buf.code_stride; ++i)
                        buf.bytes[i] = uint8_t(i * 37 + c * 13);
                    for (size_t i = 0; i < buf.padded_tokens; ++i) {
                        const_cast<float*>(buf.factors())[i] =
                            i < buf.tokens ? float((i + c) % 7) / 8 : 0;
                        const_cast<int*>(buf.doc_ids())[i] =
                            i < buf.tokens ? int(i * docs / std::max(size_t(1), buf.tokens)) : -1;
                    }
                });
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
            for (auto mode : {storage::ivf_backend::resident, storage::ivf_backend::partition}) {
                auto file = std::make_shared<storage::persisted_ivf>(path, index, mode, true);
                ivf_tier cache(index, file);
                cache.configure(scan_config_from_settings());
                use_threads(1);
                grouped_scan_timing timing;
                auto reference = mode == storage::ivf_backend::partition
                                     ? oracle
                                     : reference_candidates(cache, routes, queries, dim);
                if (oracle.empty())
                    oracle = reference;
                else
                    equal(oracle, reference);
                bucket_scan_workspace work;
                for (int threads : {1, 2, 4, 8})
                    for (size_t batch : {1, 2, 4})
                        for (size_t k : {size_t(0), size_t(5), docs + 10}) {
                            use_threads(threads);
                            bucket_scan_metrics metrics;
                            metrics.profile_workers = true;
                            direct_scan_diagnostics diagnostic;
                            diagnostic.cluster_profile = true;
                            auto result = bucket_owned_candidates(
                                *current_team,
                                cache,
                                {routes, queries.data(), dim, docs, k, batch},
                                work,
                                {timing, &diagnostic, &metrics});
                            auto expected = oracle;
                            expected.resize(std::min(k, expected.size()));
                            equal(expected, result);
                            check(metrics.workers.size() == size_t(threads),
                                  "worker profiling rows");
                            check(metrics.buckets == sizes.size(),
                                  "one materialization per bucket");
                            if (mode == storage::ivf_backend::partition && variant == "barrier")
                                check(metrics.fetch_barrier_ms > 0,
                                      "partition fetch barrier timed separately");
                            if (mode == storage::ivf_backend::resident)
                                check(metrics.peak_bucket_bytes == 0,
                                      "resident scan reads in place");
                            size_t owned = 0;
                            for (const auto& sample : diagnostic.clusters)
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
                query_lut_context shared_luts(queries.data(), 32, dim);
                equal(oracle,
                      bucket_owned_candidates(
                          *current_team,
                          cache,
                          {routes, queries.data(), dim, docs, docs, 4, &shared_luts},
                          work,
                          {timing, nullptr, nullptr}));
                query_lut_context wrong_luts(queries.data(), 31, dim);
                rejects([&] {
                    bucket_owned_candidates(
                        *current_team,
                        cache,
                        {routes, queries.data(), dim, docs, docs, 4, &wrong_luts},
                        work,
                        {timing, nullptr, nullptr});
                });
                std::vector<std::vector<size_t>> empty(32);
                equal({},
                      bucket_owned_candidates(*current_team,
                                              cache,
                                              {empty, queries.data(), dim, docs, 10, 4},
                                              work,
                                              {timing}));
                {
                    auto expected = oracle;
                    expected.resize(std::min(size_t(10), expected.size()));
                    equal(expected,
                          bucket_owned_candidates(*current_team,
                                                  cache,
                                                  {routes, queries.data(), dim, docs, 10, 4},
                                                  work,
                                                  {timing}));
                }
                equal(oracle,
                      bucket_owned_candidates(*current_team,
                                              cache,
                                              {routes, queries.data(), dim, docs, docs, 4},
                                              work,
                                              {timing}));
                const bool inline_fetch =
                    io::reads_on_team(io::fetch_config_from(test_settings).mode);
                if (mode == storage::ivf_backend::partition && inline_fetch) {
                    // Inline fetch: scan threads read their own buckets at any thread count, and
                    // a stream left open is refused rather than consumed.
                    for (int threads : {1, 4, 8})
                        for (int round = 0; round < 2; ++round) {
                            use_threads(threads);
                            equal(oracle,
                                  bucket_owned_candidates(
                                      *current_team,
                                      cache,
                                      {routes, queries.data(), dim, docs, docs, 4},
                                      work,
                                      {timing}));
                        }
                    work.stream_begin(cache);
                    rejects([&] {
                        bucket_owned_candidates(*current_team,
                                                cache,
                                                {routes, queries.data(), dim, docs, docs, 4},
                                                work,
                                                {timing});
                    });
                    work.stream_cancel();
                    equal(oracle,
                          bucket_owned_candidates(*current_team,
                                                  cache,
                                                  {routes, queries.data(), dim, docs, docs, 4},
                                                  work,
                                                  {timing}));
                } else if (mode == storage::ivf_backend::partition) {
                    // Buckets streamed during routing: routes submitted concurrently, some twice,
                    // the last token's left for the scan to add; the workspace is then reused.
                    for (int threads : {1, 4, 8})
                        for (int round = 0; round < 2; ++round) {
                            use_threads(threads);
                            work.stream_begin(cache);
#pragma omp parallel for
                            for (int q = 0; q < 31; ++q) {
                                work.stream_submit(routes[q]);
                                if (q % 5 == 0)
                                    work.stream_submit(routes[q]);
                            }
                            equal(oracle,
                                  bucket_owned_candidates(
                                      *current_team,
                                      cache,
                                      {routes, queries.data(), dim, docs, docs, 4},
                                      work,
                                      {timing}));
                        }
                    // An abandoned stream is cancelled by the next one.
                    work.stream_begin(cache);
                    work.stream_submit(routes[0]);
                    work.stream_begin(cache);
                    equal(oracle,
                          bucket_owned_candidates(*current_team,
                                                  cache,
                                                  {routes, queries.data(), dim, docs, docs, 4},
                                                  work,
                                                  {timing}));
                    // A stream holding buckets outside the scanned routes is rejected.
                    std::vector<std::vector<size_t>> fewer(32);
                    fewer[0] = {routes[0].front()};
                    work.stream_begin(cache);
                    work.stream_submit(routes[1]);
                    rejects([&] {
                        bucket_owned_candidates(*current_team,
                                                cache,
                                                {fewer, queries.data(), dim, docs, docs, 4},
                                                work,
                                                {timing});
                    });
                    work.stream_begin(cache);
                    equal(oracle,
                          bucket_owned_candidates(*current_team,
                                                  cache,
                                                  {routes, queries.data(), dim, docs, docs, 4},
                                                  work,
                                                  {timing}));
                }
                if (mode == storage::ivf_backend::resident) {
                    // Concurrent scans of one tier on independent teams.
                    auto job = [&] {
                        const exec::team own(2);
                        bucket_scan_workspace w;
                        grouped_scan_timing t;
                        return bucket_owned_candidates(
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
                bad, index, storage::ivf_backend::partition, true);
            ivf_tier bad_cache(index, broken);
            bad_cache.configure(scan_config_from_settings());
            std::filesystem::resize_file(bad, 4096);
            bucket_scan_workspace work;
            grouped_scan_timing timing;
            use_threads(4);
            rejects([&] {
                bucket_owned_candidates(*current_team,
                                        bad_cache,
                                        {routes, queries.data(), dim, docs, 10, 4},
                                        work,
                                        {timing});
            });
            auto good = std::make_shared<storage::persisted_ivf>(
                path, index, storage::ivf_backend::partition, true);
            ivf_tier good_cache(index, good);
            good_cache.configure(scan_config_from_settings());
            equal(oracle,
                  bucket_owned_candidates(*current_team,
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
