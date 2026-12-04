// The flat tier gathered from the resident IVF (flat location "ivf", storage/ivf_lookup.hpp)
// against the flat file. A build writes the ivf_lookup tier, mars_build --ivf-lookup derives it for
// a bundle without one, and every gathered record must equal the flat file's byte for byte, also
// after relayout and placement. Fetches and searches must match the flat tier's, and bad lookups, a
// non-resident IVF or a missing tier must be refused.
#include <fmt/format.h>
#include <unistd.h>
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "construction/bundle_build.hpp"
#include "construction/ivf_lookup_build.hpp"
#include "construction/onepass_build.hpp"
#include "core/io.hpp"
#include "core/print.hpp"
#include "exec/team.hpp"
#include "kernels/refine/refine_tables.hpp"
#include "search/index.hpp"
#include "search/search.hpp"
#include "search/searcher.hpp"
#include "search/stages/doc_filter/flat_store.hpp"
#include "storage/bundle.hpp"
#include "storage/ivf_lookup.hpp"
#include "storage/persisted_ivf.hpp"
namespace fs = std::filesystem;
using namespace mars;
using namespace fmt::literals;

namespace mars::test {

namespace {
void check(bool ok, const std::string& what) {
    if (!ok)
        throw std::runtime_error(what);
}

template <class F>
void fails(F f, const std::string& what) {
    bool threw = false;
    try {
        f();
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, what);
}

std::string slurp(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::ostringstream s;
    s << in.rdbuf();
    return s.str();
}

constexpr int d = 128;

// Writes raw.bin and doclens.bin: 4000 tokens around 16 centres in 128 dimensions, documents of
// 1..70 tokens (several blocks), and two documents that repeat a token (identical codes).
std::vector<float> write_inputs(const fs::path& dir) {
    constexpr int centres = 16;
    std::mt19937_64 rng(5);
    std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<int> lens;
    int n = 0;
    while (n < 4000) {
        const int len = std::min(1 + int(rng() % 70), 4000 - n);
        lens.push_back(len);
        n += len;
    }
    std::vector<float> centre(centres * d), data(size_t(n) * d);
    for (auto& x : centre)
        x = normal(rng);
    for (int t = 0; t < n; ++t) {
        const int c = int(rng() % centres);
        for (int j = 0; j < d; ++j)
            data[size_t(t) * d + j] = centre[c * d + j] + 0.3f * normal(rng);
    }
    // Repeated tokens inside documents 3 and 10: identical codes and factors.
    for (int doc : {3, 10}) {
        int first = 0;
        for (int i = 0; i < doc; ++i)
            first += lens[i];
        for (int t = 1; t < lens[doc]; t += 2)
            std::copy_n(data.begin() + size_t(first) * d, d, data.begin() + size_t(first + t) * d);
    }
    std::ofstream raw(dir / "raw.bin", std::ios::binary);
    raw.write(reinterpret_cast<const char*>(&n), 4).write(reinterpret_cast<const char*>(&d), 4);
    raw.write(reinterpret_cast<const char*>(data.data()),
              std::streamsize(data.size() * sizeof(float)));
    std::ofstream doclens(dir / "doclens.bin", std::ios::binary);
    const int docs = int(lens.size());
    doclens.write(reinterpret_cast<const char*>(&docs), 4);
    doclens.write(reinterpret_cast<const char*>(lens.data()),
                  std::streamsize(lens.size() * sizeof(int)));
    return data;
}

template <class T>
void write_vector(const fs::path& path, const std::vector<T>& v) {
    std::ofstream(path, std::ios::binary)
        .write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * sizeof(T)));
}

// A bundle's serving view: RoutingOnly index, lean flat store, resident IVF.
struct view {
    storage::bundle b;
    mvr_index index;
    std::shared_ptr<storage::persisted_ivf> ivf;

    explicit view(const std::string& dir,
                  storage::ivf_backend backend = storage::ivf_backend::resident)
        : b(dir), index(b.file("rotation.bin"), quantized_payload_mode::RoutingOnly) {
        index.set_doc_mapping(load_doclens(b.file("documents.bin")));
        const search::flat_store flat(b.tier_file("flat"), index, search::flat_store::verify::lean);
        const uint64_t identity = flat.ivf_identity();
        ivf = std::make_shared<storage::persisted_ivf>(
            b.tier_file("ivf"), index, backend, false, true, &identity);
        ivf->load_payload();
    }

    std::unique_ptr<search::flat_store> flat() const {
        return std::make_unique<search::flat_store>(
            b.tier_file("flat"), index, search::flat_store::verify::lean);
    }
};

std::vector<size_t> run_search(const search::searcher& s,
                               const exec::team& team,
                               const float* query,
                               size_t k,
                               const search_params& params,
                               const search::disk_search_options& options) {
    return s.search(team, query, 32, k, params, options);
}
}  // namespace

}  // namespace mars::test

int main() {
    using namespace mars::test;
    try {
        const fs::path dir =
            fs::temp_directory_path() / ("ivf_flat_test_" + std::to_string(getpid()));
        fs::create_directories(dir);
        const auto data = write_inputs(dir);
        // One-pass build with fp32 factors in the flat and IVF tiers, so that place_bundle below
        // can rewrite them in any layout.
        const auto config = construction::parse_onepass_config(
            "{\"data\": \"raw.bin\", \"doclens\": \"doclens.bin\", \"partition\": {\"sample\": 4000, \"holdout\": "
            "200, \"parents\": 5, \"leaves\": 37, \"coarse_points\": 64, \"backend\": \"fp32\"}, \"router\": "
            "{\"bits\": [4]}, \"onepass\": {\"flat_layout\": \"32-aligned\", \"ivf_layout\": \"packed\"}}",
            dir.string());
        const std::string built = (dir / "bundle").string();
        construction::build_onepass(config, built, {}, "ivf_flat_test");
        check(!storage::bundle(built).tier_file("ivf_lookup").empty(),
              "a build writes the ivf_lookup tier");
        storage::verify_bundle(built, true);
        auto report = construction::check_ivf_lookup(built);
        check(
            report.checked_documents == storage::bundle(built).documents() && report.tokens == 4000,
            "built lookup: every gathered record equals the flat file's");

        // The same bundle without the tier (the build's other files, linked), then the tier
        // derived from its IVF and flat tiers.
        const std::string plain = (dir / "plain").string();
        {
            const storage::bundle src(built);
            storage::bundle_writer w(plain);
            w.record_hashes(true);
            for (const auto& f : src.files()) {
                if (f.kind == "ivf_lookup")
                    continue;
                // Files of no tier: the rotation, the documents and the stored orders.
                if (f.kind == "rotation" || f.kind == "documents" || f.kind.ends_with("_order")) {
                    w.place(src.file(f.path), {f.path, f.kind, f.bits, f.layout});
                    continue;
                }
                w.place(src.file(f.path),
                        {f.path,
                         f.kind,
                         f.bits,
                         f.layout,
                         f.kind == "residual" ? "residual" + f.bits : f.kind,
                         f.kind == "router" ? "rabitq-" + f.bits : std::string()});
            }
            w.publish({src.dim(), src.dim(), src.tokens(), src.documents(), src.partitions()},
                      "{\"tool\": \"ivf_flat_test\"}");
        }
        check(storage::bundle(plain).tier_file("ivf_lookup").empty(), "plain bundle has no lookup");
        fails([&] { construction::check_ivf_lookup(plain); }, "checked a bundle without a lookup");
        {
            search::serving_config sc;
            sc.flat_backend = "ivf";
            fails([&] { search::searcher(search::resolve_bundle(plain, 8).inputs, sc, {}); },
                  "served flat ivf without the ivf_lookup tier");
        }
        report = construction::add_ivf_lookup(plain);
        check(report.checked_documents == storage::bundle(plain).documents() &&
                  report.spare_entries == 0,
              "derived lookup: every gathered record equals the flat file's");
        storage::verify_bundle(plain, true);
        fails([&] { construction::add_ivf_lookup(plain); }, "derived a second lookup");
        // Unique tokens pair up exactly as the build's inverted lists say. Repeated tokens are
        // interchangeable and may pair differently, so only documents without repeats are compared.
        {
            const view v(built);
            const storage::ivf_lookup a(storage::bundle(built).tier_file("ivf_lookup"), *v.ivf);
            const storage::ivf_lookup b(storage::bundle(plain).tier_file("ivf_lookup"), *v.ivf);
            size_t same = 0, repeated = 0;
            for (size_t doc = 0; doc < v.index.num_docs; ++doc)
                for (size_t g = size_t(v.index.doc_offsets[doc]);
                     g < size_t(v.index.doc_offsets[doc + 1]);
                     ++g) {
                    if (doc == 3 || doc == 10) {
                        repeated += a.position(g) != b.position(g);
                        continue;
                    }
                    check(a.position(g) == b.position(g),
                          "derived position differs from the inverted lists'");
                    ++same;
                }
            check(same > 3000, "compared positions");
            mars::print_line(
                "derived lookup: {same} positions as built, {repeated} repeated tokens paired differently",
                "same"_a = same,
                "repeated"_a = repeated);
        }

        // Fetch through the IVF source against the resident flat file.
        {
            const view v(plain);
            auto resident = v.flat();
            resident->load_resident();
            auto gathered = v.flat();
            auto lookup =
                std::make_shared<const storage::ivf_lookup>(v.b.tier_file("ivf_lookup"), *v.ivf);
            fails([&] { resident->use_ivf(v.ivf, lookup); }, "IVF source on a resident store");
            gathered->use_ivf(v.ivf, lookup);
            check(gathered->ivf_source() && !gathered->reads() && !resident->reads(), "reads()");
            const size_t padded = v.index.padded_dim;
            std::vector<float> rotated(32 * padded);
            std::mt19937 rng(9);
            std::normal_distribution<float> normal(0.f, 1.f);
            for (auto& x : rotated)
                x = normal(rng);
            std::vector<query_object> queries;
            for (size_t q = 0; q < 32; ++q)
                queries.emplace_back(rotated.data() + q * padded, padded, 4);
            kernels::refine_tables tables;
            kernels::prepare_lut_tables(queries.data(), 32, padded, 16, tables);
            std::vector<size_t> docs(v.index.num_docs);
            for (size_t i = 0; i < docs.size(); ++i)
                docs[i] = i;
            std::shuffle(docs.begin(), docs.end(), std::mt19937(4));
            docs.push_back(docs[5]);
            for (size_t threads : {1, 3, 8}) {
                const exec::team team(threads);
                const auto want =
                    resident->fetch_and_score(team, docs, tables, queries.data(), 32, true);
                const auto got = gathered->fetch_and_score(
                    team, docs, tables, queries.data(), 32, true, io::fetch_slot::flat);
                // Another slot must not disturb the first slot's records.
                std::vector<size_t> half(docs.begin(), docs.begin() + docs.size() / 2);
                const auto other = gathered->fetch_and_score(
                    team, half, tables, queries.data(), 32, true, io::fetch_slot::flat_alt);
                check(got.metrics.reads == 0 && got.metrics.bytes == 0, "IVF source reads nothing");
                std::vector<uint8_t> a, b;
                for (size_t i = 0; i < docs.size(); ++i) {
                    check(!std::memcmp(&got.scores[i], &want.scores[i], 4),
                          "gathered score differs");
                    const size_t bytes = gathered->record_bytes(docs[i]);
                    check(!bytes || !std::memcmp(got.records[i], want.records[i], bytes),
                          "gathered record differs");
                    const size_t sign_bytes = v.index.doc_len(docs[i]) * padded / 8;
                    a.assign(sign_bytes, 0);
                    b.assign(sign_bytes, 1);
                    if (bytes) {
                        gathered->unpack_signs(docs[i], got.records[i], a.data());
                        resident->unpack_signs(docs[i], want.records[i], b.data());
                    }
                    check(a == b, "sign bits differ");
                    if (i < half.size())
                        check(!bytes || !std::memcmp(other.records[i], want.records[i], bytes),
                              "second slot record differs");
                }
            }
        }

        // IVF relaid out (clusters permuted) and documents placed (reversed): every resulting
        // bundle carries the same lookup file.
        {
            const size_t clusters = storage::bundle(plain).partitions();
            std::vector<uint32_t> ivf_order(clusters),
                doc_order(storage::bundle(plain).documents());
            for (size_t i = 0; i < clusters; ++i)
                ivf_order[i] = uint32_t((i * 7 + 3) % clusters);
            for (size_t i = 0; i < doc_order.size(); ++i)
                doc_order[i] = uint32_t(doc_order.size() - 1 - i);
            write_vector(dir / "ivf_order.u32", ivf_order);
            write_vector(dir / "doc_order.u32", doc_order);
            const std::string relaid = (dir / "relaid").string(),
                              placed = (dir / "placed").string(),
                              aligned = (dir / "aligned").string(),
                              delta = (dir / "aligned-delta").string();
            construction::place_bundle(plain,
                                       "-",
                                       relaid,
                                       "ivf_flat_test",
                                       {"8"},
                                       "page",
                                       (dir / "ivf_order.u32").string());
            construction::place_bundle(plain,
                                       (dir / "doc_order.u32").string(),
                                       placed,
                                       "ivf_flat_test",
                                       {"8"},
                                       "packed",
                                       (dir / "ivf_order.u32").string());
            // Page-aligned IVF placement: padding before a cluster that would cross a page.
            construction::place_bundle(plain,
                                       "-",
                                       aligned,
                                       "ivf_flat_test",
                                       {"8"},
                                       "page",
                                       (dir / "ivf_order.u32").string(),
                                       "aligned");
            check(storage::bundle(aligned).tier_layout("ivf") == "leaf-ordered-aligned",
                  "IVF page-aligned");
            // ... and with delta-coded document IDs (IVF file format v4).
            construction::place_bundle(plain,
                                       "-",
                                       delta,
                                       "ivf_flat_test",
                                       {"8"},
                                       "page",
                                       (dir / "ivf_order.u32").string(),
                                       "aligned-delta");
            check(storage::bundle(delta).tier_layout("ivf") == "leaf-ordered-aligned-delta",
                  "IVF delta IDs");
            check(fs::file_size(storage::bundle(aligned).tier_file("ivf")) >=
                      fs::file_size(storage::bundle(relaid).tier_file("ivf")),
                  "page-aligned IVF pads");
            for (const auto& b : {relaid, placed, aligned, delta}) {
                check(storage::bundle(b).tier_layout("ivf").rfind("leaf-ordered", 0) == 0,
                      "IVF relaid out");
                check(slurp(storage::bundle(b).tier_file("ivf_lookup")) ==
                          slurp(storage::bundle(plain).tier_file("ivf_lookup")),
                      "placed bundle carries the lookup");
                report = construction::check_ivf_lookup(b);
                check(report.checked_documents == storage::bundle(b).documents(),
                      "relaid-out IVF gathers every record");
            }
        }

        // Refusals: another IVF's lookup, positions in other documents, a position used twice,
        // and the IVF not resident.
        {
            const view v(plain);
            const auto starts = storage::ivf_bucket_starts(*v.ivf);
            std::vector<uint32_t> positions(4000, 0);
            {
                const storage::ivf_lookup real(v.b.tier_file("ivf_lookup"), *v.ivf);
                std::copy_n(real.positions(), 4000, positions.begin());
            }
            const std::string wrong = (dir / "wrong.bin").string();
            storage::write_ivf_lookup(wrong,
                                      v.ivf->info().index_identity + 1,
                                      v.ivf->info().clusters,
                                      starts.back(),
                                      positions);
            fails([&] { storage::ivf_lookup(wrong, *v.ivf); }, "accepted another IVF's lookup");
            std::swap(positions[0], positions[3999]);  // tokens of different documents
            const std::string swapped = (dir / "swapped.bin").string();
            storage::write_ivf_lookup(swapped,
                                      v.ivf->info().index_identity,
                                      v.ivf->info().clusters,
                                      starts.back(),
                                      positions);
            auto bad = std::make_shared<const storage::ivf_lookup>(swapped, *v.ivf);
            fails([&] { v.flat()->use_ivf(v.ivf, bad); },
                  "accepted a lookup mapping tokens to other documents");
            positions[1] = positions[2];
            const std::string duplicate = (dir / "duplicate.bin").string();
            storage::write_ivf_lookup(duplicate,
                                      v.ivf->info().index_identity,
                                      v.ivf->info().clusters,
                                      starts.back(),
                                      positions);
            fails([&] { storage::ivf_lookup(duplicate, *v.ivf); },
                  "accepted a position used twice");

            const view partition(plain, storage::ivf_backend::partition);
            auto lookup = std::make_shared<const storage::ivf_lookup>(v.b.tier_file("ivf_lookup"),
                                                                      *partition.ivf);
            fails([&] { partition.flat()->use_ivf(partition.ivf, lookup); },
                  "IVF source without the IVF resident");
            search::serving_config sc;
            sc.flat_backend = "ivf";
            sc.ivf_backend = "partition";
            bool invalid = false;
            try {
                search::searcher(search::resolve_bundle(plain, 8).inputs, sc, {});
            } catch (const std::invalid_argument&) {
                invalid = true;
            }
            check(invalid, "served flat ivf with the IVF on SSD");
        }

        // Searches: flat tier ivf vs disk, synchronous and in pipeline steps.
        {
            const auto bundle = search::resolve_bundle(plain, 8);
            search::serving_config disk_cfg, ivf_cfg;
            ivf_cfg.flat_backend = "ivf";
            search::scan_requirements scan;
            const search::searcher on_disk(bundle.inputs, disk_cfg, scan),
                from_ivf(bundle.inputs, ivf_cfg, scan);
            check(from_ivf.flat()->ivf_source() && !on_disk.flat()->ivf_source(), "flat backends");
            auto options = [&](const search::searcher& s) {
                search::disk_search_options o;
                o = s.wire(o);
                o.scan_variant = search::ivf_scan_variant::cluster_compact;
                o.scan_group_batch = 4;
                return o;
            };
            const auto disk_options = options(on_disk), ivf_options = options(from_ivf);
            search_params params;
            params.nprobe = 6;
            params.k_doc = 60;
            params.shortlist = 20;
            const exec::team team(4);
            std::vector<std::vector<float>> queries;
            std::mt19937 rng(17);
            for (size_t q = 0; q < 6; ++q) {
                std::vector<float> query(32 * d);
                for (size_t t = 0; t < 32; ++t)
                    std::copy_n(data.begin() + (rng() % 4000) * d, d, query.begin() + t * d);
                queries.push_back(std::move(query));
            }
            std::vector<std::vector<size_t>> expected;
            for (const auto& query : queries) {
                expected.push_back(
                    run_search(on_disk, team, query.data(), 10, params, disk_options));
                check(expected.back().size() == 10, "search returns k ids");
                check(run_search(from_ivf, team, query.data(), 10, params, ivf_options) ==
                          expected.back(),
                      "flat ivf search ids differ (sync)");
            }
            // Pipeline steps with three queries' flat records live at once (slots 0, 1, 2): the
            // flat stages of q + 1 and q + 2 run before q's residual stage, whose reranking takes
            // the sign bits from q's records.
            std::vector<std::unique_ptr<search::disk_query>> in_flight;
            auto flat = [&](size_t q) {
                in_flight.push_back(std::make_unique<search::disk_query>(team,
                                                                         from_ivf.index(),
                                                                         from_ivf.stage1(),
                                                                         queries[q].data(),
                                                                         32,
                                                                         10,
                                                                         params,
                                                                         ivf_options,
                                                                         q));
                auto& query = *in_flight.back();
                query.route();
                query.scan();
                check(!query.submit_flat(), "IVF source queues no flat reads");
                query.finish_flat();
            };
            auto residual = [&](size_t q) {
                in_flight[q]->submit_residual();
                check(in_flight[q]->finish_residual() == expected[q],
                      "flat ivf search ids differ (pipeline steps)");
            };
            flat(0);
            flat(1);
            for (size_t q = 0; q < queries.size(); ++q) {
                if (q + 2 < queries.size())
                    flat(q + 2);
                residual(q);
            }
        }
        fs::remove_all(dir);
        mars::print_line(
            "ivf flat: build and derived lookups, byte-identical records, relaid-out IVF, searches and "
            "refusals pass");
    } catch (const std::exception& e) {
        mars::print_stderr("FAIL: {error}", "error"_a = e.what());
        return 1;
    }
}
