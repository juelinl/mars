// The public API end to end, through include/mars/ only (it links libmars, not the modules):
// builds the golden corpus with mars::build at the golden orders, opens it in the three placements
// with one lane and with two, and checks that the ids equal cpp/tests/golden/ids.tsv, that scores
// come best first, and that the errors, the index info and the memory estimate behave.
//
// Usage: api_test GOLDEN_DIR
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>
#include "golden_corpus.hpp"
#include "mars/mars.hpp"

namespace fs = std::filesystem;

namespace {
void check(bool ok, const std::string& what) {
    if (!ok)
        throw std::runtime_error(what);
}

std::map<std::string, std::string> read_tsv(const fs::path& path) {
    std::map<std::string, std::string> out;
    std::ifstream in(path);
    check(bool(in), "cannot read " + path.string());
    std::string line;
    while (std::getline(in, line)) {
        const auto tab = line.find('\t');
        if (!line.empty() && line[0] != '#' && tab != std::string::npos)
            out[line.substr(0, tab)] = line.substr(tab + 1);
    }
    return out;
}

template <typename Error, typename Body>
void expect_error(Body&& body, const std::string& what) {
    try {
        body();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("expected an error: " + what);
}

struct setting {
    const char* name;
    size_t n_probe, k_doc;
    double c_shortlist;
};
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: api_test GOLDEN_DIR\n");
        return 2;
    }
    const fs::path dir = fs::temp_directory_path() / ("mars_api_" + std::to_string(getpid()));
    try {
        size_t log_lines = 0;
        mars::set_log_sink([&](mars::log_level, std::string_view) { ++log_lines; });
        fs::create_directories(dir);
        std::vector<float> queries;
        size_t documents = 0;
        golden::write_inputs(dir, queries, documents);
        golden::write_order(dir / "doc.u32", documents, 7);
        golden::write_order(dir / "ivf.u32", golden::kLeaves, 5);
        mars::build_options build;
        build.threads = 4;
        build.config_json =
            R"({"partition": {"sample": 6000, "holdout": 300, "parents": 8, "leaves": )" +
            std::to_string(golden::kLeaves) +
            R"(, "coarse_points": 64, "backend": "fp32"}, "doc_order": ")" +
            (dir / "doc.u32").string() + R"(", "ivf_order": ")" + (dir / "ivf.u32").string() +
            R"(", "hash": true})";
        const std::string path = (dir / "index").string();
        mars::build((dir / "raw.bin").string(), (dir / "doclens.bin").string(), path, build);
        check(log_lines > 0, "the build logged nothing to the sink");
        expect_error<mars::invalid_argument_error>(
            [&] {
                mars::build(
                    (dir / "raw.bin").string(), (dir / "doclens.bin").string(), path, build);
            },
            "building over an index");

        const auto want = read_tsv(fs::path(argv[1]) / "ids.tsv");
        const setting settings[] = {{"n8-k100-c95", 8, 100, 0.95}, {"n16-k300-c99", 16, 300, 0.99}};
        const mars::placement placements[] = {
            mars::placement::all_dram(), mars::placement::hybrid(), mars::placement::all_ssd()};
        size_t compared = 0;
        for (const auto& where : placements)
            for (size_t lanes : {size_t(1), size_t(2)}) {
                const auto index =
                    mars::index::open(path, {.placement = where, .threads = 2, .lanes = lanes});
                const auto& info = index.info();
                check(info.dim == golden::kDim && info.num_documents == documents &&
                          info.num_tokens == size_t(golden::kTokens) &&
                          info.num_leaves == size_t(golden::kLeaves) && info.placement == where &&
                          info.lanes == lanes && !info.kernels.empty(),
                      "index info");
                for (const auto& st : settings) {
                    mars::search_settings search;
                    search.k = golden::kK;
                    search.n_probe = st.n_probe;
                    search.k_doc = st.k_doc;
                    search.c_shortlist = st.c_shortlist;
                    const auto results = index.search(queries.data(), golden::kQueries, search);
                    check(results.num_queries == size_t(golden::kQueries) &&
                              results.k == size_t(golden::kK) &&
                              results.ids.size() == results.scores.size(),
                          "result shape");
                    for (int q = 0; q < golden::kQueries; ++q) {
                        std::string line;
                        for (int i = 0; i < golden::kK; ++i) {
                            const size_t at = size_t(q) * golden::kK + size_t(i);
                            if (results.ids[at] < 0)
                                break;
                            line += (line.empty() ? "" : ",") + std::to_string(results.ids[at]);
                            check(i == 0 || results.scores[at] <= results.scores[at - 1],
                                  "scores best first");
                        }
                        char key[64];
                        std::snprintf(key, sizeof key, "%s/q%02d", st.name, q);
                        check(want.at(key) == line,
                              where.str() + " lanes " + std::to_string(lanes) + " " + key +
                                  ": want " + want.at(key) + ", got " + line);
                        ++compared;
                    }
                }
            }

        // Tuning: exact ground truth by brute force, then tune the hybrid for two targets.
        {
            std::ifstream raw(dir / "raw.bin", std::ios::binary);
            int32_t header[2] = {};
            raw.read(reinterpret_cast<char*>(header), sizeof header);
            std::vector<float> tokens(size_t(header[0]) * size_t(header[1]));
            raw.read(reinterpret_cast<char*>(tokens.data()), std::streamsize(tokens.size() * 4));
            std::ifstream lengths(dir / "doclens.bin", std::ios::binary);
            int32_t num_docs = 0;
            lengths.read(reinterpret_cast<char*>(&num_docs), 4);
            std::vector<int32_t> doclens(static_cast<size_t>(num_docs));
            lengths.read(reinterpret_cast<char*>(doclens.data()),
                         std::streamsize(doclens.size() * 4));
            const size_t gt_k = golden::kK;
            std::vector<int64_t> truth(size_t(golden::kQueries) * gt_k);
            for (int q = 0; q < golden::kQueries; ++q) {
                std::vector<std::pair<float, int64_t>> scored;
                size_t first = 0;
                for (int32_t d = 0; d < num_docs; ++d) {
                    float score = 0;
                    for (int t = 0; t < golden::kQueryTokens; ++t) {
                        const float* query =
                            queries.data() +
                            (size_t(q) * golden::kQueryTokens + size_t(t)) * golden::kDim;
                        float best = -1e30f;
                        for (int32_t j = 0; j < doclens[size_t(d)]; ++j) {
                            const float* token = tokens.data() + (first + size_t(j)) * golden::kDim;
                            float dot = 0;
                            for (int i = 0; i < golden::kDim; ++i)
                                dot += query[i] * token[i];
                            best = std::max(best, dot);
                        }
                        score += best;
                    }
                    scored.emplace_back(-score, d);
                    first += size_t(doclens[size_t(d)]);
                }
                std::partial_sort(scored.begin(), scored.begin() + long(gt_k), scored.end());
                for (size_t i = 0; i < gt_k; ++i)
                    truth[size_t(q) * gt_k + i] = scored[i].second;
            }
            auto tuned_index = mars::index::open(path, {.threads = 2});
            mars::tune_options tune;
            tune.k = golden::kK;
            tune.targets = {0.9, 0.8};
            tune.repeats = 1;
            const auto tuned =
                tuned_index.tune(queries.data(), golden::kQueries, truth.data(), gt_k, tune);
            check(tuned.gamma_fitted && tuned.gamma > 0 && tuned.settings.size() == 2 &&
                      tuned.settings[0].target == 0.8 && tuned.settings[1].target == 0.9,
                  "tuning result");
            check(fs::exists(fs::path(path) / "tuning.json"), "tuning.json written");
            auto recall_at = [&](const mars::index& opened, double target) {
                const auto found = opened.search(
                    queries.data(), golden::kQueries, {.k = golden::kK, .target_recall = target});
                size_t hits = 0;
                for (int q = 0; q < golden::kQueries; ++q)
                    for (size_t i = 0; i < gt_k; ++i)
                        for (size_t j = 0; j < gt_k; ++j)
                            hits += found.ids[size_t(q) * gt_k + i] == truth[size_t(q) * gt_k + j];
                return double(hits) / double(golden::kQueries * gt_k);
            };
            for (const auto& setting : tuned.settings) {
                check(setting.reachable && setting.recall >= setting.required,
                      "a reachable target");
                check(recall_at(tuned_index, setting.target) >= setting.target,
                      "recall at the tuned target");
            }
            const auto reopened = mars::index::open(path, {.threads = 2});
            check(recall_at(reopened, 0.9) >= 0.9, "a reopened index reads tuning.json");
            expect_error<mars::invalid_argument_error>(
                [&] {
                    mars::index::open(path, {.placement = mars::placement::all_ssd(), .threads = 2})
                        .search(queries.data(), 1, {.k = golden::kK, .target_recall = 0.9});
                },
                "a target tuned for another placement");
            fs::remove(fs::path(path) / "tuning.json");
        }

        // Errors.
        const auto index = mars::index::open(path, {.threads = 2});
        expect_error<mars::invalid_argument_error>(
            [&] { index.search(queries.data(), 1, {.target_recall = 0.95}); },
            "a recall target without tuning");
        expect_error<mars::invalid_argument_error>(
            [&] { index.search(queries.data(), 1, {.k = 0}); }, "k = 0");
        expect_error<mars::invalid_argument_error>(
            [&] { index.search(queries.data(), 1, {.c_shortlist = 1.5}); }, "c_shortlist 1.5");
        expect_error<mars::invalid_argument_error>([&] { mars::placement::parse("ram,disk,ssd"); },
                                                   "a bad placement");
        expect_error<mars::invalid_argument_error>(
            [&] { mars::index::open(path, {.threads = 2, .lanes = 3}); },
            "more lanes than threads");
        expect_error<mars::error>([&] { mars::index::open((dir / "missing").string()); },
                                  "a missing index");
        check(mars::placement::parse("ram,ram,ssd") == mars::placement::hybrid() &&
                  mars::placement::all_ssd().str() == "ssd,ssd,ssd",
              "placement strings");
        const auto empty = index.search(nullptr, 0);
        check(empty.num_queries == 0 && empty.ids.empty(), "an empty batch");

        // Inspection.
        const auto contents = mars::describe_index(path);
        check(contents.dim == golden::kDim && contents.num_documents == documents &&
                  contents.num_leaves == size_t(golden::kLeaves) && !contents.files.empty() &&
                  contents.tiers.size() == 5,
              "describe_index");
        for (const auto& file : contents.files)
            check(file.bytes > 0 && !file.crc32c.empty(), "file " + file.path + " has no hash");
        mars::verify_index(path, true);
        {
            // A flipped byte in the flat tier fails verification.
            const auto flat = std::find_if(
                contents.files.begin(), contents.files.end(), [](const mars::index_file& f) {
                    return f.kind == "flat";
                });
            check(flat != contents.files.end(), "a flat tier file");
            std::fstream file(fs::path(path) / flat->path,
                              std::ios::in | std::ios::out | std::ios::binary);
            file.seekg(std::streamoff(flat->bytes / 2));
            char byte = 0;
            file.read(&byte, 1);
            byte = char(byte ^ 1);
            file.seekp(std::streamoff(flat->bytes / 2));
            file.write(&byte, 1);
            file.close();
            expect_error<mars::error>([&] { mars::verify_index(path); }, "a corrupted file");
        }

        // Memory.
        const auto memory = mars::estimate_memory(path);
        const auto dram = memory.resident(mars::placement::all_dram());
        const auto hybrid = memory.resident(mars::placement::hybrid());
        const auto ssd = memory.resident(mars::placement::all_ssd());
        check(memory.ivf && memory.flat && memory.residual && memory.always, "memory parts");
        check(dram > hybrid && hybrid > ssd && ssd == memory.always, "memory by placement");

        fs::remove_all(dir);
        std::printf(
            "PASS api: %zu queries x settings x placements x lanes equal golden/ids.tsv; "
            "errors, info and memory (%s, all DRAM %.1f MiB, hybrid %.1f, all SSD %.1f)\n",
            compared,
            mars::version(),
            double(dram) / 1048576,
            double(hybrid) / 1048576,
            double(ssd) / 1048576);
        return 0;
    } catch (const std::exception& e) {
        fs::remove_all(dir);
        std::fprintf(stderr, "FAIL api: %s\n", e.what());
        return 1;
    }
}
