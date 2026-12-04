// GEM adapter: builds and searches an upstream GEM index over our raw embedding files.
//
// Uses only upstream's public library API (gem::Index build/repair/save/load/search). What this
// file replaces is upstream's NPY corpus loader and its benchmark loop:
//   - document vectors are read straight from our emb.bin (int32 N, int32 D, float32[N x D]) and
//     doclens.bin (int32 M, int32[M]) into gem::MultiVectors, so GEM document id = our document id
//     (order in doclens) and no NPY copy of the corpus is written;
//   - queries are read from our queries.bin (int32 Q, int32 L, int32 D, float32[Q x L x D]);
//   - codes / fine centroids / graph centroids / clusters come from gem_prep.py (NPY + upstream's
//     cluster text format), parsed the same way as upstream load_corpus;
//   - search output is the common format of the artifact's search scripts ({"query": ...} rows and
//     [RUN] lines), which script/py/summarize.py scores.
//
//   gem_mvr build  EMB DOCLENS PREP GRAPH_OUT [--m 24] [--ef-construction 80] [--seed 100]
//                  [--distance-budget BYTES] [--threads T] [--load-vectors 0|1] [--limit-docs N]
//   gem_mvr search EMB DOCLENS PREP GRAPH QUERIES --plan PLAN [--k 100] [--queries N] [--first F]
//                  [--passes P] [--workers W] [--threads T]
// PLAN rows: ID NPROBE EF RERANK_K  (upstream requires ef >= rerank_k >= k).
#include <gem/index.h>
#include "cnpy.h"
#include <cblas.h>
#include <omp.h>
#include <sys/resource.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
double peak_rss_gib() {
    rusage u{};
    getrusage(RUSAGE_SELF, &u);
    return u.ru_maxrss / 1048576.0;  // KiB on Linux
}

FILE* open_or_throw(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    return f;
}
void read_exact(FILE* f, void* dst, std::size_t bytes, const std::string& path) {
    char* p = static_cast<char*>(dst);
    while (bytes) {
        const std::size_t chunk = std::min<std::size_t>(bytes, std::size_t{1} << 30);
        if (std::fread(p, 1, chunk, f) != chunk) throw std::runtime_error("short read: " + path);
        p += chunk;
        bytes -= chunk;
    }
}

// emb.bin + doclens.bin -> MultiVectors (document order preserved).
// load_values = false: lengths and dimension only (graph construction reads only the codes).
gem::MultiVectors read_documents(const std::string& emb, const std::string& doclens, bool load_values = true) {
    gem::MultiVectors docs;
    FILE* f = open_or_throw(doclens);
    std::int32_t m = 0;
    read_exact(f, &m, 4, doclens);
    std::vector<std::int32_t> lens(m);
    read_exact(f, lens.data(), 4 * std::size_t(m), doclens);
    std::fclose(f);
    docs.offsets.reserve(std::size_t(m) + 1);
    docs.offsets.push_back(0);
    for (auto l : lens) docs.offsets.push_back(docs.offsets.back() + std::uint64_t(l));
    f = open_or_throw(emb);
    std::int32_t hdr[2];
    read_exact(f, hdr, 8, emb);
    if (std::uint64_t(hdr[0]) != docs.offsets.back())
        throw std::runtime_error("data.bin rows differ from sum(doclens)");
    docs.dimension = hdr[1];
    if (load_values) {
        docs.values.resize(std::size_t(hdr[0]) * std::size_t(hdr[1]));
        read_exact(f, docs.values.data(), docs.values.size() * 4, emb);
    }
    std::fclose(f);
    return docs;
}

std::vector<float> npy_floats(const std::string& path, std::size_t dim) {
    auto a = cnpy::npy_load(path);
    if (a.fortran_order || a.dtype != "<f4" || a.shape.size() != 2 || a.shape[1] != dim)
        throw std::runtime_error("expected float32 [n, dim] NPY: " + path);
    return std::vector<float>(a.data<float>(), a.data<float>() + a.num_vals);
}

std::vector<int> npy_codes(const std::string& path) {
    auto a = cnpy::npy_load(path);
    if (a.fortran_order || a.dtype != "<i4" || a.shape.size() != 1)
        throw std::runtime_error("expected int32 1-D NPY: " + path);
    return std::vector<int>(a.data<std::int32_t>(), a.data<std::int32_t>() + a.num_vals);
}

// Same text format and parsing as upstream load_corpus: one line per graph cluster.
std::vector<std::vector<std::size_t>> read_clusters(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<std::vector<std::size_t>> clusters;
    std::string line;
    while (std::getline(in, line)) {
        clusters.emplace_back();
        std::istringstream row(line);
        std::int64_t id;
        while (row >> id) {
            if (id < 0) throw std::runtime_error("negative cluster document id");
            clusters.back().push_back(id);
        }
        if (!row.eof()) throw std::runtime_error("invalid cluster document id");
    }
    return clusters;
}

gem::EncodedCorpus read_corpus(const std::string& emb, const std::string& doclens, const std::string& prep,
                              bool load_values = true) {
    const auto t = Clock::now();
    gem::EncodedCorpus c;
    c.documents = read_documents(emb, doclens, load_values);
    c.codes = npy_codes(prep + "/codes.npy");
    c.fine_centroids = npy_floats(prep + "/fine_centroids.npy", c.documents.dimension);
    c.graph_centroids = npy_floats(prep + "/coarse_centroids.npy", c.documents.dimension);
    c.clusters = read_clusters(prep + "/coarse_cluster_info.txt");
    std::cerr << "[LOAD] documents=" << c.documents.size() << " tokens=" << c.documents.offsets.back()
              << " fine_centroids=" << c.fine_centroids.size() / c.documents.dimension
              << " graph_clusters=" << c.clusters.size() << " seconds=" << since(t) << std::endl;
    return c;
}

gem::MultiVectors read_queries(const std::string& path) {
    FILE* f = open_or_throw(path);
    std::int32_t hdr[3];
    read_exact(f, hdr, 12, path);
    gem::MultiVectors q;
    q.dimension = hdr[2];
    q.values.resize(std::size_t(hdr[0]) * hdr[1] * hdr[2]);
    read_exact(f, q.values.data(), q.values.size() * 4, path);
    std::fclose(f);
    for (std::int32_t i = 0; i <= hdr[0]; ++i) q.offsets.push_back(std::uint64_t(i) * hdr[1]);
    q.validate();
    return q;
}

struct Args {
    std::vector<std::string> pos;
    std::map<std::string, std::string> opt;
    std::size_t num(const std::string& k, std::size_t d) const {
        auto it = opt.find(k);
        return it == opt.end() ? d : std::stoull(it->second);
    }
};
Args parse(int argc, char** argv) {
    Args a;
    for (int i = 2; i < argc; ++i) {
        std::string s = argv[i];
        if (s.rfind("--", 0) == 0) {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + s);
            a.opt[s.substr(2)] = argv[++i];
        } else a.pos.push_back(s);
    }
    return a;
}

void set_threads(std::size_t t) {
    omp_set_num_threads(int(t));
    omp_set_max_active_levels(1);
    openblas_set_num_threads(int(t));
}

int build(const Args& a) {
    if (a.pos.size() != 4) throw std::runtime_error("build EMB DOCLENS PREP GRAPH_OUT");
    set_threads(a.num("threads", 1));
    const auto t = Clock::now();
    // codes-only: construction never reads the float32 vectors (search loads them); --load-vectors 1 restores
    // the previous behaviour
    auto corpus = read_corpus(a.pos[0], a.pos[1], a.pos[2], a.num("load-vectors", 0) != 0);
    if (const std::size_t limit = a.num("limit-docs", 0); limit && limit < corpus.documents.size()) {
        // Build-time scaling estimates only: keep the first `limit` documents and their
        // cluster memberships (cluster order kept, so entry points are the first kept member).
        auto& d = corpus.documents;
        d.offsets.resize(limit + 1);
        if (!d.values.empty()) {
            d.values.resize(d.offsets.back() * d.dimension);
            d.values.shrink_to_fit();
        }
        corpus.codes.resize(d.offsets.back());
        for (auto& c : corpus.clusters) {
            std::vector<std::size_t> kept;
            for (auto id : c) if (id < limit) kept.push_back(id);
            c.swap(kept);
        }
        std::size_t members = 0;
        for (auto& c : corpus.clusters) members += c.size();
        std::cerr << "[LIMIT] documents=" << limit << " tokens=" << d.offsets.back()
                  << " cluster_memberships=" << members << std::endl;
    }
    gem::BuildOptions o;
    o.m = a.num("m", o.m);
    o.ef_construction = a.num("ef-construction", o.ef_construction);
    o.seed = a.num("seed", o.seed);
    o.distance_budget_bytes = a.num("distance-budget", o.distance_budget_bytes);
    if (std::ifstream(a.pos[3])) throw std::runtime_error("output graph exists: " + a.pos[3]);
    const auto tb = Clock::now();
    auto index = gem::Index::build(std::move(corpus), o);
    const double build_s = since(tb);
    const auto tr = Clock::now();
    index.repair();
    const double repair_s = since(tr);
    index.save(a.pos[3]);
    std::cerr << "[BUILD] m=" << o.m << " ef_construction=" << o.ef_construction << " seed=" << o.seed
              << " build_s=" << build_s << " repair_s=" << repair_s << " total_s=" << since(t)
              << " peak_rss_gib=" << peak_rss_gib() << " graph=" << a.pos[3] << std::endl;
    return 0;
}

struct Setting { std::string id; gem::SearchOptions o; };

int search(const Args& a) {
    if (a.pos.size() != 5) throw std::runtime_error("search EMB DOCLENS PREP GRAPH QUERIES --plan PLAN");
    const std::size_t k = a.num("k", 100), passes = a.num("passes", 2), workers = a.num("workers", 1),
                      threads = a.num("threads", 1), first = a.num("first", 0);
    set_threads(threads);
    std::vector<Setting> plan;
    {
        std::ifstream in(a.opt.at("plan"));
        std::string id;
        std::size_t np, ef, rr;
        while (in >> id >> np >> ef >> rr) {
            Setting s{id, {}};
            s.o.nprobe = np; s.o.ef = ef; s.o.rerank_k = rr; s.o.k = k;
            plan.push_back(s);
        }
        if (plan.empty()) throw std::runtime_error("empty plan");
    }
    const auto t = Clock::now();
    auto index = gem::Index::load(a.pos[3], read_corpus(a.pos[0], a.pos[1], a.pos[2]));
    const double load_s = since(t);
    const auto queries = read_queries(a.pos[4]);
    const std::size_t nq = std::min(a.num("queries", queries.size()), queries.size() - first);
    std::cerr << "[LOAD] index_load_s=" << load_s << " peak_rss_gib=" << peak_rss_gib() << std::endl;
    std::cout << "{\"config\": {\"engine\": \"gem\", \"upstream\": \"sigmod26gem/sigmod26gem@ee69e35\", \"workers\": "
              << workers << ", \"threads\": " << threads << ", \"k\": " << k << ", \"queries\": " << nq
              << ", \"first\": " << first << ", \"passes\": " << passes << ", \"load_s\": " << load_s << "}}\n";
    std::vector<gem::QueryWorkspace> ws(workers);
    std::vector<std::vector<gem::Result>> results(nq);
    std::vector<double> ms(nq);
    for (const auto& s : plan) {
        for (std::size_t p = 0; p < passes; ++p) {
            std::atomic<std::size_t> next{0};
            std::atomic<bool> failed{false};
            std::string error;
            std::vector<std::thread> pool;
            const auto start = Clock::now();
            for (std::size_t w = 0; w < workers; ++w)
                pool.emplace_back([&, w] {
                    try {
                        for (std::size_t i; (i = next.fetch_add(1)) < nq && !failed;) {
                            const auto b = Clock::now();
                            index.search(queries.at(first + i), s.o, ws[w], results[i]);
                            ms[i] = std::chrono::duration<double, std::milli>(Clock::now() - b).count();
                        }
                    } catch (const std::exception& e) {
                        if (!failed.exchange(true)) error = e.what();
                    }
                });
            for (auto& th : pool) th.join();
            if (failed) throw std::runtime_error(error);
            const double wall = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            std::ostringstream out;
            out << std::setprecision(6);
            for (std::size_t i = 0; i < nq; ++i) {
                out << "{\"query\": " << first + i << ", \"config\": \"" << s.id << "\", \"pass\": " << p
                    << ", \"ids\": [";
                for (std::size_t r = 0; r < results[i].size(); ++r) out << (r ? ", " : "") << results[i][r].id;
                out << "], \"ms\": " << ms[i] << ", \"stages\": {}}\n";
            }
            out << std::fixed << std::setprecision(1) << "[RUN] mode=gem config=" << s.id << " pass=" << p
                << " queries=" << nq << " wall_ms=" << wall << std::setprecision(2) << " qps=" << 1e3 * nq / wall << "\n";
            std::cout << out.str() << std::flush;
        }
    }
    std::cerr << "[DONE] peak_rss_gib=" << peak_rss_gib() << std::endl;
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) throw std::runtime_error("usage: gem_mvr build|search ...");
        const std::string cmd = argv[1];
        const auto a = parse(argc, argv);
        if (cmd == "build") return build(a);
        if (cmd == "search") return search(a);
        throw std::runtime_error("unknown command " + cmd);
    } catch (const std::exception& e) {
        std::cerr << "gem_mvr: " << e.what() << std::endl;
        return 1;
    }
}
