// Searching an index with the public C++ API: open it in a placement, search a batch of queries
// at a recall target (or at given knobs), and print each query's best documents.
//
//   example_search INDEX QUERIES [TARGET]
//
// QUERIES is a query file: three int32 (queries, tokens per query = 32, dimension), then the
// queries' token embeddings as float32. With TARGET (e.g. 0.95) the search uses the setting
// mars_tune found for it; without, the default knobs.
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <mars/mars.hpp>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: example_search INDEX QUERIES [TARGET]\n");
        return 2;
    }
    try {
        // Print what the library logs (what it loads into DRAM) on stderr.
        mars::set_log_sink([](mars::log_level, std::string_view line) {
            std::fprintf(stderr, "%.*s\n", int(line.size()), line.data());
        });

        // Open the index: the hybrid placement (filtering parts in DRAM, residuals on SSD), every
        // CPU, eight queries at a time.
        mars::open_options options;
        options.placement = mars::placement::hybrid();
        options.lanes = 8;
        const mars::index index = mars::index::open(argv[1], options);
        const mars::index_info& info = index.info();
        std::printf("index %s: %zu documents, dimension %zu, kernels %s\n",
                    info.id.c_str(),
                    info.num_documents,
                    info.dim,
                    info.kernels.c_str());

        // Read the queries.
        std::ifstream in(argv[2], std::ios::binary);
        int32_t header[3] = {};
        if (!in.read(reinterpret_cast<char*>(header), sizeof header))
            throw std::runtime_error(std::string("cannot read ") + argv[2]);
        const size_t num_queries = size_t(header[0]);
        const size_t query_tokens = size_t(header[1]);
        if ((query_tokens != 16 && query_tokens != 32 && query_tokens != 64) ||
            size_t(header[2]) != info.dim)
            throw std::runtime_error(
                "the queries must have 16, 32 or 64 tokens of the index's dimension");
        std::vector<float> queries(num_queries * query_tokens * info.dim);
        if (!in.read(reinterpret_cast<char*>(queries.data()),
                     std::streamsize(queries.size() * sizeof(float))))
            throw std::runtime_error(std::string("cannot read the queries in ") + argv[2]);

        // Search: the top 10 documents of every query.
        mars::search_settings settings;
        settings.k = 10;
        settings.query_tokens = query_tokens;
        if (argc > 3)
            settings.target_recall = std::stod(argv[3]);
        const mars::search_results results = index.search(queries.data(), num_queries, settings);
        std::printf("%zu queries in %.1f ms (%.1f queries per second)\n",
                    num_queries,
                    results.wall_ms,
                    1000.0 * double(num_queries) / results.wall_ms);
        for (size_t q = 0; q < num_queries && q < 3; ++q) {
            std::printf("query %zu:", q);
            for (size_t i = 0; i < results.k; ++i)
                std::printf(" %lld (%.2f)",
                            static_cast<long long>(results.ids[q * results.k + i]),
                            results.scores[q * results.k + i]);
            std::printf("\n");
        }
        return 0;
    } catch (const mars::error& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
