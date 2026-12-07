#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace mars {

// Readers for the raw input files. Each returns the payload, sets the sizes from the file's int32
// header and throws std::runtime_error on a missing, malformed or short file. Raw token embeddings are
// read by construction::raw_file (construction/raw_reader.hpp).

// Queries: query count, tokens per query and dimension, then the float32 token vectors.
std::vector<float> load_query(size_t& tokens_per_query,
                              size_t& num_queries,
                              size_t& dim,
                              std::string filename = "query_embeddings.bin");

// Document lengths: count, then one int32 token count per document.
std::vector<int> load_doclens(std::string filename = "doclens.bin");

}  // namespace mars
