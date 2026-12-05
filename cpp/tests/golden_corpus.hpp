#pragma once
// The golden corpus (golden_test, api_test): kTokens tokens around kCentres centres in documents
// of 1..40 tokens, and kQueries queries of 32 tokens drawn the same way, all fixed by the seed;
// and the fixed document and IVF orders the golden index is built at.
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>

namespace golden {

inline constexpr int kDim = 128, kTokens = 6000, kCentres = 32, kLeaves = 64, kQueries = 24,
                     kQueryTokens = 32, kK = 10;

// Writes DIR/raw.bin and DIR/doclens.bin; returns the queries and the document count.
inline void write_inputs(const std::filesystem::path& dir,
                         std::vector<float>& queries,
                         size_t& documents) {
    std::mt19937_64 rng(11);
    std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<float> centre(size_t(kCentres) * kDim);
    for (auto& x : centre)
        x = normal(rng);
    auto token = [&](float* out) {
        const int c = int(rng() % kCentres);
        float norm = 0;
        for (int j = 0; j < kDim; ++j) {
            out[j] = centre[size_t(c) * kDim + j] + 0.4f * normal(rng);
            norm += out[j] * out[j];
        }
        norm = std::sqrt(norm);
        for (int j = 0; j < kDim; ++j)
            out[j] /= norm;
    };
    std::vector<int> lens;
    for (int n = 0; n < kTokens;) {
        const int len = std::min(1 + int(rng() % 40), kTokens - n);
        lens.push_back(len);
        n += len;
    }
    std::vector<float> data(size_t(kTokens) * kDim);
    for (int t = 0; t < kTokens; ++t)
        token(data.data() + size_t(t) * kDim);
    queries.resize(size_t(kQueries) * kQueryTokens * kDim);
    for (int t = 0; t < kQueries * kQueryTokens; ++t)
        token(queries.data() + size_t(t) * kDim);
    const int n = kTokens, d = kDim, docs = int(lens.size());
    documents = lens.size();
    std::ofstream raw(dir / "raw.bin", std::ios::binary);
    raw.write(reinterpret_cast<const char*>(&n), 4).write(reinterpret_cast<const char*>(&d), 4);
    raw.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size() * 4));
    std::ofstream doclens(dir / "doclens.bin", std::ios::binary);
    doclens.write(reinterpret_cast<const char*>(&docs), 4);
    doclens.write(reinterpret_cast<const char*>(lens.data()), std::streamsize(lens.size() * 4));
}

// A fixed permutation of 0 .. n - 1 (a stride walk), written as uint32.
inline void write_order(const std::filesystem::path& path, size_t n, size_t stride) {
    std::vector<uint32_t> order(n);
    for (size_t i = 0; i < n; ++i)
        order[i] = uint32_t(i * stride % n);
    std::ofstream(path, std::ios::binary)
        .write(reinterpret_cast<const char*>(order.data()), std::streamsize(n * 4));
}

}  // namespace golden
