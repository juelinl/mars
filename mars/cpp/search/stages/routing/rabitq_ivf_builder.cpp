// Writes and partly reads the RaBitQ IVF router file (rabitq_ivf_builder.hpp).
#include "search/stages/routing/rabitq_ivf_builder.hpp"
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>
#include "core/rabitq/data_layout.hpp"
#include "core/rabitq/rabitq.hpp"

namespace mars::search {
namespace {
// One 32-point FastScan batch. A zero residual gets zero factors, as in the RaBitQ library.
void one_bit_batch(
    const float* rows, const float* centroid, size_t count, size_t dim, char* batch_data) {
    using namespace mars::rabitq;
    BatchDataMap<float> batch(batch_data, dim);
    std::vector<uint8_t> compact(count * dim / 8);
    std::vector<int> bits(dim);
    for (size_t i = 0; i < count; ++i) {
        const float* row = rows + i * dim;
        float residual = 0;
        for (size_t k = 0; k < dim; ++k)
            residual += (row[k] - centroid[k]) * (row[k] - centroid[k]);
        quant::rabitq_impl::one_bit::one_bit_code_with_factor(row,
                                                              centroid,
                                                              dim,
                                                              bits.data(),
                                                              batch.f_add()[i],
                                                              batch.f_rescale()[i],
                                                              batch.f_error()[i],
                                                              METRIC_L2);
        if (residual == 0)
            batch.f_add()[i] = batch.f_rescale()[i] = batch.f_error()[i] = 0;
        pack_binary(bits.data(), compact.data() + i * dim / 8, dim);
    }
    fastscan::pack_codes(dim, compact.data(), count, batch.bin_code());
}
}  // namespace

void build_rabitq_ivf(const std::string& path,
                      const float* points,
                      size_t n,
                      size_t dim,
                      const float* coarse,
                      size_t clusters,
                      const uint32_t* labels,
                      size_t ex_bits) {
    using namespace mars::rabitq;
    constexpr size_t batch = fastscan::kBatchSize;
    if (!points || !coarse || !labels || !n || !clusters)
        throw std::invalid_argument("empty RaBitQ IVF input");
    if (!dim || dim % 64)
        throw std::invalid_argument("RaBitQ IVF dimension must be a multiple of 64");
    if (!ex_bits || ex_bits > 8)
        throw std::invalid_argument("RaBitQ IVF extra bits must be 1..8");
    if (n >= (size_t(1) << 31))
        throw std::invalid_argument("RaBitQ IVF point ids are 32-bit");

    // Point ids per cluster, ascending.
    std::vector<std::vector<uint32_t>> lists(clusters);
    for (size_t i = 0; i < n; ++i) {
        if (labels[i] >= clusters)
            throw std::invalid_argument("RaBitQ IVF label out of range");
        lists[labels[i]].push_back(uint32_t(i));
    }
    const size_t block_bytes = BatchDataMap<float>::data_bytes(dim);
    const size_t ex_bytes = ExDataMap<float>::data_bytes(dim, ex_bits);
    std::vector<size_t> first_block(clusters + 1, 0), first_point(clusters + 1, 0);
    for (size_t c = 0; c < clusters; ++c) {
        first_block[c + 1] = first_block[c] + (lists[c].size() + batch - 1) / batch;
        first_point[c + 1] = first_point[c] + lists[c].size();
    }
    std::vector<char> blocks(first_block[clusters] * block_bytes, 0), ex(n * ex_bytes, 0);
    std::vector<uint32_t> ids(n);

    // The identity rotation leaves points and centroids unchanged, so each cluster is quantized
    // straight from its gathered rows.
#pragma omp parallel
    {
        std::vector<float> rows;
#pragma omp for schedule(dynamic)
        for (size_t c = 0; c < clusters; ++c) {
            const auto& list = lists[c];
            rows.resize(list.size() * dim);
            for (size_t i = 0; i < list.size(); ++i) {
                std::copy(points + size_t(list[i]) * dim,
                          points + (size_t(list[i]) + 1) * dim,
                          rows.begin() + i * dim);
                ids[first_point[c] + i] = list[i];
            }
            char* batch_data = blocks.data() + first_block[c] * block_bytes;
            char* ex_data = ex.data() + first_point[c] * ex_bytes;
            for (size_t i = 0; i < list.size(); i += batch) {
                const size_t count = std::min(batch, list.size() - i);
                one_bit_batch(rows.data() + i * dim, coarse + c * dim, count, dim, batch_data);
                for (size_t j = 0; j < count; ++j)
                    quant::quantize_compact_ex_bits(rows.data() + (i + j) * dim,
                                                    coarse + c * dim,
                                                    dim,
                                                    ex_bits,
                                                    ex_data + j * ex_bytes,
                                                    METRIC_L2,
                                                    quant::RabitqConfig());
                batch_data += block_bytes;
                ex_data += ex_bytes * count;
            }
        }
    }

    std::ofstream out(path, std::ios::binary);
    if (!out)
        throw std::runtime_error("cannot write " + path);
    auto put = [&](const void* data, size_t bytes) {
        out.write(static_cast<const char*>(data), std::streamsize(bytes));
    };
    put(kRouterMagic, sizeof(kRouterMagic));
    const uint64_t header[4] = {n, dim, clusters, ex_bits};
    put(header, sizeof(header));
    const uint8_t rotator_type = 0, metric = 0;  // the library's MatrixRotator, METRIC_L2
    put(&rotator_type, 1);
    put(&metric, 1);
    std::vector<uint64_t> sizes(clusters);
    for (size_t c = 0; c < clusters; ++c)
        sizes[c] = lists[c].size();
    put(sizes.data(), sizes.size() * sizeof(uint64_t));
    std::vector<float> identity(dim * dim, 0.f);
    for (size_t i = 0; i < dim; ++i)
        identity[i * dim + i] = 1.f;
    put(identity.data(), identity.size() * sizeof(float));
    put(coarse, clusters * dim * sizeof(float));
    put(blocks.data(), blocks.size());
    put(ex.data(), ex.size());
    put(ids.data(), ids.size() * sizeof(uint32_t));
    out.close();
    if (!out)
        throw std::runtime_error("cannot write " + path);
}

rabitq_router_buckets read_rabitq_router_buckets(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("cannot open RaBitQ IVF index " + path);
    in.seekg(0, std::ios::end);
    const size_t file_bytes = size_t(in.tellg());
    in.seekg(0);
    auto read = [&](void* out, size_t bytes) {
        in.read(static_cast<char*>(out), std::streamsize(bytes));
        if (!in)
            throw std::runtime_error("truncated RaBitQ IVF index " + path);
    };
    char magic[sizeof(kRouterMagic)];
    read(magic, sizeof(magic));
    if (std::memcmp(magic, kRouterMagic, sizeof(magic)))
        throw std::invalid_argument("not a Mars router file: " + path);
    uint64_t header[4];
    read(header, sizeof(header));
    rabitq_router_buckets r;
    r.points = header[0];
    r.dim = header[1];
    r.clusters = header[2];
    const size_t ex_bits = header[3];
    if (!r.points || r.points >= (size_t(1) << 31) || !r.dim || r.dim % 64 || !r.clusters ||
        !ex_bits || ex_bits > 8)
        throw std::invalid_argument("invalid RaBitQ IVF header: " + path);
    in.seekg(2, std::ios::cur);  // rotator and metric types
    r.sizes.resize(r.clusters);
    read(r.sizes.data(), r.clusters * 8);
    size_t blocks = 0, total = 0;
    for (auto s : r.sizes) {
        if (s > r.points - total)
            throw std::runtime_error("invalid RaBitQ IVF cluster sizes: " + path);
        total += s;
        blocks += (s + 31) / 32;
    }
    const size_t block_bytes = r.dim * 32 / 8 + 3 * 32 * sizeof(float),
                 ex_bytes = r.dim * ex_bits / 8 + 8;
    const size_t rotation = r.dim * r.dim * 4, body = blocks * block_bytes + r.points * ex_bytes;
    if (total != r.points || file_bytes != sizeof(kRouterMagic) + 4 * 8 + 2 + r.clusters * 8 +
                                               rotation + r.clusters * r.dim * 4 + body +
                                               r.points * 4)
        throw std::runtime_error("RaBitQ IVF index size does not match its header: " + path);
    in.seekg(std::streamoff(rotation), std::ios::cur);
    r.centroids.resize(r.clusters * r.dim);
    read(r.centroids.data(), r.centroids.size() * 4);
    in.seekg(std::streamoff(body), std::ios::cur);
    r.ids.resize(r.points);
    read(r.ids.data(), r.points * 4);
    return r;
}
}  // namespace mars::search
