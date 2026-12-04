// Writes the int8 IVF router tier (ivf_router_builder.hpp).
#include "search/stages/routing/ivf_router_builder.hpp"
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace mars::search {
void build_ivf_router(const std::string& path,
                      const float* points,
                      size_t n,
                      size_t dim,
                      const float* coarse,
                      size_t clusters,
                      const uint32_t* labels) {
    if (!points || !coarse || !labels || !n || !clusters || !dim)
        throw std::invalid_argument("empty IVF router input");
    if (n >= (size_t(1) << 32))
        throw std::invalid_argument("IVF router leaf ids are 32-bit");
    for (size_t i = 0; i < n; ++i)
        if (labels[i] >= clusters)
            throw std::invalid_argument("IVF router leaf parent out of range");
    // Leaf ids grouped by parent, ascending within each.
    std::vector<uint64_t> sizes(clusters, 0);
    for (size_t i = 0; i < n; ++i)
        ++sizes[labels[i]];
    std::vector<size_t> next(clusters, 0);
    for (size_t c = 1; c < clusters; ++c)
        next[c] = next[c - 1] + sizes[c - 1];
    std::vector<uint32_t> ids(n);
    for (size_t i = 0; i < n; ++i)
        ids[next[labels[i]]++] = uint32_t(i);
    std::vector<float> scale(n), norm2(n), coarse_dot(n);
    std::vector<int8_t> codes(n * dim);
#pragma omp parallel for schedule(static)
    for (size_t j = 0; j < n; ++j) {
        const size_t i = ids[j];
        const float* x = points + i * dim;
        const float* c = coarse + size_t(labels[i]) * dim;
        // The residual r = x - c: its largest |r_i|, ||r||^2 and <c, r>.
        float top = 0, nn = 0, cr = 0;
        for (size_t k = 0; k < dim; ++k) {
            const float r = x[k] - c[k];
            top = std::max(top, std::fabs(r));
            nn += r * r;
            cr += c[k] * r;
        }
        const float s = top / 127.0f;
        for (size_t k = 0; k < dim; ++k)
            codes[j * dim + k] =
                s > 0 ? int8_t(std::clamp(std::nearbyint((x[k] - c[k]) / s), -127.0f, 127.0f))
                      : int8_t(0);
        scale[j] = s;
        norm2[j] = nn;
        coarse_dot[j] = cr;
    }
    std::ofstream out(path, std::ios::binary);
    if (!out)
        throw std::runtime_error("cannot write " + path);
    auto put = [&](const void* data, size_t bytes) {
        out.write(static_cast<const char*>(data), std::streamsize(bytes));
    };
    put(kIvfRouterMagic, sizeof(kIvfRouterMagic));
    const uint64_t header[3] = {n, dim, clusters};
    put(header, sizeof(header));
    put(coarse, clusters * dim * sizeof(float));
    put(sizes.data(), clusters * sizeof(uint64_t));
    put(ids.data(), n * sizeof(uint32_t));
    put(scale.data(), n * sizeof(float));
    put(norm2.data(), n * sizeof(float));
    put(coarse_dot.data(), n * sizeof(float));
    put(codes.data(), codes.size());
    out.close();
    if (!out)
        throw std::runtime_error("cannot write " + path);
}
}  // namespace mars::search
