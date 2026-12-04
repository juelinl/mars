// The RaBitQ IVF router (rabitq_ivf.hpp): loading the router file and routing a query's tokens.
#include "search/stages/routing/rabitq_ivf.hpp"
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include "core/rabitq/space.hpp"
#include "kernels/fastscan/fastscan_avx512.hpp"
#include "kernels/fastscan/fastscan_bits1_avx512.hpp"
#include "kernels/fastscan/fastscan_bits4_avx512.hpp"
#include "search/stages/routing/rabitq_ivf_builder.hpp"

namespace mars::search {
namespace {
using clock_type = std::chrono::steady_clock;

double since(clock_type::time_point t) {
    return std::chrono::duration<double, std::milli>(clock_type::now() - t).count();
}

// The 4-bit extra-code inner product (the RaBitQ library's ip16_fxu4_avx512): 8 bytes per 16
// dimensions; the low nibbles are dimensions 0-7, the high nibbles 8-15.
float ip_ex4(const float* query, const uint8_t* code, size_t dim) {
    __m512 sum0 = _mm512_setzero_ps(), sum1 = sum0, sum2 = sum0, sum3 = sum0;
    auto unpack = [&](size_t k) {
        const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code + k / 2));
        const __m128i lo = _mm_and_si128(bytes, _mm_set1_epi8(15));
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), _mm_set1_epi8(15));
        return _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi64(lo, hi)));
    };
    size_t i = 0;
    for (; i + 64 <= dim; i += 64) {
        sum0 = _mm512_fmadd_ps(unpack(i), _mm512_loadu_ps(query + i), sum0);
        sum1 = _mm512_fmadd_ps(unpack(i + 16), _mm512_loadu_ps(query + i + 16), sum1);
        sum2 = _mm512_fmadd_ps(unpack(i + 32), _mm512_loadu_ps(query + i + 32), sum2);
        sum3 = _mm512_fmadd_ps(unpack(i + 48), _mm512_loadu_ps(query + i + 48), sum3);
    }
    for (; i < dim; i += 16)
        sum0 = _mm512_fmadd_ps(unpack(i), _mm512_loadu_ps(query + i), sum0);
    return _mm512_reduce_add_ps(
        _mm512_add_ps(_mm512_add_ps(sum0, sum1), _mm512_add_ps(sum2, sum3)));
}

// The RaBitQ library's buffer::SearchBuffer: ascending distances, capacity k. A new distance equal
// to existing ones goes before them; when full, one above the k-th is rejected.
class top_k {
    struct entry {
        uint32_t id;
        float distance;
    };

    std::vector<entry> data_;
    size_t size_ = 0, capacity_;

public:
    explicit top_k(size_t k) : data_(k + 1), capacity_(k) {}

    float top_dist() const {
        return size_ == capacity_ ? data_[size_ - 1].distance : std::numeric_limits<float>::max();
    }

    void insert(uint32_t id, float distance) {
        if (distance > top_dist())
            return;
        size_t lo = 0, len = size_;
        while (len > 1) {
            const size_t half = len >> 1;
            len -= half;
            lo += size_t(data_[lo + half - 1].distance < distance) * half;
        }
        if (lo < size_ && data_[lo].distance < distance)
            ++lo;
        std::memmove(&data_[lo + 1], &data_[lo], (size_ - lo) * sizeof(entry));
        data_[lo] = {id, distance};
        size_ += size_t(size_ < capacity_);
    }

    size_t size() const { return size_; }

    uint32_t id(size_t i) const { return data_[i].id; }
};

// Point p's (0..31) 1-bit code, dim / 8 bytes with bit k of byte i for dimension 8i + k, from a
// packed FastScan block (rabitq::fastscan::pack_codes). The block has 32 bytes per 8-dimension
// column: byte j < 16 holds the column's low nibble of points kPerm0[j] (low half) and
// kPerm0[j] + 16 (high half), and byte 16 + j the high nibble.
void unpack_code(const uint8_t* codes, size_t p, size_t dim, uint8_t* out) {
    static constexpr std::array<uint8_t, 16> slot = [] {
        std::array<uint8_t, 16> s{};
        for (size_t j = 0; j < 16; ++j)
            s[rabitq::fastscan::kPerm0[j]] = uint8_t(j);
        return s;
    }();
    const size_t j = slot[p & 15];
    const int shift = p >= 16 ? 4 : 0;
    for (size_t c = 0; c < dim / 8; ++c)
        out[c] = uint8_t(((codes[c * 32 + j] >> shift) & 15) |
                         (((codes[c * 32 + 16 + j] >> shift) & 15) << 4));
}

// The exact 1-bit inner product sum_{code bit d set} query[d] of an unpacked code (dim % 16 == 0).
// The code's bits are the load masks: per 16 dimensions, its two bytes read little-endian give a
// 16-bit mask whose bit k is dimension d + k, and maskz_loadu loads query[d + k] into lane k where
// the bit is set, 0 elsewhere. The 16 lane sums are added up once at the end.
float code_ip1(const uint8_t* code, const float* query, size_t dim) {
    __m512 sum = _mm512_setzero_ps();
    for (size_t d = 0; d < dim; d += 16) {
        uint16_t mask;
        std::memcpy(&mask, code + d / 8, 2);
        sum = _mm512_add_ps(sum, _mm512_maskz_loadu_ps(__mmask16(mask), query + d));
    }
    return _mm512_reduce_add_ps(sum);
}

using coarse_candidate = ivf_coarse::pick;

template <class T>
void read(std::ifstream& in, T* out, size_t count) {
    in.read(reinterpret_cast<char*>(out), std::streamsize(count * sizeof(T)));
    if (!in)
        throw std::runtime_error("truncated RaBitQ IVF index");
}
}  // namespace

rabitq_ivf::rabitq_ivf(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("cannot open RaBitQ IVF index " + path);
    in.seekg(0, std::ios::end);
    const size_t file_bytes = size_t(in.tellg());
    in.seekg(0);
    char magic[sizeof(kRouterMagic)];
    read(in, magic, sizeof(magic));
    if (std::memcmp(magic, kRouterMagic, sizeof(magic)))
        throw std::invalid_argument(
            "not a Mars router file (RaBitQ-Library files use another code layout): " + path);
    uint64_t header[4];
    read(in, header, 4);
    points_ = header[0];
    dim_ = header[1];
    clusters_ = header[2];
    ex_bits_ = header[3];
    uint8_t rotator_type, metric;
    read(in, &rotator_type, 1);
    read(in, &metric, 1);
    // Supported: what the shared router uses (the library's MatrixRotator = 0, METRIC_L2 = 0).
    if (!points_ || points_ >= (size_t(1) << 31) || !dim_ || dim_ % 64 || metric != 0 ||
        rotator_type != 0)
        throw std::invalid_argument(
            "RaBitQ IVF router needs an L2 index with a matrix rotator and dimension % 64 == 0");
    if (ex_bits_ != 4 && ex_bits_ != 8)
        throw std::invalid_argument("RaBitQ IVF router supports 1 + 4-bit and 1 + 8-bit indexes");
    // The library's kernels: ip16_fxu4 (ip_ex4 above) and ip_fxi.
    ip_ex_ = ex_bits_ == 4 ? ip_ex4 : rabitq::select_excode_ipfunc(ex_bits_);
    if (!clusters_ || clusters_ >= 20000)
        throw std::invalid_argument(
            "RaBitQ IVF router needs a flat coarse initializer (< 20000 clusters)");
    block_bytes_ = dim_ * 32 / 8 + 3 * 32 * sizeof(float);
    ex_bytes_ = dim_ * ex_bits_ / 8 + 2 * sizeof(float);
    sizes_.resize(clusters_);
    read(in, sizes_.data(), clusters_);
    first_block_.resize(clusters_ + 1);
    first_point_.resize(clusters_ + 1);
    first_block_[0] = first_point_[0] = 0;
    for (size_t c = 0; c < clusters_; ++c) {
        if (sizes_[c] > points_ - first_point_[c])
            throw std::runtime_error("invalid RaBitQ IVF cluster sizes");
        first_point_[c + 1] = first_point_[c] + sizes_[c];
        first_block_[c + 1] = first_block_[c] + (sizes_[c] + 31) / 32;
    }
    if (first_point_[clusters_] != points_)
        throw std::runtime_error("invalid RaBitQ IVF cluster sizes");
    const size_t expected = sizeof(kRouterMagic) + 4 * 8 + 2 + clusters_ * 8 + dim_ * dim_ * 4 +
                            clusters_ * dim_ * 4 + first_block_[clusters_] * block_bytes_ +
                            points_ * ex_bytes_ + points_ * 4;
    if (file_bytes != expected)
        throw std::runtime_error("RaBitQ IVF index size does not match its header");
    // The shared router routes in the index's rotated basis: its rotator must be the identity.
    std::vector<float> rotation(dim_ * dim_);
    read(in, rotation.data(), rotation.size());
    for (size_t i = 0; i < dim_; ++i)
        for (size_t j = 0; j < dim_; ++j)
            if (rotation[i * dim_ + j] != float(i == j))
                throw std::invalid_argument(
                    "RaBitQ IVF router needs an identity-rotation (shared) index");
    std::vector<float> centroids(clusters_ * dim_);
    read(in, centroids.data(), centroids.size());
    blocks_.resize(first_block_[clusters_] * block_bytes_);
    read(in, blocks_.data(), blocks_.size());
    ex_.resize(points_ * ex_bytes_);
    read(in, ex_.data(), ex_.size());
    ids_.resize(points_);
    read(in, ids_.data(), points_);
    for (uint32_t id : ids_)
        if (id >= points_)
            throw std::runtime_error("invalid point id in RaBitQ IVF index");
    coarse_ = ivf_coarse(std::move(centroids), clusters_, dim_);
}

void rabitq_ivf::set_scan_query(size_t bits, float slack) {
    if (bits != 16 && bits != 4 && bits != 1)
        throw std::invalid_argument("router scan query bits must be 16, 4 or 1");
    if (bits != 16 && (dim_ > 252 || !(slack >= 0)))
        throw std::invalid_argument("router 1- and 4-bit scans: dim <= 252, slack >= 0");
    scan_bits_ = bits;
    slack_ = slack;
    // Refinement reads each candidate's code unpacked (dim / 8 bytes per point).
    if (bits != 16 && codes_.empty()) {
        const size_t bytes = dim_ / 8;
        codes_.resize(points_ * bytes);
        for (size_t c = 0; c < clusters_; ++c)
            for (size_t i = 0; i < sizes_[c]; ++i)
                unpack_code(blocks_.data() + (first_block_[c] + i / 32) * block_bytes_,
                            i % 32,
                            dim_,
                            codes_.data() + (first_point_[c] + i) * bytes);
    }
}

namespace {
// A team's routing scratch, kept across queries.
struct route_scratch {
    std::vector<float> lower, ip;
};

// Query tokens routed together (rabitq_ivf::search): the candidate scratch holds one group's
// candidates.
constexpr size_t route_token_group = 8;

// Grows a scratch vector to exactly n elements, without doubling; it keeps its largest size across
// queries.
void resize_exact(std::vector<float>& v, size_t n) {
    if (n > v.capacity()) {
        std::vector<float>().swap(v);
        v.reserve(n);
    }
    v.resize(n);
}
}  // namespace

void rabitq_ivf::search(const exec::team& team,
                        const float* rotated,
                        const kernels::query_lut_context& luts,
                        size_t nq,
                        size_t k,
                        size_t probes,
                        std::vector<std::vector<size_t>>& routes,
                        profile* out) const {
    if (!nq || nq > 32 || !k || k > points_ || !probes || luts.tables().size() < nq)
        throw std::invalid_argument("invalid RaBitQ routing request");
    probes = std::min(probes, clusters_);
    const size_t dim = dim_;
    profile p;
    const auto start = clock_type::now();

    // Per-token constants, as in the library's SplitBatchQuery: the query's sum and the 1-bit and
    // extra-bit centering terms.
    struct token {
        float delta, sum_vl, k1, kb;
        const uint8_t* lut;
    };

    std::vector<token> query(nq);
    const float c1 = -0.5f, cb = -float((1 << (ex_bits_ + 1)) - 1) / 2.f;
    for (size_t q = 0; q < nq; ++q) {
        const float sum = std::accumulate(rotated + q * dim, rotated + (q + 1) * dim, 0.0f);
        const auto& lut = *luts.tables()[q];
        query[q] = {lut.delta(), lut.sum_vl(), sum * c1, sum * cb, lut.lut()};
    }
    // Narrow scan queries, per token: the byte tables; the scale that turns a table sum into
    // sum_d s_d q'_d / 2, with s = +-1 per code bit and q' the narrowed query (1-bit alpha sign(q)
    // with alpha the mean magnitude, or 4-bit RaBitQ levels); the sum's offset; and the bound
    // widening slack x ||q - q'|| / 2, which is multiplied by each leaf's |rescale|.
    const bool signs = scan_bits_ != 16, four = scan_bits_ == 4;
    std::vector<std::vector<uint8_t>> sign_tables(signs ? nq : 0);
    std::vector<float> alpha(nq, 0), offset(nq, 0), widen(nq, 0);
    for (size_t q = 0; signs && q < nq; ++q) {
        const float* row = rotated + q * dim;
        float e2 = 0;
        if (four) {  // (sum - 7 dim) x delta / 2 (fastscan_bits4_avx512.hpp)
            auto t = kernels::make_bits4_tables(row, dim);
            sign_tables[q] = std::move(t.table);
            alpha[q] = t.score_scale;
            offset[q] = 7.0f * float(dim);
            float top = 0;
            for (size_t d = 0; d < dim; ++d)
                top = std::max(top, std::fabs(row[d]));
            const float delta = top / 7.0f;
            for (size_t d = 0; d < dim && top > 0; ++d) {
                const float e =
                    row[d] - delta * std::clamp(std::nearbyint(row[d] / delta), -7.0f, 7.0f);
                e2 += e * e;
            }
        } else {  // (matches - dim / 2) x alpha
            sign_tables[q] = kernels::bits1_tables(row, dim);
            float l1 = 0;
            for (size_t d = 0; d < dim; ++d)
                l1 += std::fabs(row[d]);
            alpha[q] = l1 / float(dim);
            offset[q] = float(dim) / 2;
            for (size_t d = 0; d < dim; ++d)
                e2 += (std::fabs(row[d]) - alpha[q]) * (std::fabs(row[d]) - alpha[q]);
        }
        widen[q] = slack_ * std::sqrt(e2) / 2;
    }
    // 1. Coarse: GEMM scores choose the buckets and their order; the
    //    estimator uses the exact centroid distance.
    const auto coarse_start = clock_type::now();
    auto& scratch = team.shared<route_scratch>();
    auto &lower_scratch = scratch.lower, &ip_scratch = scratch.ip;
    std::vector<coarse_candidate> coarse;  // exact centroid distances
    coarse_.select(team, rotated, nq, probes, ivf_coarse::distance::l2, coarse, p);
    p.coarse_ms = since(coarse_start);
    {  // profile: the distinct buckets and leaves over the query's tokens (cheap)
        std::vector<uint32_t> ids(coarse.size());
        for (size_t i = 0; i < coarse.size(); ++i)
            ids[i] = coarse[i].id;
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        p.distinct_buckets = ids.size();
        for (uint32_t c : ids)
            p.distinct_leaves += sizes_[c];
    }
    // Tokens are scanned and selected in groups (route_token_group). Each token's routes depend
    // only on its own candidates, so the routes are the same for any grouping, and the
    // per-candidate bounds and inner products are held for one group at a time.
    routes.assign(nq, {});
    std::vector<size_t> refined(nq, 0);
    p.prepare_ms = since(start);  // plus each group's preparation below
    const size_t group_tokens = std::max(route_token_group, team.size());
    for (size_t q0 = 0; q0 < nq; q0 += group_tokens) {
        const size_t q1 = std::min(nq, q0 + group_tokens);
        const auto group_start = clock_type::now();

        // Visits in (token, rank) order, each with its own 32-aligned score
        // range; grouped by bucket (stable) so each bucket's codes are read once.
        struct visit {
            size_t token, cid, offset;
            float norm;
        };

        std::vector<visit> ordered;
        ordered.reserve((q1 - q0) * probes);
        size_t count = 0;
        for (size_t q = q0; q < q1; ++q)
            for (size_t r = 0; r < probes; ++r) {
                const auto& c = coarse[q * probes + r];
                ordered.push_back({q, c.id, count, c.distance});
                count += (sizes_[c.id] + 31) / 32 * 32;
                p.candidates += sizes_[c.id];
            }
        resize_exact(lower_scratch, count);
        if (!signs)
            resize_exact(ip_scratch, count);  // the 1-bit scan keeps no inner products
        std::vector<size_t> offsets(clusters_ + 1, 0);
        for (const auto& v : ordered)
            ++offsets[v.cid + 1];
        std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
        std::vector<visit> grouped(ordered.size());
        for (const auto& v : ordered)
            grouped[offsets[v.cid]++] = v;

        struct group {
            size_t begin, end, cid;
        };

        std::vector<group> groups;
        for (size_t b = 0; b < grouped.size();) {
            size_t e = b + 1;
            while (e < grouped.size() && grouped[e].cid == grouped[b].cid)
                ++e;
            groups.push_back({b, e, grouped[b].cid});
            b = e;
        }
        p.prepare_ms += since(group_start);
        // 2. Scan: lower bound and 1-bit inner product for every candidate.
        const auto scan_start = clock_type::now();
        float* lower = lower_scratch.data();
        float* ips = ip_scratch.data();
        team.for_each(
            groups.size(),
            [&](size_t gi, size_t) {
                const auto& g = groups[gi];
                const size_t blocks = (sizes_[g.cid] + 31) / 32;
                if (signs) {  // up to four of the bucket's visiting tokens per code load
                    for (size_t b = 0; b < blocks; ++b) {
                        const uint8_t* data =
                            blocks_.data() + (first_block_[g.cid] + b) * block_bytes_;
                        float add[32], scale[32], error[32];
                        std::memcpy(add, data + dim * 4, sizeof(add));
                        std::memcpy(scale, data + dim * 4 + 128, sizeof(scale));
                        std::memcpy(error, data + dim * 4 + 256, sizeof(error));
                        for (size_t t0 = g.begin; t0 < g.end; t0 += 4) {
                            const size_t batch = std::min<size_t>(4, g.end - t0);
                            const uint8_t* tables[4];
                            for (size_t i = 0; i < batch; ++i)
                                tables[i] = sign_tables[grouped[t0 + i].token].data();
                            alignas(64) int32_t matches[4 * 32];
                            if (four) {
                                switch (batch) {
                                    case 4:
                                        kernels::accumulate_bits4<4>(data, tables, matches, dim);
                                        break;
                                    case 3:
                                        kernels::accumulate_bits4<3>(data, tables, matches, dim);
                                        break;
                                    case 2:
                                        kernels::accumulate_bits4<2>(data, tables, matches, dim);
                                        break;
                                    default:
                                        kernels::accumulate_bits4<1>(data, tables, matches, dim);
                                }
                            } else {
                                switch (batch) {
                                    case 4:
                                        kernels::accumulate_bits1<4>(data, tables, matches, dim);
                                        break;
                                    case 3:
                                        kernels::accumulate_bits1<3>(data, tables, matches, dim);
                                        break;
                                    case 2:
                                        kernels::accumulate_bits1<2>(data, tables, matches, dim);
                                        break;
                                    default:
                                        kernels::accumulate_bits1<1>(data, tables, matches, dim);
                                }
                            }
                            for (size_t i = 0; i < batch; ++i) {
                                const auto& v = grouped[t0 + i];
                                // sum_d s_d q_d / 2 (= ip + k1) ~ alpha (table sum - offset),
                                // with s = +-1 per code bit.
                                const float a = alpha[v.token], half = offset[v.token],
                                            wide = widen[v.token];
                                const float norm = v.norm, gadd = norm * norm;
                                const int32_t* m = matches + i * 32;
                                float* __restrict low_out = lower + v.offset + b * 32;
                                for (size_t j = 0; j < 32; ++j) {
                                    const float estimate =
                                        add[j] + gadd + scale[j] * (a * (float(m[j]) - half));
                                    low_out[j] =
                                        estimate - error[j] * norm - std::fabs(scale[j]) * wide;
                                }
                            }
                        }
                    }
                    return;
                }
                for (size_t b = 0; b < blocks; ++b) {
                    const uint8_t* data = blocks_.data() + (first_block_[g.cid] + b) * block_bytes_;
                    float add[32], scale[32], error[32];
                    std::memcpy(add, data + dim * 4, sizeof(add));
                    std::memcpy(scale, data + dim * 4 + 128, sizeof(scale));
                    std::memcpy(error, data + dim * 4 + 256, sizeof(error));
                    for (size_t t = g.begin; t < g.end; ++t) {
                        const auto& v = grouped[t];
                        const auto& tq = query[v.token];
                        const uint8_t* tables[1] = {tq.lut};
                        alignas(64) int32_t hacc[32];
                        kernels::accumulate_hacc_queries<1>(data, tables, hacc, dim);
                        // Locals and restrict let the 32 candidates vectorize.
                        const float delta = tq.delta, sum_vl = tq.sum_vl, k1 = tq.k1, norm = v.norm,
                                    gadd = norm * norm;
                        float* __restrict low_out = lower + v.offset + b * 32;
                        float* __restrict ip_out = ips + v.offset + b * 32;
                        for (size_t j = 0; j < 32; ++j) {
                            const float ip = delta * float(hacc[j]) + sum_vl;
                            const float estimate = add[j] + gadd + scale[j] * (ip + k1);
                            low_out[j] = estimate - error[j] * norm;
                            ip_out[j] = ip;
                        }
                    }
                }
            },
            8);
        p.scan_ms += since(scan_start);
        // 3. Select in bucket rank order; refine candidates whose lower bound
        //    beats the current k-th distance.
        const auto select_start = clock_type::now();
        // Dynamic: tokens refine very different numbers of candidates.
        team.for_each(q1 - q0, [&](size_t qi, size_t) {
            const size_t q = q0 + qi;
            top_k top(k);
            const auto& tq = query[q];
            const float* qrow = rotated + q * dim;
            size_t refinements = 0;  // local: refined[] is shared by neighbouring tokens' workers
            for (size_t r = 0; r < probes; ++r) {
                const auto& v = ordered[qi * probes + r];
                const size_t n = sizes_[v.cid], first = first_point_[v.cid];
                const float gadd = v.norm * v.norm;
                for (size_t begin = 0; begin < n; begin += 16) {
                    const size_t valid = std::min<size_t>(16, n - begin);
                    // 16 candidates' lower bounds against the current k-th distance at once: a bit
                    // per lane whose bound is below it, lanes past `valid` cleared. Only those set
                    // bits reach the scalar refinement.
                    unsigned mask = (1u << valid) - 1;
                    mask &= _mm512_cmp_ps_mask(_mm512_loadu_ps(lower + v.offset + begin),
                                               _mm512_set1_ps(top.top_dist()),
                                               _CMP_LT_OQ);
                    while (mask) {
                        const size_t i = begin + __builtin_ctz(mask);
                        mask &= mask - 1;
                        // Check again: earlier inserts may have tightened the bound.
                        if (lower[v.offset + i] < top.top_dist()) {
                            ++refinements;
                            const uint8_t* ex = ex_.data() + (first + i) * ex_bytes_;
                            float f_add, f_rescale;
                            std::memcpy(&f_add, ex + dim * ex_bits_ / 8, 4);
                            std::memcpy(&f_rescale, ex + dim * ex_bits_ / 8 + 4, 4);
                            const float ip1 =
                                signs ? code_ip1(codes_.data() + (first + i) * (dim / 8), qrow, dim)
                                      : ips[v.offset + i];
                            const float distance = f_add + gadd +
                                                   (f_rescale * (float(1 << ex_bits_) * ip1 +
                                                                 ip_ex_(qrow, ex, dim) + tq.kb));
                            top.insert(ids_[first + i], distance);
                        }
                    }
                }
            }
            refined[q] = refinements;
            // Nearest first in the buffer; routes are farthest first.
            auto& route = routes[q];
            for (size_t j = top.size(); j > 0; --j)
                route.push_back(top.id(j - 1));
        });
        p.select_ms += since(select_start);
    }
    p.refinements = std::accumulate(refined.begin(), refined.end(), size_t(0));
    if (out)
        *out = p;
}

}  // namespace mars::search
