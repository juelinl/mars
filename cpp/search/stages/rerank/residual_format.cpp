// Writers of the residual tier's files (format: residual_format.hpp): identities, record encoding,
// page placement, the grouped file in memory or streamed, and the high and low planes
// of an 8-bit tier.
#include "search/stages/rerank/residual_format.hpp"
#include <fcntl.h>
#include <fmt/format.h>
#include <immintrin.h>
#include <omp.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <future>
#include <map>
#include <numeric>
#include <stdexcept>
#include <system_error>
#include "core/ordered_sum.hpp"
#include "core/quantization.hpp"
#include "core/rabitq/space.hpp"
#include "io/striped_file.hpp"
#include "search/one_bit_index.hpp"
#include "search/stages/rerank/residual_store.hpp"
#include "storage/block_hash.hpp"

using namespace fmt::literals;

namespace mars::search {
namespace residual_format {
file_header shape_identity(const tier_source& source, const exec::team& team) {
    const uint16_t endian = 1;
    if (*reinterpret_cast<const uint8_t*>(&endian) != 1)
        throw std::runtime_error("disk residual format requires little-endian host");
    if (!source.shape.num_tokens || !source.shape.dim ||
        source.shape.padded_dim < source.shape.dim || source.shape.padded_dim % 64 ||
        source.shape.document_offsets.size() != source.shape.num_docs + 1 ||
        source.shape.document_offsets.front() != 0 ||
        size_t(source.shape.document_offsets.back()) != source.shape.num_tokens)
        throw std::runtime_error("disk residual index mapping invalid");
    for (size_t i = 1; i < source.shape.document_offsets.size(); ++i)
        if (source.shape.document_offsets[i] < source.shape.document_offsets[i - 1])
            throw std::runtime_error("disk residual document boundaries decrease");
    file_header h;
    h.num_tokens = source.shape.num_tokens;
    h.dim = source.shape.dim;
    h.padded_dim = source.shape.padded_dim;
    h.num_docs = source.shape.num_docs;
    h.mapping = hash_bytes(source.shape.document_offsets.data(),
                           source.shape.document_offsets.size() * sizeof(doc_offset_t),
                           team);
    // The rotation's identity: the hash of every rotated basis vector.
    std::vector<float> basis(source.shape.dim), rotated(source.shape.dim * source.shape.padded_dim);
    for (size_t d = 0; d < source.shape.dim; ++d) {
        basis[d] = 1;
        source.rotation.rotate(basis.data(), rotated.data() + d * source.shape.padded_dim);
        basis[d] = 0;
    }
    h.rotation = hash_bytes(rotated.data(), rotated.size() * sizeof(float), team);
    return h;
}

file_header identity(const tier_source& source, const exec::team& team) {
    auto h = shape_identity(source, team);
    if (source.codes.size() != source.shape.num_tokens * source.shape.padded_dim / 8)
        throw std::runtime_error("disk residual identity needs the index's 1-bit codes");
    h.signs = hash_bytes(source.codes.data(), source.codes.size(), team);
    return h;
}

void encode_record(const float* x,
                   size_t dim,
                   const uint8_t* resident,
                   uint8_t* out,
                   size_t bits,
                   scale_search search) {
    std::vector<uint8_t> residual(dim);
    quantize_ex(x, residual.data(), dim, bits, search);
    const unsigned top = (1u << bits) - 1;
    const float half = float((1u << (bits + 1)) - 1) / 2.0f, sign_weight = float(1u << bits);
    std::vector<float> centered(dim);
    for (size_t d = 0; d < dim; ++d) {
        const bool sign = (resident[d / 8] >> (d % 8)) & 1;
        if (sign != (x[d] > 0))
            throw std::runtime_error("raw rotation does not match resident sign bits");
        // The one-bit code sets the sign for x > 0, so an exact zero is on the negative side. It
        // gets the top level there, which reconstructs to -0.5 instead of the far end (-15.5 at
        // 4 bits).
        if (x[d] == 0)
            residual[d] = uint8_t(top);
        centered[d] = float(residual[d]) + (sign ? sign_weight : 0.0f) - half;
    }
    // The scale is 1 / <centered codes, x>. A zero vector (every dimension 0) is stored with
    // factor 0, so its inner product with any query is 0. Any other non-positive or nonfinite
    // denominator is an encoding error.
    const float denominator = mars::ordered_dot(centered.data(), x, dim);
    const bool zero = denominator == 0 && std::all_of(x, x + dim, [](float v) { return v == 0; });
    if (!zero && (!(denominator > 0) || !std::isfinite(denominator)))
        throw std::runtime_error("nonfinite/zero disk residual norm");
    const float factor = zero ? 0.0f : 1.0f / denominator;
    if (!std::isfinite(factor))
        throw std::runtime_error("disk residual scale overflow");
    // 4 bits: byte 8 g + j holds dimension 16 g + j in its low nibble and 16 g + j + 8 in its high
    // nibble (j < 8), the kernels' layout.
    if (bits == 4) {
        for (size_t b = 0; b < dim; b += 16)
            for (size_t j = 0; j < 8; ++j)
                out[b / 2 + j] = uint8_t(residual[b + j] | (residual[b + j + 8] << 4));
    } else
        std::memcpy(out, residual.data(), dim);
    std::memcpy(out + dim * bits / 8, &factor, sizeof(factor));
}

// Places documents of doc_bytes[d] bytes in the grouped layout. With `order` (a permutation of the
// documents), the documents go back to back in that order instead, each moved to a fresh page only
// when it would otherwise touch one more page than it needs. Readers get the same guarantee as
// grouped: whole documents, each on the fewest pages.
page_plan plan_pages(const std::vector<uint64_t>& doc_bytes, const std::vector<uint32_t>* order) {
    page_plan plan;
    auto& pages = plan.pages;
    auto& locations = plan.locations;
    pages.layout = 3;
    locations.resize(doc_bytes.size());
    // Documents start on the first page after the headers and the location table.
    uint64_t next = align_page(128 + locations.size() * sizeof(doc_location));
    if (order) {
        if (order->size() != doc_bytes.size())
            throw std::invalid_argument("document placement: needs every document once");
        std::vector<bool> placed(doc_bytes.size(), false);
        for (uint32_t doc : *order) {
            if (doc >= doc_bytes.size() || placed[doc])
                throw std::invalid_argument("document placement is not a permutation");
            placed[doc] = true;
            const uint64_t bytes = doc_bytes[doc];
            if (!bytes)
                continue;
            const uint64_t pages_needed = (bytes + kPageBytes - 1) / kPageBytes;
            if (next % kPageBytes &&
                (next % kPageBytes + bytes + kPageBytes - 1) / kPageBytes > pages_needed)
                next = align_page(next);
            locations[doc].body = next;
            next += bytes;
        }
        pages.body_end = pages.file_end = align_page(next);
        return plan;
    }
    // Documents of whole pages first, in document order; every other document has a remainder, a
    // tail, that does not fill its last page.
    std::vector<size_t> tails;
    for (size_t d = 0; d < doc_bytes.size(); ++d) {
        const uint64_t bytes = doc_bytes[d];
        if (bytes % kPageBytes)
            tails.push_back(d);
        else if (bytes) {
            locations[d].body = next;
            next += bytes;
        }
    }
    // Tails are packed into pages by best-fit decreasing, ties broken by document id. `gaps` maps
    // free bytes to the tail pages with that much room.
    std::sort(tails.begin(), tails.end(), [&](size_t a, size_t b) {
        const auto x = doc_bytes[a] % kPageBytes, y = doc_bytes[b] % kPageBytes;
        return x != y ? x > y : a < b;
    });
    std::map<size_t, std::vector<uint64_t>> gaps;
    std::vector<std::vector<size_t>> groups;
    for (auto doc : tails) {
        const size_t bytes = doc_bytes[doc] % kPageBytes;
        auto it = gaps.lower_bound(bytes);
        uint64_t page;
        size_t gap;
        if (it == gaps.end()) {
            page = groups.size();
            gap = kPageBytes;
            groups.emplace_back();
        } else {
            gap = it->first;
            page = it->second.back();
            it->second.pop_back();
            if (it->second.empty())
                gaps.erase(it);
        }
        groups[page].push_back(doc);
        if (gap > bytes)
            gaps[gap - bytes].push_back(page);
    }
    // Each tail page becomes a page-aligned run of the whole documents whose tails shared it. As
    // their tails fit in one page, each document still touches the fewest pages, and a reader gets
    // it with one read.
    for (const auto& group : groups) {
        for (auto doc : group) {
            locations[doc].body = next;
            next += doc_bytes[doc];
        }
        next = align_page(next);
    }
    pages.body_end = pages.file_end = next;
    return plan;
}
}  // namespace residual_format

using namespace residual_format;

std::array<uint64_t, 7> index_identity(const tier_source& source, const exec::team& team) {
    const auto h = identity(source, team);
    return {h.num_tokens, h.dim, h.padded_dim, h.num_docs, h.signs, h.mapping, h.rotation};
}

std::array<uint64_t, 7> index_shape_identity(const tier_source& source, const exec::team& team) {
    const auto h = shape_identity(source, team);
    return {h.num_tokens, h.dim, h.padded_dim, h.num_docs, 0, h.mapping, h.rotation};
}

void encode_residual_record(const float* rotated,
                            size_t padded,
                            const uint8_t* signs,
                            size_t bits,
                            scale_search search,
                            uint8_t* out) {
    // Finite, nonzero rows only.
    float norm = 0;
    for (size_t k = 0; k < padded; ++k) {
        if (!std::isfinite(rotated[k]))
            throw std::runtime_error("nonfinite source embedding");
        norm += rotated[k] * rotated[k];
    }
    if (!(norm > 0))
        throw std::runtime_error("zero source embedding");
    encode_record(rotated, padded, signs, out, bits, search);
}

io::byte_buffer grouped_residual_image(const std::array<uint64_t, 7>& identity,
                                       const std::vector<int>& doc_lens,
                                       size_t padded,
                                       size_t bits,
                                       const std::vector<uint32_t>* order,
                                       const uint8_t* records,
                                       bool scales) {
    if (bits != 4 && bits != 8)
        throw std::invalid_argument("disk residual bits must be 4 or 8");
    const size_t code_bytes = padded * bits / 8, record = code_bytes + (scales ? 4 : 0),
                 docs = doc_lens.size();
    std::vector<uint64_t> first(docs + 1, 0), doc_bytes(docs);
    for (size_t d = 0; d < docs; ++d) {
        first[d + 1] = first[d] + uint64_t(doc_lens[d]);
        doc_bytes[d] = uint64_t(doc_lens[d]) * record;
    }
    file_header header;
    header.version = scales ? 2 : 3;
    header.residual = bits;
    header.num_tokens = identity[0];
    header.dim = identity[1];
    header.padded_dim = identity[2];
    header.num_docs = header.converted = identity[3];
    header.signs = identity[4];
    header.mapping = identity[5];
    header.rotation = identity[6];
    if (header.num_docs != docs || header.num_tokens != first[docs] || header.padded_dim != padded)
        throw std::invalid_argument("residual image: identity does not match the documents");
    const auto plan = plan_pages(doc_bytes, order);
    io::byte_buffer image(plan.pages.file_end);
    uint8_t* out = image.data();
    const size_t pages = plan.pages.file_end / kPageBytes;
#pragma omp parallel for schedule(static)
    for (size_t p = 0; p < pages; ++p)
        std::memset(out + p * kPageBytes, 0, kPageBytes);
    std::memcpy(out, scales ? kPagedMagic : kCodesMagic, 8);
    std::memcpy(out + 8, &header, sizeof(header));
    std::memcpy(out + 96, &plan.pages, sizeof(plan.pages));
    std::memcpy(out + 128, plan.locations.data(), plan.locations.size() * sizeof(doc_location));
    // A document's record: every token's codes, then every token's scale.
#pragma omp parallel for schedule(dynamic, 1024)
    for (size_t d = 0; d < docs; ++d) {
        const size_t count = size_t(doc_lens[d]);
        if (!count)
            continue;
        uint8_t* body = out + plan.locations[d].body;
        const uint8_t* from = records + first[d] * record;
        for (size_t t = 0; t < count; ++t) {
            std::memcpy(body + t * code_bytes, from + t * record, code_bytes);
            if (scales)
                std::memcpy(body + count * code_bytes + t * 4, from + t * record + code_bytes, 4);
        }
    }
    return image;
}

uint64_t grouped_residual_stream(const std::array<uint64_t, 7>& identity,
                                 const std::vector<int>& doc_lens,
                                 size_t padded,
                                 size_t bits,
                                 const std::vector<uint32_t>* order,
                                 uint64_t window,
                                 const residual_record_reader& read,
                                 const residual_window_sink& emit,
                                 bool scales,
                                 residual_stream_stats* stats,
                                 int read_threads) {
    if (bits != 4 && bits != 8)
        throw std::invalid_argument("disk residual bits must be 4 or 8");
    if (!window || window % kPageBytes)
        throw std::invalid_argument("residual stream: the window must be whole pages");
    const size_t code_bytes = padded * bits / 8, record = code_bytes + (scales ? 4 : 0),
                 docs = doc_lens.size();
    std::vector<uint64_t> first(docs + 1, 0), doc_bytes(docs);
    for (size_t d = 0; d < docs; ++d) {
        first[d + 1] = first[d] + uint64_t(doc_lens[d]);
        doc_bytes[d] = uint64_t(doc_lens[d]) * record;
    }
    file_header header;
    header.version = scales ? 2 : 3;
    header.residual = bits;
    header.num_tokens = identity[0];
    header.dim = identity[1];
    header.padded_dim = identity[2];
    header.num_docs = header.converted = identity[3];
    header.signs = identity[4];
    header.mapping = identity[5];
    header.rotation = identity[6];
    if (header.num_docs != docs || header.num_tokens != first[docs] || header.padded_dim != padded)
        throw std::invalid_argument("residual image: identity does not match the documents");
    const auto plan = plan_pages(doc_bytes, order);
    // The file's head (magic, header, page header, locations), as grouped_residual_image writes it.
    std::vector<uint8_t> head(128 + plan.locations.size() * sizeof(doc_location), 0);
    std::memcpy(head.data(), scales ? kPagedMagic : kCodesMagic, 8);
    std::memcpy(head.data() + 8, &header, sizeof(header));
    std::memcpy(head.data() + 96, &plan.pages, sizeof(plan.pages));
    std::memcpy(
        head.data() + 128, plan.locations.data(), plan.locations.size() * sizeof(doc_location));
    // Documents with records, by body offset. Bodies do not overlap, so their ends are in the same
    // order.
    std::vector<uint32_t> by_body;
    by_body.reserve(docs);
    for (size_t d = 0; d < docs; ++d)
        if (doc_lens[d])
            by_body.push_back(uint32_t(d));
    std::sort(by_body.begin(), by_body.end(), [&](uint32_t a, uint32_t b) {
        return plan.locations[a].body < plan.locations[b].body;
    });
    const uint64_t file_end = plan.pages.file_end;
    io::byte_buffer buffers[2] = {io::byte_buffer(std::min(window, file_end)),
                                  io::byte_buffer(std::min(window, file_end))};
    // The previous window's emit, on a background thread. The two buffers alternate, and a buffer
    // is refilled only after its emit has returned.
    std::future<void> pending;
    size_t at = 0;  // the first document (by body) that may reach the current window
    residual_stream_stats st;
    auto lap = std::chrono::steady_clock::now();
    auto split = [&lap](double& into) {
        const auto now = std::chrono::steady_clock::now();
        into += std::chrono::duration<double>(now - lap).count();
        lap = now;
    };
    // Default: four readers per OpenMP thread, as readers mostly wait on the drives.
    if (read_threads <= 0)
        read_threads = 4 * omp_get_max_threads();
    for (uint64_t w0 = 0, w = 0; w0 < file_end; w0 += window, ++w) {
        const uint64_t w1 = std::min(file_end, w0 + window), len = w1 - w0;
        uint8_t* out = buffers[w % 2].data();
#pragma omp parallel for schedule(static)
        for (size_t p = 0; p < len / kPageBytes; ++p)
            std::memset(out + p * kPageBytes, 0, kPageBytes);
        if (w0 < head.size())
            std::memcpy(out, head.data() + w0, std::min<uint64_t>(head.size() - w0, len));
        while (at < by_body.size() &&
               plan.locations[by_body[at]].body + doc_bytes[by_body[at]] <= w0)
            ++at;
        size_t stop = at;
        while (stop < by_body.size() && plan.locations[by_body[stop]].body < w1)
            ++stop;
        std::exception_ptr failure;
        split(st.clear_seconds);
        // Read each document that reaches the window, regroup its records into codes then scales,
        // and copy the part inside the window.
#pragma omp parallel for schedule(dynamic, 64) num_threads(read_threads)
        for (size_t i = at; i < stop; ++i) {
            try {
                const size_t d = by_body[i], count = size_t(doc_lens[d]);
                thread_local std::vector<uint8_t> records, body;
                records.resize(count * record);
                body.resize(count * record);
                read(first[d], count, records.data());
                for (size_t t = 0; t < count; ++t) {
                    std::memcpy(
                        body.data() + t * code_bytes, records.data() + t * record, code_bytes);
                    if (scales)
                        std::memcpy(body.data() + count * code_bytes + t * 4,
                                    records.data() + t * record + code_bytes,
                                    4);
                }
                const uint64_t b0 = plan.locations[d].body, b1 = b0 + doc_bytes[d];
                const uint64_t c0 = std::max(b0, w0), c1 = std::min(b1, w1);
                std::memcpy(out + (c0 - w0), body.data() + (c0 - b0), c1 - c0);
            } catch (...) {
#pragma omp critical(residual_stream)
                if (!failure)
                    failure = std::current_exception();
            }
        }
        if (failure)
            std::rethrow_exception(failure);
        st.documents += stop - at;
        split(st.fill_seconds);
        if (pending.valid())
            pending.get();  // windows are emitted one at a time, in file order
        split(st.emit_wait_seconds);
        ++st.windows;
        pending = std::async(std::launch::async, [&emit, w0, out, len] { emit(w0, out, len); });
    }
    if (pending.valid())
        pending.get();
    split(st.emit_wait_seconds);
    if (stats)
        *stats = st;
    return file_end;
}

namespace {
// The 4-bit records' nibble layout (ip16_fxu4): dimension 16 g + j is the low nibble of byte
// 8 g + j for j < 8, else the high nibble of byte 8 g + j - 8.
inline void put_nibble(uint8_t* codes, size_t d, unsigned v) {
    const size_t g = d / 16, j = d % 16;
    codes[8 * g + j % 8] |= uint8_t(j < 8 ? v : v << 4);
}
}  // namespace

void residual_plane_record(const uint8_t* high,
                           const uint8_t* low,
                           size_t count,
                           size_t padded,
                           uint8_t* out,
                           bool low_scales) {
    // Byte 8 g + j of a plane holds dimension 16 g + j in its low nibble and 16 g + j + 8 in its
    // high nibble, and the tokens' code bytes are contiguous, so the document is one stream of
    // 8-byte groups. Group g of the two planes gives the 8-bit record's bytes 16 g .. 16 g + 7
    // (top 4 bits from the high plane, bottom 4 from the low plane) and 16 g + 8 .. 16 g + 15.
    // AVX-512 handles 8 groups per step:
    //   1. Load 64 bytes of each plane (masked: the last step reads only the n remaining bytes).
    //   2. a joins the low nibbles (high plane's << 4 | low plane's), b the high nibbles (high
    //      plane's in place | low plane's >> 4). Qword g of a is the record's bytes 16 g ..
    //      16 g + 7, qword g of b its bytes 16 g + 8 .. 16 g + 15. The shifts act on 16-bit lanes
    //      and carry a nibble across the byte boundary, which the and with hi4 / lo4 drops.
    //   3. permutex2var_epi64 picks qwords of (a, b) by index (0-7: a, 8-15: b). `first`
    //      interleaves groups 0-3 (a0, b0, a1, b1, ...) into output bytes 0-63, `second` groups
    //      4-7 into bytes 64-127. Masked stores write only the 2 n output bytes.
    const size_t bytes = count * padded / 2;
    const __m512i lo4 = _mm512_set1_epi8(0x0f), hi4 = _mm512_set1_epi8(char(0xf0));
    const __m512i first = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11),
                  second = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
    for (size_t i = 0; i < bytes; i += 64) {
        // A multiple of 8, as padded is a multiple of 16.
        const size_t n = std::min<size_t>(64, bytes - i);
        const __mmask64 in = n == 64 ? ~__mmask64(0) : (__mmask64(1) << n) - 1;
        const __m512i h = _mm512_maskz_loadu_epi8(in, high + i),
                      l = _mm512_maskz_loadu_epi8(in, low + i);
        const __m512i a = _mm512_or_si512(_mm512_and_si512(_mm512_slli_epi16(h, 4), hi4),
                                          _mm512_and_si512(l, lo4));
        const __m512i b = _mm512_or_si512(_mm512_and_si512(h, hi4),
                                          _mm512_and_si512(_mm512_srli_epi16(l, 4), lo4));
        uint8_t* o = out + 2 * i;
        const size_t m = 2 * n;  // output bytes of this step
        _mm512_mask_storeu_epi8(o,
                                m >= 64 ? ~__mmask64(0) : (__mmask64(1) << m) - 1,
                                _mm512_permutex2var_epi64(a, first, b));
        if (m > 64)
            _mm512_mask_storeu_epi8(o + 64,
                                    m == 128 ? ~__mmask64(0) : (__mmask64(1) << (m - 64)) - 1,
                                    _mm512_permutex2var_epi64(a, second, b));
    }
    // May be unaligned: written only with memcpy and unaligned stores.
    float* factors = reinterpret_cast<float*>(out + count * padded);
    if (low_scales) {
        std::memcpy(factors, low + bytes, count * sizeof(float));  // the 8-bit factors
        return;
    }
    // The high plane's factors / 16 (exact: a power of two, so x 0.0625 gives the same bits as
    // / 16). 16 factors per step; the mask k keeps the last step inside count.
    const float* f16 = reinterpret_cast<const float*>(high + bytes);
    const __m512 sixteenth = _mm512_set1_ps(0.0625f);
    for (size_t t = 0; t < count; t += 16) {
        const __mmask16 k =
            count - t >= 16 ? __mmask16(0xffff) : __mmask16((1u << (count - t)) - 1);
        _mm512_mask_storeu_ps(
            factors + t, k, _mm512_mul_ps(_mm512_maskz_loadu_ps(k, f16 + t), sixteenth));
    }
}

void residual_plane_records(
    const uint8_t* records, size_t count, size_t padded, bool high, uint8_t* out) {
    const size_t half = padded / 2, record = high ? half + 4 : half;
    for (size_t t = 0; t < count; ++t) {
        const uint8_t* codes = records + t * (padded + 4);
        uint8_t* r = out + t * record;
        std::memset(r, 0, half);
        for (size_t k = 0; k < padded; ++k)
            put_nibble(r, k, high ? codes[k] >> 4 : codes[k] & 15u);
        if (high) {
            float factor;
            std::memcpy(&factor, codes + padded, 4);
            const float high_factor = 16 * factor;  // exact: a power of two
            std::memcpy(r + half, &high_factor, 4);
        }
    }
}

}  // namespace mars::search
