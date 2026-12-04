// Writers of the residual tier's files (format: residual_format.hpp): identities, record encoding,
// page placement, the repack, the grouped file in memory or streamed, and the high and low planes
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
#include "core/block_hash.hpp"
#include "core/print.hpp"
#include "core/quantization.hpp"
#include "core/rabitq/space.hpp"
#include "io/striped_file.hpp"
#include "search/index.hpp"
#include "search/stages/rerank/residual_store.hpp"

using namespace fmt::literals;

namespace mars::search {
namespace residual_format {
file_header shape_identity(const mvr_index& index) {
    const uint16_t endian = 1;
    if (*reinterpret_cast<const uint8_t*>(&endian) != 1)
        throw std::runtime_error("disk residual format requires little-endian host");
    if (!index.n || !index.d || index.padded_dim < index.d || index.padded_dim % 64 ||
        index.doc_offsets.size() != index.num_docs + 1 || index.doc_offsets.front() != 0 ||
        size_t(index.doc_offsets.back()) != index.n)
        throw std::runtime_error("disk residual index mapping invalid");
    for (size_t i = 1; i < index.doc_offsets.size(); ++i)
        if (index.doc_offsets[i] < index.doc_offsets[i - 1])
            throw std::runtime_error("disk residual document boundaries decrease");
    file_header h;
    h.n = index.n;
    h.d = index.d;
    h.padded = index.padded_dim;
    h.docs = index.num_docs;
    h.mapping =
        hash_bytes(index.doc_offsets.data(), index.doc_offsets.size() * sizeof(doc_offset_t));
    // The rotation's identity: the hash of every rotated basis vector.
    std::vector<float> basis(index.d), rotated(index.d * index.padded_dim);
    for (size_t d = 0; d < index.d; ++d) {
        basis[d] = 1;
        index.rotator->rotate(basis.data(), rotated.data() + d * index.padded_dim);
        basis[d] = 0;
    }
    h.rotation = hash_bytes(rotated.data(), rotated.size() * sizeof(float));
    return h;
}

file_header identity(const mvr_index& index) {
    auto h = shape_identity(index);
    if (index.one_bit_codes.size() != index.n * index.padded_dim / 8)
        throw std::runtime_error("disk residual identity needs the index's 1-bit codes");
    h.signs = hash_bytes(index.one_bit_codes.data(), index.one_bit_codes.size());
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
    const float denominator = mars::rabitq::dot_product<float>(centered.data(), x, dim);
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
            const uint64_t pages_needed = (bytes + page_bytes - 1) / page_bytes;
            if (next % page_bytes &&
                (next % page_bytes + bytes + page_bytes - 1) / page_bytes > pages_needed)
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
        if (bytes % page_bytes)
            tails.push_back(d);
        else if (bytes) {
            locations[d].body = next;
            next += bytes;
        }
    }
    // Tails are packed into pages by best-fit decreasing, ties broken by document id. `gaps` maps
    // free bytes to the tail pages with that much room.
    std::sort(tails.begin(), tails.end(), [&](size_t a, size_t b) {
        const auto x = doc_bytes[a] % page_bytes, y = doc_bytes[b] % page_bytes;
        return x != y ? x > y : a < b;
    });
    std::map<size_t, std::vector<uint64_t>> gaps;
    std::vector<std::vector<size_t>> groups;
    for (auto doc : tails) {
        const size_t bytes = doc_bytes[doc] % page_bytes;
        auto it = gaps.lower_bound(bytes);
        uint64_t page;
        size_t gap;
        if (it == gaps.end()) {
            page = groups.size();
            gap = page_bytes;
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

std::array<uint64_t, 7> index_identity(const mvr_index& index) {
    const auto h = identity(index);
    return {h.n, h.d, h.padded, h.docs, h.signs, h.mapping, h.rotation};
}

std::array<uint64_t, 7> index_shape_identity(const mvr_index& index) {
    const auto h = shape_identity(index);
    return {h.n, h.d, h.padded, h.docs, 0, h.mapping, h.rotation};
}

void repack_disk_residual(const mvr_index& index,
                          const std::string& source,
                          const std::string& output,
                          const std::vector<uint32_t>* order,
                          const uint64_t* expected_signs) {
    if (std::filesystem::exists(output) || std::filesystem::exists(output + ".partial"))
        throw std::runtime_error("refusing to overwrite repacked artifact");
    auto open = [&](const std::string& path) {
        return expected_signs ? std::make_unique<residual_store>(path, index, *expected_signs)
                              : std::make_unique<residual_store>(path, index);
    };
    const auto opened = open(source);
    auto& input = *opened;
    posix_file source_file(source);
    file_header header;
    read_at(source_file.fd, &header, sizeof(header), 8);
    if (header.converted != header.docs)
        throw std::invalid_argument("repacking requires full corpus coverage");
    header.version = 2;
    std::vector<uint64_t> doc_bytes(index.num_docs);
    for (size_t d = 0; d < index.num_docs; ++d)
        doc_bytes[d] = index.doc_len(d) * input.bytes_per_token();
    if (!input.scales())
        throw std::invalid_argument("repacking a codes-only file is not supported");
    const auto [pages, locations] = plan_pages(doc_bytes, order);
    posix_file out(output + ".partial", O_RDWR | O_CREAT | O_EXCL);
    if (ftruncate(out.fd, pages.file_end))
        throw std::runtime_error("repacked file resize failed");

    // Write in output order: each worker gathers the documents of one contiguous output span
    // (random reads, which the device serves in parallel) and writes the span at once. Scattered
    // per-document writes would be small read-modify-writes of partial pages at queue depth 1.
    struct copy_extent {
        uint64_t dst;
        doc_id_t doc;
    };

    std::vector<copy_extent> extents;
    extents.reserve(index.num_docs);
    for (size_t doc = 0; doc < index.num_docs; ++doc)
        if (doc_bytes[doc])
            extents.push_back({locations[doc].body, doc_id_t(doc)});
    std::sort(extents.begin(), extents.end(), [](const copy_extent& a, const copy_extent& b) {
        return a.dst < b.dst;
    });
    auto extent_end = [&](const copy_extent& e) {
        return e.dst + doc_bytes[e.doc];
    };
    constexpr uint64_t span_bytes = 64ull << 20;
    std::vector<size_t> spans{0};  // extent index where each output span starts
    for (size_t i = 1; i < extents.size(); ++i)
        if (extents[i].dst - extents[spans.back()].dst >= span_bytes)
            spans.push_back(i);
    spans.push_back(extents.size());
    std::exception_ptr failure;
    std::atomic<size_t> written{0};
    const size_t span_count = spans.size() - 1;
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t s = 0; s < span_count; ++s) {
        try {
            const uint64_t lo = extents[spans[s]].dst, hi = extent_end(extents[spans[s + 1] - 1]);
            std::vector<uint8_t> buffer(hi - lo, 0);
            for (size_t i = spans[s]; i < spans[s + 1]; ++i) {
                const auto& e = extents[i];
                const auto bytes = input.read_document(size_t(e.doc));
                std::memcpy(buffer.data() + (e.dst - lo), bytes.data(), bytes.size());
            }
            write_at(out.fd, buffer.data(), buffer.size(), lo);
            const size_t done =
                written.fetch_add(spans[s + 1] - spans[s]) + spans[s + 1] - spans[s];
            if (done * 20 / extents.size() !=
                (done - (spans[s + 1] - spans[s])) * 20 / extents.size()) {
#pragma omp critical(repack_progress)
                print_tagged("REPACK",
                             "extents={done}/{extents}",
                             "done"_a = done,
                             "extents"_a = extents.size());
            }
        } catch (...) {
#pragma omp critical(repack_failure)
            {
                if (!failure)
                    failure = std::current_exception();
            }
        }
    }
    if (failure)
        std::rethrow_exception(failure);
    write_at(out.fd, paged_magic, 8, 0);
    write_at(out.fd, &header, sizeof(header), 8);
    write_at(out.fd, &pages, sizeof(pages), 96);
    write_at(out.fd, locations.data(), locations.size() * sizeof(doc_location), 128);
    if (fsync(out.fd))
        throw std::runtime_error("repacked file sync failed");
    // Reopen the new file and compare every document with the source before renaming it into place.
    const auto verify = open(output + ".partial");
    std::atomic<bool> mismatch{false};
#pragma omp parallel for schedule(dynamic, 4096)
    for (size_t doc = 0; doc < index.num_docs; ++doc) {
        if (mismatch.load(std::memory_order_relaxed))
            continue;
        try {
            if (input.read_document(doc) != verify->read_document(doc))
                mismatch = true;
        } catch (...) {
            mismatch = true;
        }
    }
    if (mismatch)
        throw std::runtime_error("repacked payload mismatch");
    std::filesystem::rename(output + ".partial", output);
    print_tagged("VERIFIED",
                 "documents={documents} bytes={bytes} layout=grouped",
                 "documents"_a = index.num_docs,
                 "bytes"_a = pages.file_end);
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
    header.n = identity[0];
    header.d = identity[1];
    header.padded = identity[2];
    header.docs = header.converted = identity[3];
    header.signs = identity[4];
    header.mapping = identity[5];
    header.rotation = identity[6];
    if (header.docs != docs || header.n != first[docs] || header.padded != padded)
        throw std::invalid_argument("residual image: identity does not match the documents");
    const auto plan = plan_pages(doc_bytes, order);
    io::byte_buffer image(plan.pages.file_end);
    uint8_t* out = image.data();
    const size_t pages = plan.pages.file_end / page_bytes;
#pragma omp parallel for schedule(static)
    for (size_t p = 0; p < pages; ++p)
        std::memset(out + p * page_bytes, 0, page_bytes);
    std::memcpy(out, scales ? paged_magic : codes_magic, 8);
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
    if (!window || window % page_bytes)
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
    header.n = identity[0];
    header.d = identity[1];
    header.padded = identity[2];
    header.docs = header.converted = identity[3];
    header.signs = identity[4];
    header.mapping = identity[5];
    header.rotation = identity[6];
    if (header.docs != docs || header.n != first[docs] || header.padded != padded)
        throw std::invalid_argument("residual image: identity does not match the documents");
    const auto plan = plan_pages(doc_bytes, order);
    // The file's head (magic, header, page header, locations), as grouped_residual_image writes it.
    std::vector<uint8_t> head(128 + plan.locations.size() * sizeof(doc_location), 0);
    std::memcpy(head.data(), scales ? paged_magic : codes_magic, 8);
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
        for (size_t p = 0; p < len / page_bytes; ++p)
            std::memset(out + p * page_bytes, 0, page_bytes);
        if (w0 < head.size())
            std::memcpy(out, head.data() + w0, std::min<uint64_t>(head.size() - w0, len));
        while (at < by_body.size() &&
               plan.locations[by_body[at]].body + doc_bytes[by_body[at]] <= w0)
            ++at;
        size_t stop = at;
        while (stop < by_body.size() && plan.locations[by_body[stop]].body < w1)
            ++stop;
        std::exception_ptr failure;
        split(st.clear_s);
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
        split(st.fill_s);
        if (pending.valid())
            pending.get();  // windows are emitted one at a time, in file order
        split(st.emit_wait_s);
        ++st.windows;
        pending = std::async(std::launch::async, [&emit, w0, out, len] { emit(w0, out, len); });
    }
    if (pending.valid())
        pending.get();
    split(st.emit_wait_s);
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

namespace {
// A grouped (v2, layout 3) 8-bit residual file opened as the source of its high and low planes: its
// header, each document's location, each document's first token, and the file's document order
// (non-empty documents by body offset, then the empty ones).
struct plane_source {
    io::striped_handle file;
    residual_format::file_header header;
    residual_format::page_header pages;
    std::vector<residual_format::doc_location> locations;
    std::vector<uint64_t> first;
    std::vector<uint32_t> order;

    plane_source(const std::string& path, const std::vector<int>& doc_lens) : file(path, O_RDONLY) {
        using namespace residual_format;
        const auto& view = file.view();
        char got[8];
        io::pread_striped(view, got, 8, 0);
        io::pread_striped(view, &header, sizeof(header), 8);
        io::pread_striped(view, &pages, sizeof(pages), 96);
        if (std::memcmp(got, paged_magic, 8) || header.version != 2 || header.residual != 8 ||
            pages.layout != 3)
            throw std::invalid_argument("residual planes need a grouped 8-bit residual file: " +
                                        path);
        const size_t docs = doc_lens.size();
        if (header.docs != docs || header.converted != docs)
            throw std::invalid_argument("residual planes: document count");
        locations.resize(docs);
        io::pread_striped(view, locations.data(), docs * sizeof(doc_location), 128);
        first.assign(docs + 1, 0);
        for (size_t d = 0; d < docs; ++d)
            first[d + 1] = first[d] + uint64_t(doc_lens[d]);
        if (first[docs] != header.n)
            throw std::invalid_argument("residual planes: token count");
        order.resize(docs);
        std::iota(order.begin(), order.end(), 0u);
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            const uint64_t x = doc_lens[a] ? locations[a].body : UINT64_MAX,
                           y = doc_lens[b] ? locations[b].body : UINT64_MAX;
            return x < y;
        });
    }

    std::array<uint64_t, 7> identity() const {
        return {header.n,
                header.d,
                header.padded,
                header.docs,
                header.signs,
                header.mapping,
                header.rotation};
    }
};

// One document's plane records from its 8-bit record (count x padded code bytes, then count
// factors): high, each token's top 4 bits then 16 x its factor; low, each token's bottom 4 bits.
void split_planes(const uint8_t* body, size_t count, size_t padded, bool high, uint8_t* out) {
    const size_t half = padded / 2, record = high ? half + 4 : half;
    for (size_t t = 0; t < count; ++t) {
        const uint8_t* codes = body + t * padded;
        uint8_t* r = out + t * record;
        std::memset(r, 0, half);
        for (size_t k = 0; k < padded; ++k)
            put_nibble(r, k, high ? codes[k] >> 4 : codes[k] & 15u);
        if (high) {
            float factor;
            std::memcpy(&factor, body + count * padded + t * 4, 4);
            const float high_factor = 16 * factor;  // exact: a power of two
            std::memcpy(r + half, &high_factor, 4);
        }
    }
}
}  // namespace

std::pair<io::byte_buffer, io::byte_buffer> residual_plane_images(
    const std::string& path, const std::vector<int>& doc_lens) {
    const plane_source src(path, doc_lens);
    const auto& view = src.file.view();
    const auto& header = src.header;
    const auto& pages = src.pages;
    const auto& locations = src.locations;
    const auto& first = src.first;
    const auto& order = src.order;
    const size_t docs = doc_lens.size(), padded = header.padded;
    // The whole file, read in parallel chunks.
    io::byte_buffer source(pages.file_end);
    constexpr uint64_t chunk = uint64_t(64) << 20;
    const int64_t chunks = int64_t((pages.file_end + chunk - 1) / chunk);
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t c = 0; c < chunks; ++c) {
        const uint64_t at = uint64_t(c) * chunk;
        io::pread_striped(
            view, source.data() + at, size_t(std::min(chunk, pages.file_end - at)), at);
    }
    // Every token's high-plane record (padded / 2 code bytes, then the factor) and low-plane codes,
    // in token order.
    const size_t half = padded / 2, record4 = half + 4;
    io::byte_buffer high(header.n * record4), low(header.n * half);
#pragma omp parallel for schedule(dynamic, 1024)
    for (int64_t di = 0; di < int64_t(docs); ++di) {
        const size_t d = size_t(di), count = size_t(doc_lens[d]);
        if (!count)
            continue;
        const uint8_t* body = source.data() + locations[d].body;
        split_planes(body, count, padded, true, high.data() + first[d] * record4);
        split_planes(body, count, padded, false, low.data() + first[d] * half);
    }
    source = io::byte_buffer();
    const auto identity = src.identity();
    auto high_image = grouped_residual_image(identity, doc_lens, padded, 4, &order, high.data());
    high = io::byte_buffer();
    auto low_image =
        grouped_residual_image(identity, doc_lens, padded, 4, &order, low.data(), false);
    return {std::move(high_image), std::move(low_image)};
}

uint64_t residual_plane_stream(const std::string& residual8,
                               const std::vector<int>& doc_lens,
                               bool high,
                               uint64_t window,
                               const residual_window_sink& emit,
                               int read_threads) {
    const plane_source src(residual8, doc_lens);
    const auto& view = src.file.view();
    const size_t padded = src.header.padded;
    // grouped_residual_stream asks for one document at a time: read(first[d], doc_lens[d], dst).
    auto read = [&](size_t first_token, size_t tokens, uint8_t* dst) {
        const auto it = std::upper_bound(src.first.begin(), src.first.end(), uint64_t(first_token));
        const int64_t d = int64_t(it - src.first.begin()) - 1;
        if (d < 0 || src.first[size_t(d)] != first_token || size_t(doc_lens[size_t(d)]) != tokens)
            throw std::logic_error("residual planes: a read that is not one document's tokens");
        thread_local std::vector<uint8_t> body;
        body.resize(tokens * (padded + 4));
        io::pread_striped(view, body.data(), body.size(), src.locations[size_t(d)].body);
        split_planes(body.data(), tokens, padded, high, dst);
    };
    return grouped_residual_stream(src.identity(),
                                   doc_lens,
                                   padded,
                                   4,
                                   &src.order,
                                   window,
                                   read,
                                   emit,
                                   high,
                                   nullptr,
                                   read_threads);
}

}  // namespace mars::search
