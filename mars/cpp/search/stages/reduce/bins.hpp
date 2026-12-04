#pragma once
// The binned regroup (ivf_settings::regroup bins16): the scan kernel appends each kept (document,
// score) entry straight into its (document range, query token) bin while it scores. Each entry is
// written once, already in the layout the reduce reads: no arena, no count pass, no scatter. The
// other regroup, csr, is partitioned.hpp's arena and build().
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include "search/stages/reduce/partitioned.hpp"

namespace mars::search::detail {
// One worker's bins. The reduce (bins_range_topk) reads a range's bins chunk by chunk: per-token
// maxima first, which do not depend on order, so entries repeated across buckets or 16-lane groups
// fold there; then sums in ascending token order. An entry is one uint32: the 16-bit offset in its
// range in the low half and the score in the high half as ceil(score * scale), where scale = 65535
// / the query's score bound (the largest estimate any code reaches over its tokens, factors <= 1),
// or 1 when the scan's scores are exact integers. Positive scores thus stay >= 1 and maxima keep
// their order, and sums of these integers are exact in fp32.
//
// Layout. Chunks hold 16, 32, 64 or 128 entries, one area per size (area a: 16 << a entries). A
// bin is one 32-bit record, [area : 2 | pos : 30], where pos is the slot of the bin's next entry in
// the worker's pool, so its address is base + pos. The pool is one growable buffer (it doubles and
// keeps its capacity across queries, so it stops growing after the first queries), handed out in
// 16 KiB blocks: each area takes whole blocks and bump-allocates its chunks inside its current
// block, so every chunk is aligned to its size and the tail chunk's fill is pos mod its size (0:
// full; a new chunk always receives at least one entry at once). Record 0 is an empty bin: it reads
// as a full chunk, so its first add takes one.
//
// Chunks link backwards: a chunk's link is the bin's record just before the chunk was taken (the
// previous chunk's end), 0 for a bin's first chunk, so the record alone reaches every chunk and the
// reduce walks a bin from its tail. A block holds chunks of one size, so a chunk's link sits at its
// ordinal in its block (link_at): each area's links are packed, one 4-byte link per chunk.
//
// Chunk sizes per query token (plan_chunks): the tokens routed to query token q, times rho (stored
// entries per routed token, learned per worker), over the bins they spread across predict q's
// entries per bin. Dense tokens (at least dense_entries per bin) take 64-entry chunks only: almost
// every bin fills them, and smaller first chunks would only add chunks. Sparse tokens grow 16, 32,
// 64, then 128 entries, so the many small bins of large corpora take one cache line instead of a
// mostly empty 64-entry chunk. Either way a bin holds the same entries and the reduce's results are
// the same: per-token maxima do not depend on the order in which the chunks are walked.
struct packed_score_bins {
    using score_type = uint16_t;

    static constexpr int kAreas = 4;
    static constexpr uint32_t pos_bits = 30, pos_mask = (1u << pos_bits) - 1;
    static constexpr uint32_t area_of(uint32_t r) { return r >> pos_bits; }
    static constexpr uint32_t log_cap(uint32_t a) { return 4 + a; }
    static constexpr uint32_t cap_of(uint32_t a) { return 16u << a; }
    // A query token is dense from this many predicted entries per bin (plan_chunks); any threshold
    // from 32 to 48 matched the best per-token choice on MS MARCO, Wikipedia and MS MARCO v2.
    static constexpr double dense_entries = 48;
    // rho's starting value (ColBERTv2 corpora: 0.67-0.76) and the running average's weight.
    static constexpr double initial_rho = 0.7, rho_weight = 1.0 / 8;

    struct alignas(64) line {
        uint32_t packed[16];
    };
    static constexpr size_t kBlockLines = 256;       // 16 KiB: 4096 slots
    pod_buffer<line> pool;                           // every area's chunks, in blocks
    pod_buffer<uint32_t> links;                      // per block: 256 link slots
    uint32_t* base = nullptr;                        // the pool's first slot
    std::array<uint32_t, kAreas> cursor{}, limit{};  // per area: next free slot, its block's end
    std::array<uint8_t, 32> first{}, last{};         // per query token: first area, largest area
    std::vector<uint32_t> bins;                      // (range, token): range * 32 + token
    unsigned shift = 16;
    size_t ranges = 0, stored = 0;
    float scale = 1;  // score units per 1.0 (set per query)
    // When counting, each token's kept scores are summed and counted as they are added, for the
    // missing-token fill's per-token levels (ivf_settings::fill_missing: a fraction of the mean
    // kept score). reset() zeroes them.
    bool counting = false;
    std::array<uint64_t, 32> sums{}, kept{};
    // Stored entries per routed token, a running average over this worker's queries (reset()
    // folds in the previous query), and this query's routed tokens per worker (plan_chunks).
    double rho = initial_rho;
    int64_t routed_total = 0;

    // Empties the bins for `docs` documents in ranges of 2^range_shift documents. Every token
    // grows through all four areas until plan_chunks sets its chunk sizes.
    void reset(size_t docs, unsigned range_shift);

    // Sets each query token's chunk sizes from routing: routed[q] tokens of the leaves probed for
    // query token q, scanned by `workers` workers (one entry at most per document segment).
    void plan_chunks(const int64_t* routed, int workers);

    uint32_t* slot(uint32_t r) { return base + (r & pos_mask); }

    // The link slot of the chunk of area a that starts at slot `start`: its block's 256 slots,
    // indexed by the chunk's ordinal in the block.
    static uint32_t link_at(uint32_t start, uint32_t a) {
        return ((start >> 12) << 8) | ((start & 4095) >> log_cap(a));
    }

    // Appends one entry to bin (doc's range, token).
    void add(size_t token, int doc, score_type score) {
        if (counting)
            sums[token] += uint32_t(score), ++kept[token];
        uint32_t& r = bins[(size_t(doc) >> shift) * 32 + token];
        if (!(r & (cap_of(area_of(r)) - 1))) [[unlikely]]
            grow(r, token);
        *slot(r) = uint32_t(doc & ((1 << shift) - 1)) | uint32_t(score) << 16;
        ++r;
        ++stored;
    }

    // Appends one 16-lane scan group. Lane i of `packed` is the entry of document id[i]
    // (offset | score << 16); `keep` marks the lanes to append. Documents ascend across a group,
    // so the kept lanes of one range are contiguous: each range present takes one register
    // compress and one masked store at its bin's position, split across a new chunk when the tail
    // fills (every chunk holds at least 16 entries, so a group spans at most two chunks). The
    // entries, their order and the chunks are those of add() lane by lane.
    // A __m512i holds 16 32-bit lanes; a __mmask16 has one bit per lane. The steps:
    //   1. each lane's range (id >> shift), also stored to an array so the loop can read one lane;
    //   2. per range, from the lowest kept lane's: m = the kept lanes of that range. compress packs
    //      m's lanes in lane order into lanes [0, count) of a register, and a masked store writes
    //      those count lanes at the bin's position, never past its chunk's end;
    //   3. a tail with less room takes the first `room` lanes, a new chunk the rest (compressed
    //      down to lane 0).
    void add_group(size_t token, __mmask16 keep, __m512i id, __m512i packed) {
        if (counting) {
            // The kept lanes' scores (packed >> 16), summed across lanes; 16 x 65535 fits in 32
            // bits.
            sums[token] +=
                uint32_t(_mm512_mask_reduce_add_epi32(keep, _mm512_srli_epi32(packed, 16)));
            kept[token] += uint32_t(__builtin_popcount(keep));
        }
        const __m512i range_of = _mm512_srli_epi32(id, shift);  // 1.
        alignas(64) uint32_t range_lane[16];
        _mm512_store_si512(range_lane, range_of);
        while (keep) {
            // 2. The lowest kept lane's range.
            const uint32_t range = range_lane[__builtin_ctz(keep)];
            const __mmask16 m =
                keep & _mm512_cmpeq_epi32_mask(range_of, _mm512_set1_epi32(int(range)));
            keep &= __mmask16(~m);
            const uint32_t count = uint32_t(__builtin_popcount(m));
            // The range's entries in lanes [0, count).
            const __m512i run = _mm512_maskz_compress_epi32(m, packed);
            uint32_t& r = bins[size_t(range) * 32 + token];
            const uint32_t cap = cap_of(area_of(r)), low = r & (cap - 1);
            const uint32_t room = low ? cap - low : 0;
            if (room >= count) {
                _mm512_mask_storeu_epi32(slot(r), __mmask16((1u << count) - 1), run);
                r += count;
            } else {  // 3.
                if (room)
                    _mm512_mask_storeu_epi32(slot(r), __mmask16((1u << room) - 1), run);
                r += room;  // the chunk is now full: its end is the new chunk's link
                grow(r, token);
                const uint32_t rest = count - room;
                const __m512i tail = _mm512_maskz_compress_epi32(
                    __mmask16(((1u << count) - 1) & ~((1u << room) - 1)), run);
                _mm512_mask_storeu_epi32(slot(r), __mmask16((1u << rest) - 1), tail);
                r += rest;
            }
            stored += count;
        }
    }

    // A float score in the bins' units: ceil(score * scale), at most 65535.
    score_type quantize(float score) const {
        return score_type(std::min(65535.0f, std::ceil(score * scale)));
    }

    // Copies one sorted run (the scalar scan epilogue and tests).
    void append(size_t q, token_score_run& run) {
        for (size_t i = 0; i < run.size(); ++i)
            add(q, run.ids[i], quantize(run.scores[i]));
        run.clear();
    }

    size_t entries() const { return stored; }

    // Bytes allocated: pool, links, records.
    size_t capacity_bytes() const {
        return pool.capacity * sizeof(line) + links.capacity * sizeof(uint32_t) +
               bins.capacity() * sizeof(uint32_t);
    }

    // Prefetches `lines` cache lines from p. A bin's chunks are scattered over the pool, so the
    // hardware prefetcher cannot follow them as it follows a CSR. Inline asm, so the compiler keeps
    // every line's prefetch: GCC dropped a __builtin_prefetch loop whose trip count is only known
    // at run time.
    static void prefetch_lines(const uint32_t* p, uint32_t lines) {
        const char* c = reinterpret_cast<const char*>(p);
        for (uint32_t i = 0; i < lines; ++i)
            asm volatile("prefetcht0 %0" : : "m"(*(c + size_t(i) * 64)));
    }

    // Prefetches every line of the chunk that ends at (or holds) record r's position.
    void prefetch_chunk(uint32_t r) const {
        const uint32_t cap = cap_of(area_of(r));
        prefetch_lines(base + (((r & pos_mask) - 1) & ~(cap - 1)), cap / 16);
    }

    // Prefetches the tail chunk of bin (range, token), where for_each_chunk starts.
    void prefetch_bin(size_t range, size_t token) const {
        const uint32_t r = bins[range * 32 + token];
        if (r)
            prefetch_chunk(r);
    }

    // Calls slice(packed, n) for each chunk of bin (range, token), from its tail to its first
    // chunk, prefetching each chunk's predecessor first.
    template <class Slice>
    void for_each_chunk(size_t range, size_t token, Slice&& slice) const {
        uint32_t r = bins[range * 32 + token];
        if (!r)
            return;
        for (bool tail = true;; tail = false) {
            const uint32_t a = area_of(r), cap = cap_of(a), pos = r & pos_mask;
            const uint32_t low = pos & (cap - 1), n = tail && low ? low : cap;
            const uint32_t before = links.data()[link_at((pos - 1) & ~(cap - 1), a)];
            if (before)
                prefetch_chunk(before);
            slice(static_cast<const uint32_t*>(base + (pos - n)), size_t(n));
            if (!before)
                break;
            r = before;
        }
    }

private:
    // Takes a new chunk for bin r: area first[token] for an empty bin, else the next area up to
    // last[token]. An area whose block is used up takes the pool's next block.
    void grow(uint32_t& r, size_t token) {
        const uint32_t a =
            r ? std::min<uint32_t>(area_of(r) + 1, std::max<uint32_t>(last[token], area_of(r)))
              : first[token];
        uint32_t c = cursor[a];
        if (c == limit[a]) [[unlikely]] {
            c = take_block();
            limit[a] = c + uint32_t(kBlockLines * 16);
        }
        cursor[a] = c + cap_of(a);
        links.data()[link_at(c, a)] = r;
        r = (a << pos_bits) | c;
    }

    // Appends one block to the pool; returns its first slot.
    uint32_t take_block() {
        const size_t at = pool.extend(kBlockLines);
        links.extend(kBlockLines);
        if ((at + kBlockLines) * 16 > pos_mask)
            throw std::length_error("bin pool exceeds 2^30 slots");
        base = pool.data()->packed;
        return uint32_t(at * 16);
    }
};

using packed_bins_sources = std::vector<const packed_score_bins*>;
// Reduces one document range of the workers' bins with the fused update
// (kernels/reduce/fused_update.hpp), where one state per document holds its integer sum, the
// current token's maximum and its stamp. The range's documents go to the buffered top-k
// (offer_buffered): `top` is the worker's buffer, which finish_buffered_topk turns into the heap.
// With scratch.shifted, the missing-token fill's integer shifts are added. passes 2: the two-pass
// kernels instead (per-token maxima, then sums; Section 7.3's comparison), same results.
range_join_counts bins_range_topk(const packed_bins_sources&,
                                  size_t range,
                                  size_t docs,
                                  size_t k,
                                  std::vector<grouped_candidate>& top,
                                  partitioned_reduce_scratch&,
                                  unsigned passes = 1);
}  // namespace mars::search::detail
