#pragma once
// The partitioned reduction (MARS_IVF_REDUCE=partitioned, mars_search --reduce partitioned, the
// default). The scan's kept per-token scores are regrouped by document range (the csr regroup
// here, or bins16 in bins.hpp) and reduced range by range with direct-address arrays into each
// worker's best candidates.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include "kernels/reduce/max_update.hpp"
#include "search/stages/ivf_scan/candidates.hpp"
#include "search/stages/reduce/sorted_merge.hpp"

namespace mars::search::detail {
// A growable buffer of trivially copyable values that never initializes new elements. clear()
// keeps the capacity.
template <class T>
struct pod_buffer {
    std::unique_ptr<T[]> storage;
    size_t size = 0, capacity = 0;

    T* data() { return storage.get(); }

    const T* data() const { return storage.get(); }

    // Appends count uninitialized elements; returns the first one's index.
    size_t extend(size_t count) {
        if (size + count > capacity) {
            const size_t next = std::max(size + count, capacity * 2);
            auto grown = std::make_unique_for_overwrite<T[]>(next);
            if (size)
                std::memcpy(grown.get(), storage.get(), size * sizeof(T));
            storage = std::move(grown);
            capacity = next;
        }
        const size_t at = size;
        size += count;
        return at;
    }

    void clear() { size = 0; }

    // Drops the elements from n on; the capacity is kept.
    void shrink(size_t n) { size = std::min(size, n); }
};

// The csr regroup. During the scan a worker writes each bucket's per-token scores into one
// reusable arena; the scan kernel packs a tile's runs and trims the rest of its reservation. After
// the scan, build() counts the entries per (document range, query token) and scatters the arena
// into CSR order keyed by (range, token), so each range reads contiguous slices without
// searching. Ranges are fixed power-of-two slices of the document id space, at most 2^16
// documents, so the CSR stores each document as its 16-bit offset in its range (6 instead of 8
// bytes per entry).
struct partitioned_score_runs {
    pod_buffer<int> ids;  // the arena
    pod_buffer<float> scores;
    // The arena's runs: each one's query token and its slots [begin, end).
    std::vector<uint32_t> run_tokens;
    std::vector<size_t> run_begins, run_ends;
    // CSR offsets per (range, token) after build(), plus a final sentinel.
    std::vector<size_t> offsets;
    pod_buffer<uint16_t> csr_ids;  // document - range start
    pod_buffer<float> csr_scores;
    unsigned shift = 16;
    size_t ranges = 0, stored = 0;
    // Empties the runs for `docs` documents in ranges of 2^range_shift documents.
    void reset(size_t docs, unsigned range_shift);

    // Reserves count slots in both arena arrays; returns the first slot.
    size_t reserve(size_t count) {
        ids.extend(count);
        return scores.extend(count);
    }

    // Releases the arena slots from `end` on; `end` lies within the last reservation.
    void trim(size_t end) {
        ids.shrink(end);
        scores.shrink(end);
    }

    // Records slots [begin, end) as a run of query token q.
    void close_run(size_t q, size_t begin, size_t end) {
        if (begin == end)
            return;
        run_tokens.push_back(uint32_t(q));
        run_begins.push_back(begin);
        run_ends.push_back(end);
        stored += end - begin;
    }

    // Copies one sorted run (reference path and tests).
    void append(size_t q, token_score_run& run);
    void build();  // the CSR from the runs (see above)

    size_t entries() const { return stored; }

    size_t capacity_bytes() const;
};

using partitioned_sources = std::vector<const partitioned_score_runs*>;

// What one range's reduce saw: entries read, documents with a score, and unique (document,
// query token) pairs.
struct range_join_counts {
    size_t entries = 0, documents = 0, unique_pairs = 0;
};

// Direct-address arrays sized to one range. Every element is zero between calls.
struct partitioned_reduce_scratch {
    std::vector<float> maxima, sums;         // csr (partitioned_range_topk)
    std::vector<int> token_docs, documents;  // offsets the kernels write, plus SIMD slack
    // bins16 (bins_range_topk): one packed state per document (its sum, the current token's
    // maximum and its stamp; kernels/reduce/fused_update.hpp), 0 between ranges. 64-bit states,
    // or 32-bit ones (fused_update32) when the scan's scores are exact integers within
    // score_bound <= 1023 and every sum fits 16 bits (bins.cpp).
    std::vector<uint64_t> state;
    std::vector<uint32_t> state32;
    // The largest score any bins16 entry can carry, exact (the scan sets it per query: 7 x dim for
    // the 4-bit query in one unit, ceil(dim / 2) for the 1-bit query); 65535 when scores are scaled.
    int32_t score_bound = 65535;
    // ivf_settings::reduce_state: false = always the 64-bit state (the ablation).
    bool allow_state32 = true;
    // bins16's buffered top-k: the worker's top is an unsorted buffer of the documents whose sum
    // is >= threshold, the k-th best sum so far (-inf until k are kept). finish_buffered_topk
    // turns it into the heap.
    float threshold = -std::numeric_limits<float>::infinity();
    // shifted (bins16, ivf_settings::fill_missing): the missing-token fill. Each query token's
    // maxima are shifted by shift[q] before summing, and a document's sum starts from shift_base,
    // so the reduce keeps the best documents by the filled-in score (bucket_owned_scan.cpp).
    bool shifted = false;
    float shift[32] = {};
    float shift_base = 0;
};

// Offers one range's documents to the buffered top-k (partitioned_reduce_scratch::threshold).
// `documents` holds their offsets in first-contribution order; take(offset) returns a document's
// sum and clears it. A document below the threshold cannot enter the top k, since k kept
// documents beat it. One at or above it is appended, ties too, so the document-id tie-break
// decides as a heap would. At 2k entries the buffer is cut to its best k (nth_element, linear)
// and the threshold rises to the k-th best sum. With take16 (AVX-512: 16 offsets' sums, cleared),
// 16 sums at a time are compared with the threshold as it stands, and only the lanes at or above
// it take the step above, in order. The threshold only rises, so a lane below it would be skipped
// at any later point of the 16: the buffer and threshold match one document at a time.
template <class Take, class Take16>
void offer_buffered(const int* documents,
                    size_t count,
                    size_t lo,
                    size_t k,
                    std::vector<grouped_candidate>& top,
                    partitioned_reduce_scratch& scratch,
                    Take&& take,
                    [[maybe_unused]] Take16&& take16) {
    float threshold = scratch.threshold;
    const auto better = [](const grouped_candidate& a, const grouped_candidate& b) {
        return grouped_better(a, b);
    };
    const auto offer = [&](int offset, float score) {
        if (score < threshold)
            return;
        top.push_back({int(lo) + offset, score});
        if (top.size() >= 2 * k) {
            std::nth_element(top.begin(), top.begin() + std::ptrdiff_t(k - 1), top.end(), better);
            threshold = top[k - 1].score;
            top.resize(k);
        }
    };
    size_t i = 0;
#ifdef MARS_REDUCE_AVX512
    if constexpr (!std::is_same_v<std::decay_t<Take16>, std::nullptr_t>) {
        alignas(64) float scores[16];
        alignas(64) int offsets[16];
        for (; i + 16 <= count; i += 16) {
            const __m512i at = _mm512_loadu_si512(documents + i);  // 16 offsets (contiguous)
            const __m512 sums = take16(at);                        // their sums, cleared
            if (!k)
                continue;
            // One bit per lane: the sum is at or above the threshold, compared 16 at once.
            const __mmask16 above = _mm512_cmp_ps_mask(sums, _mm512_set1_ps(threshold), _CMP_GE_OQ);
            if (!above)
                continue;  // common once the threshold has risen: no scalar work for these 16
            // Compress store: the lanes with a set bit, packed in lane order, so offer() sees them
            // in order.
            _mm512_mask_compressstoreu_ps(scores, above, sums);
            _mm512_mask_compressstoreu_epi32(offsets, above, at);
            for (int j = 0, n = __builtin_popcount(above); j < n; ++j)
                offer(offsets[j], scores[j]);
        }
    }
#endif
    for (; i < count; ++i) {
        const float score = take(documents[i]);
        if (k)
            offer(documents[i], score);
    }
    scratch.threshold = threshold;
}

// Reduces one range into `top`, a bounded heap (grouped_better) kept across the ranges a thread
// handles. slices(q, slice) calls slice(ids, scores, n) for each slice of query token q, in any
// order, since per-token maxima do not depend on order. Sums are added in ascending token order,
// so the scores are bit-identical whatever the slices' order. partitioned_range_topk runs it on the
// CSR.
template <class Slices>
range_join_counts range_topk(unsigned shift,
                             size_t range,
                             size_t docs,
                             size_t k,
                             std::vector<grouped_candidate>& top,
                             partitioned_reduce_scratch& scratch,
                             Slices&& slices) {
    range_join_counts counts;
    const size_t lo = range << shift;
    if (lo >= docs)
        return counts;
    const size_t width = size_t(1) << shift;
    if (scratch.maxima.size() < width) {
        scratch.maxima.assign(width, 0);
        scratch.sums.assign(width, 0);
    }
    // Offsets written by the kernels (kernels/reduce/max_update.hpp): at most one per slot, plus
    // SIMD slack.
    if (scratch.token_docs.size() < width + 16)
        scratch.token_docs.resize(width + 16);
    if (scratch.documents.size() < width + 16)
        scratch.documents.resize(width + 16);
    float* maxima = scratch.maxima.data();
    float* sums = scratch.sums.data();
    int* token_docs = scratch.token_docs.data();
    int* documents = scratch.documents.data();
    size_t document_count = 0;
    // Per-token maxima, which do not depend on order, then sums in ascending token order, so the
    // scores do not depend on how the scan split its work.
    for (size_t q = 0; q < 32; ++q) {
        size_t touched = 0;
        slices(q, [&](const uint16_t* ids, const float* scores, size_t n) {
            counts.entries += n;
            touched += kernels::reduce::max_update(ids, scores, n, 0, maxima, token_docs + touched);
        });
        counts.unique_pairs += touched;
        document_count += kernels::reduce::sum_and_clear(
            token_docs, touched, maxima, sums, documents + document_count);
    }
    counts.documents = document_count;
    // A lambda, not the function pointer, so the heap's comparisons inline.
    const auto better = [](const grouped_candidate& a, const grouped_candidate& b) {
        return grouped_better(a, b);
    };
    for (size_t i = 0; i < document_count; ++i) {
        const int offset = documents[i];
        const grouped_candidate item{int(lo) + offset, sums[offset]};
        sums[offset] = 0;
        if (!k)
            continue;
        if (top.size() < k) {
            top.push_back(item);
            std::push_heap(top.begin(), top.end(), better);
        } else if (item.score >= top.front().score && better(item, top.front())) {
            // A full heap rejects most documents on the score alone; equal scores go to the
            // tie-break.
            std::pop_heap(top.begin(), top.end(), better);
            top.back() = item;
            std::push_heap(top.begin(), top.end(), better);
        }
    }
    return counts;
}

// Ends the buffered top-k after a worker's last range: the buffer's best k as a heap
// (grouped_better), the same state the heap path leaves.
inline void finish_buffered_topk(std::vector<grouped_candidate>& top, size_t k) {
    const auto better = [](const grouped_candidate& a, const grouped_candidate& b) {
        return grouped_better(a, b);
    };
    if (top.size() > k) {
        std::nth_element(
            top.begin(), top.begin() + std::ptrdiff_t(k ? k - 1 : 0), top.end(), better);
        top.resize(k);
    }
    std::make_heap(top.begin(), top.end(), better);
}

// Reduces one range of the workers' CSRs (range_topk).
range_join_counts partitioned_range_topk(const partitioned_sources&,
                                         size_t range,
                                         size_t docs,
                                         size_t k,
                                         std::vector<grouped_candidate>& top,
                                         partitioned_reduce_scratch&);
}  // namespace mars::search::detail
