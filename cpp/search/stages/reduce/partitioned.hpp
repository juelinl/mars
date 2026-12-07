#pragma once
// The partitioned reduction's shared parts: the scan's kept per-token scores sit in per-(document
// range, query token) bins (bins.hpp) and are reduced range by range into each worker's best
// candidates. Here: the growable buffer the bins use, the per-range scratch, and the buffered
// top-k.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include "search/query_tokens.hpp"
#include "search/stages/ivf_scan/candidates.hpp"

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

// What one range's reduce saw: entries read, documents with a score, and unique (document,
// query token) pairs.
struct range_join_counts {
    size_t entries = 0, documents = 0, unique_pairs = 0;
};

// Direct-address arrays sized to one range. Every element is zero between calls.
struct partitioned_reduce_scratch {
    std::vector<int> documents;  // offsets the kernels write, plus SIMD slack
    // bins16 (bins_range_topk): one packed state per document (its sum, the current token's
    // maximum and its stamp; kernels/reduce/fused_update.hpp), 0 between ranges. 64-bit states,
    // or 32-bit ones (fused_update32) when the scan's scores are exact integers within
    // score_bound <= 1023 and every sum fits 16 bits (bins.cpp).
    std::vector<uint64_t> state;
    std::vector<uint32_t> state32;
    // The largest score any bin entry can carry, exact (the scan sets it per query: 7 x dim for
    // the 4-bit query).
    int32_t score_bound = 65535;
    // false: always the 64-bit state (tests compare the two).
    bool allow_state32 = true;
    // bins16's buffered top-k: the worker's top is an unsorted buffer of the documents whose sum
    // is >= threshold, the k-th best sum so far (-inf until k are kept). finish_buffered_topk
    // turns it into the heap.
    float threshold = -std::numeric_limits<float>::infinity();
    // shifted: the missing-token fill. Each query token's
    // maxima are shifted by shift[q] before summing, and a document's sum starts from shift_base,
    // so the reduce keeps the best documents by the filled-in score (leaf_owned_scan.cpp).
    bool shifted = false;
    float shift[kMaxQueryTokens] = {};  // per query token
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

}  // namespace mars::search::detail
