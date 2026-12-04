// The binned regroup's bins (bins.hpp) and its reduce of one document range.
#include "search/stages/reduce/bins.hpp"
#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include "kernels/reduce/fused_update.hpp"
#include "kernels/reduce/max_update.hpp"

namespace mars::search::detail {
void packed_score_bins::reset(size_t docs, unsigned range_shift) {
    // The previous query's stored entries per routed token enter the running rho.
    if (routed_total > 0)
        rho += (double(stored) / double(routed_total) - rho) * rho_weight;
    routed_total = 0;
    if (counting)
        sums.fill(0), kept.fill(0);
    if (range_shift > 16)
        throw std::invalid_argument("bin range shift exceeds 16 (16-bit range offsets)");
    shift = range_shift;
    ranges = (docs + (size_t(1) << shift) - 1) >> shift;
    pool.clear();
    links.clear();
    cursor.fill(0);
    limit.fill(0);
    first.fill(0);
    last.fill(uint8_t(kAreas - 1));
    bins.assign(ranges * 32, 0);
    stored = 0;
}

void packed_score_bins::plan_chunks(const int64_t* routed, int workers) {
    if (workers < 1)
        throw std::invalid_argument("plan_chunks: workers must be >= 1");
    int64_t total = 0;
    for (size_t q = 0; q < 32; ++q) {
        if (routed[q] < 0)
            throw std::invalid_argument("plan_chunks: negative routed tokens");
        total += routed[q];
    }
    routed_total = total / workers;  // this worker's share, for rho
    const double spread = double(workers) * double(std::max<size_t>(ranges, 1));
    for (size_t q = 0; q < 32; ++q) {
        const bool dense = rho * double(routed[q]) / spread >= dense_entries;
        first[q] = dense ? 2 : 0;
        last[q] = dense ? 2 : kAreas - 1;
    }
}

namespace {
// Two passes per range and query token (--reduce-passes 2; Section 7.3): the per-token maxima
// (max_update_packed over the token's chunks), then their sums (sum_and_clear). Same documents,
// sums and pairs as the fused pass.
range_join_counts bins_range_topk_two_pass(const packed_bins_sources& sources,
                                           size_t range,
                                           size_t docs,
                                           size_t k,
                                           std::vector<grouped_candidate>& top,
                                           partitioned_reduce_scratch& scratch) {
    range_join_counts counts;
    const unsigned shift = sources.front()->shift;
    const size_t lo = range << shift;
    if (lo >= docs)
        return counts;
    const size_t width = size_t(1) << shift;
    if (scratch.maxima.size() < width) {
        scratch.maxima.assign(width, 0);
        scratch.sums.assign(width, 0);
    }
    if (scratch.token_docs.size() < width + 16)
        scratch.token_docs.resize(width + 16);
    if (scratch.documents.size() < width + 16)
        scratch.documents.resize(width + 16);
    float* maxima = scratch.maxima.data();
    float* sums = scratch.sums.data();
    int* token_docs = scratch.token_docs.data();
    int* documents = scratch.documents.data();
    size_t n_docs = 0;
    for (size_t q = 0; q < 32; ++q) {
        if (q + 1 < 32)
            for (const auto* source : sources)
                source->prefetch_bin(range, q + 1);
        size_t touched = 0;
        for (const auto* source : sources)
            source->for_each_chunk(range, q, [&](const uint32_t* packed, size_t n) {
                counts.entries += n;
                touched +=
                    kernels::reduce::max_update_packed(packed, n, maxima, token_docs + touched);
            });
        counts.unique_pairs += touched;
        n_docs += scratch.shifted ? kernels::reduce::sum_and_clear_shifted(token_docs,
                                                                           touched,
                                                                           maxima,
                                                                           sums,
                                                                           documents + n_docs,
                                                                           scratch.shift[q],
                                                                           scratch.shift_base)
                                  : kernels::reduce::sum_and_clear(
                                        token_docs, touched, maxima, sums, documents + n_docs);
    }
    counts.documents = n_docs;
    const auto take2 = [sums](int offset) {
        const float score = sums[offset];
        sums[offset] = 0;
        return score;
    };
#ifdef MARS_REDUCE_AVX512
    const auto take2_16 = [sums](__m512i at) {
        const __m512 v = _mm512_i32gather_ps(at, sums, 4);
        _mm512_i32scatter_ps(sums, at, _mm512_setzero_ps(), 4);
        return v;
    };
#else
    const std::nullptr_t take2_16 = nullptr;
#endif
    offer_buffered(documents, n_docs, lo, k, top, scratch, take2, take2_16);
    return counts;
}

// The 32-bit state's base (fused_update32), or -1 when the 64-bit state must be used: every score
// must be exact and <= 1023, every fill shift within [-(bound / 2 + 1), 0] (the fill subtracts half
// a token's mean kept score, rounded), and every sum within 16 bits. The base keeps sums >= 0.
int64_t state32_base(const partitioned_reduce_scratch& scratch, const int32_t* add) {
    const int64_t bound = scratch.score_bound;
    if (!scratch.allow_state32 || bound < 1 || bound > 1023)
        return -1;
    int64_t base = 0;
    if (scratch.shifted) {
        for (size_t q = 0; q < 32; ++q)
            if (add[q] < -(bound / 2 + 1) || add[q] > 0)
                return -1;
        base = 32 * (bound / 2 + 1);
    }
    return base + 32 * bound < 65536 ? base : -1;
}

}  // namespace

// One pass per range (kernels/reduce/fused_update.hpp). Each document's state, which holds its
// integer sum and the current token's maximum and stamp, takes one gather and one scatter per
// entry. Tokens go in ascending order, and the next token's tail chunks are prefetched while this
// token's are reduced. The sums are exact integers, so the documents (in first-touch order), sums
// and pairs are those of per-token maxima summed in token order. When the scores and sums fit
// (state32_base), the states are 32-bit (fused_update32): half the state memory and one gather and
// scatter per 16 entries instead of two; the sums read out equal the 64-bit kernel's.
range_join_counts bins_range_topk(const packed_bins_sources& sources,
                                  size_t range,
                                  size_t docs,
                                  size_t k,
                                  std::vector<grouped_candidate>& top,
                                  partitioned_reduce_scratch& scratch,
                                  unsigned passes) {
    range_join_counts counts;
    if (sources.empty())
        return counts;
    if (passes == 2)
        return bins_range_topk_two_pass(sources, range, docs, k, top, scratch);
    const unsigned shift = sources.front()->shift;
    const size_t lo = range << shift;
    if (lo >= docs)
        return counts;
    const size_t width = size_t(1) << shift;
    if (scratch.documents.size() < width + 16)
        scratch.documents.resize(width + 16);
    int* documents = scratch.documents.data();
    // The fill's shifts are integers (fill_missing_shifts rounds them) and its base is 2^19, so the
    // sums stay exact.
    int32_t add[32] = {}, base = 0;
    if (scratch.shifted) {
        base = int32_t(scratch.shift_base);
        for (size_t q = 0; q < 32; ++q)
            add[q] = int32_t(scratch.shift[q]);
        for (size_t q = 0; q < 32; ++q)
            if (float(add[q]) != scratch.shift[q])
                throw std::logic_error("fused reduce: the fill's shifts must be integers");
    }
    size_t n_docs = 0, pairs = 0;
    if (const int64_t base32 = state32_base(scratch, add); base32 >= 0) {
        if (scratch.state32.size() < width)
            scratch.state32.assign(width, 0);
        uint32_t* state = scratch.state32.data();
        for (size_t q = 0; q < 32; ++q) {
            if (q + 1 < 32)
                for (const auto* source : sources)
                    source->prefetch_bin(range, q + 1);
            for (const auto* source : sources)
                source->for_each_chunk(range, q, [&](const uint32_t* packed, size_t n) {
                    counts.entries += n;
                    n_docs += kernels::reduce::fused_update32(packed,
                                                              n,
                                                              state,
                                                              uint32_t(q),
                                                              add[q],
                                                              uint32_t(base32),
                                                              documents + n_docs,
                                                              pairs);
                });
        }
        counts.unique_pairs = pairs;
        counts.documents = n_docs;
        // A sum reads out as the 64-bit kernel's: its low 16 bits - base32 + base.
        const int32_t out = base - int32_t(base32);
        const auto take = [state, out](int offset) {
            const float score = float(int32_t(state[offset] & 0xffff) + out);
            state[offset] = 0;
            return score;
        };
#ifdef MARS_REDUCE_AVX512
        // 16 documents' sums at once, clearing their states: one 16-lane gather and scatter.
        const auto take16 = [state, out](__m512i at) {
            int* table = reinterpret_cast<int*>(state);
            const __m512i s = _mm512_i32gather_epi32(at, table, 4);
            _mm512_i32scatter_epi32(table, at, _mm512_setzero_si512(), 4);
            return _mm512_cvtepi32_ps(_mm512_add_epi32(
                _mm512_and_si512(s, _mm512_set1_epi32(0xffff)), _mm512_set1_epi32(out)));
        };
#else
        const std::nullptr_t take16 = nullptr;
#endif
        offer_buffered(documents, n_docs, lo, k, top, scratch, take, take16);
        return counts;
    }
    if (scratch.state.size() < width)
        scratch.state.assign(width, 0);
    uint64_t* state = scratch.state.data();
    for (size_t q = 0; q < 32; ++q) {
        if (q + 1 < 32)
            for (const auto* source : sources)
                source->prefetch_bin(range, q + 1);
        for (const auto* source : sources)
            source->for_each_chunk(range, q, [&](const uint32_t* packed, size_t n) {
                counts.entries += n;
                n_docs += kernels::reduce::fused_update(
                    packed, n, state, uint32_t(q + 1), add[q], base, documents + n_docs, pairs);
            });
    }
    counts.unique_pairs = pairs;
    counts.documents = n_docs;
    const auto take = [state](int offset) {
        const float score = kernels::reduce::fused_sum(state[offset]);
        state[offset] = 0;
        return score;
    };
#ifdef MARS_REDUCE_AVX512
    // 16 documents' sums at once (fused_sum), clearing their states: gather the 64-bit states at
    // the 16 offsets (two 8-lane gathers), scatter zeros to the same places, keep each state's low
    // 32-bit word (the even words, which permutex2var picks from both halves) and convert those
    // integer sums to float.
    const auto take16 = [state](__m512i at) {
        long long* table = reinterpret_cast<long long*>(state);
        const __m256i lo8 = _mm512_castsi512_si256(at), hi8 = _mm512_extracti64x4_epi64(at, 1);
        const __m512i a = _mm512_i32gather_epi64(lo8, table, 8),
                      b = _mm512_i32gather_epi64(hi8, table, 8);
        _mm512_i32scatter_epi64(table, lo8, _mm512_setzero_si512(), 8);
        _mm512_i32scatter_epi64(table, hi8, _mm512_setzero_si512(), 8);
        const __m512i even =
            _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        return _mm512_cvtepi32_ps(_mm512_permutex2var_epi32(a, even, b));
    };
#else
    const std::nullptr_t take16 = nullptr;
#endif
    offer_buffered(documents, n_docs, lo, k, top, scratch, take, take16);
    return counts;
}
}  // namespace mars::search::detail
