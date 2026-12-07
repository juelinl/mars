#pragma once
// The nearest `probes` coarse clusters of one token, in (score, id) order. A selection over all
// coarse clusters is branch-bound, so with many of them it first keeps only the scores <= a threshold,
// taken from 256 sampled scores to leave about twice `probes` survivors, with branchless AVX-512
// compresses. If at least `probes` survive, the exact nearest `probes` are all among them and the
// result equals a selection over every coarse cluster; otherwise it selects over all of them.
#include <immintrin.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace mars::search {
// A coarse cluster and its score (a distance: smaller is nearer).
struct coarse_cluster {
    uint32_t id;
    float score;
};

// coarse_select's reusable buffers, one per worker.
struct coarse_select_scratch {
    std::vector<coarse_cluster> kept;
    std::vector<float> samples;
};

// Writes the nearest min(probes, n) coarse clusters to out[0..), nearest first.
inline void coarse_select(const float* row,
                          size_t n,
                          size_t probes,
                          coarse_select_scratch& scratch,
                          coarse_cluster* out) {
    probes = std::min(probes, n);
    auto& kept = scratch.kept;
    kept.clear();
    if (probes && n >= 16 * probes && n >= 1024) {
        const size_t samples = 256, stride = n / samples;
        scratch.samples.resize(samples);
        for (size_t i = 0; i < samples; ++i)
            scratch.samples[i] = row[i * stride];
        const size_t rank = std::min(samples - 1, (2 * probes * samples + n - 1) / n);
        std::nth_element(
            scratch.samples.begin(), scratch.samples.begin() + rank, scratch.samples.end());
        // Filter 16 coarse clusters per step: ids holds the step's cluster ids c .. c + 15, one per lane.
        const __m512 threshold = _mm512_set1_ps(scratch.samples[rank]);
        kept.resize(n);
        size_t count = 0;
        __m512i ids = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        const __m512i sixteen = _mm512_set1_epi32(16);
        alignas(64) uint32_t id_out[16];
        alignas(64) float score_out[16];
        for (size_t c = 0; c < n; c += 16, ids = _mm512_add_epi32(ids, sixteen)) {
            // The last step reads only the remaining lanes (maskz: the others are 0, not loaded).
            // keep has a bit per valid lane whose score is <= the threshold.
            const __mmask16 valid =
                n - c >= 16 ? __mmask16(0xffff) : __mmask16((1u << (n - c)) - 1);
            const __m512 v = _mm512_maskz_loadu_ps(valid, row + c);
            const __mmask16 keep = _mm512_mask_cmp_ps_mask(valid, v, threshold, _CMP_LE_OQ);
            const unsigned k = unsigned(__builtin_popcount(keep));
            if (!k)
                continue;
            // Register compress and aligned store, since memory compress-stores are slow on Intel
            // cores. maskz_compress packs the kept lanes into lanes 0 .. k - 1 in lane order (zeros
            // above), so the first k entries of id_out and score_out are the kept (id, score)
            // pairs, appended in cluster order.
            _mm512_store_si512(id_out, _mm512_maskz_compress_epi32(keep, ids));
            _mm512_store_ps(score_out, _mm512_maskz_compress_ps(keep, v));
            for (unsigned i = 0; i < k; ++i)
                kept[count + i] = {id_out[i], score_out[i]};
            count += k;
        }
        kept.resize(count >= probes ? count : 0);
    }
    if (kept.empty()) {
        kept.resize(n);
        for (size_t c = 0; c < n; ++c)
            kept[c] = {uint32_t(c), row[c]};
    }
    auto closer = [](const coarse_cluster& a, const coarse_cluster& b) {
        return a.score != b.score ? a.score < b.score : a.id < b.id;
    };
    if (probes < kept.size())
        std::nth_element(kept.begin(), kept.begin() + (probes - 1), kept.end(), closer);
    std::sort(kept.begin(), kept.begin() + probes, closer);
    std::copy(kept.begin(), kept.begin() + probes, out);
}
}  // namespace mars::search
