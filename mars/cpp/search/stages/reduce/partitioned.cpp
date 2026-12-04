// The csr regroup's build and range reduce (partitioned.hpp).
#include "search/stages/reduce/partitioned.hpp"
#include <algorithm>
#include <stdexcept>

namespace mars::search::detail {
void partitioned_score_runs::reset(size_t docs, unsigned range_shift) {
    if (range_shift > 16)
        throw std::invalid_argument(
            "partitioned reduction: range shift exceeds 16 (16-bit range offsets)");
    shift = range_shift;
    ranges = (docs + (size_t(1) << shift) - 1) >> shift;
    ids.clear();
    scores.clear();
    run_tokens.clear();
    run_begins.clear();
    run_ends.clear();
    offsets.assign(ranges * 32 + 1, 0);
    stored = 0;
}

void partitioned_score_runs::append(size_t q, token_score_run& run) {
    if (run.empty())
        return;
    const size_t at = reserve(run.size());
    std::copy(run.ids.begin(), run.ids.end(), ids.data() + at);
    std::copy(run.scores.begin(), run.scores.end(), scores.data() + at);
    close_run(q, at, at + run.size());
    run.clear();
}

void partitioned_score_runs::build() {
    // Runs are sorted by document id, so each run is a sequence of segments, one per document
    // range: count and copy per segment, not per entry.
    std::fill(offsets.begin(), offsets.end(), 0);
    const int* in_ids = ids.data();
    const float* in_scores = scores.data();
    auto for_each_segment = [&](auto&& visit) {
        for (size_t r = 0; r < run_tokens.size(); ++r) {
            const size_t q = run_tokens[r], end = run_ends[r];
            for (size_t j = run_begins[r]; j < end;) {
                const size_t range = size_t(in_ids[j]) >> shift;
                size_t stop = j + 1;
                while (stop < end && (size_t(in_ids[stop]) >> shift) == range)
                    ++stop;
                visit(range * 32 + q, j, stop);
                j = stop;
            }
        }
    };
    for_each_segment([&](size_t slot, size_t j, size_t stop) { offsets[slot] += stop - j; });
    size_t total = 0;
    for (auto& slot : offsets) {
        const size_t n = slot;
        slot = total;
        total += n;
    }
    csr_ids.clear();
    csr_scores.clear();
    csr_ids.extend(total);
    csr_scores.extend(total);
    uint16_t* out_ids = csr_ids.data();
    float* out_scores = csr_scores.data();
    // offsets[slot] advances to the slot's end while scattering; shift back after.
    for_each_segment([&](size_t slot, size_t j, size_t stop) {
        auto& cursor = offsets[slot];
        const int lo = int((slot / 32) << shift);
        for (size_t i = j; i < stop; ++i)
            out_ids[cursor + i - j] = uint16_t(in_ids[i] - lo);
        std::copy(in_scores + j, in_scores + stop, out_scores + cursor);
        cursor += stop - j;
    });
    for (size_t slot = offsets.size() - 1; slot > 0; --slot)
        offsets[slot] = offsets[slot - 1];
    offsets[0] = 0;
}

size_t partitioned_score_runs::capacity_bytes() const {
    return ids.capacity * sizeof(int) + csr_ids.capacity * sizeof(uint16_t) +
           (scores.capacity + csr_scores.capacity) * sizeof(float) +
           run_tokens.capacity() * sizeof(uint32_t) +
           (run_begins.capacity() + run_ends.capacity() + offsets.capacity()) * sizeof(size_t);
}

range_join_counts partitioned_range_topk(const partitioned_sources& sources,
                                         size_t range,
                                         size_t docs,
                                         size_t k,
                                         std::vector<grouped_candidate>& top,
                                         partitioned_reduce_scratch& scratch) {
    if (sources.empty())
        return {};
    return range_topk(
        sources.front()->shift, range, docs, k, top, scratch, [&](size_t q, auto&& slice) {
            const size_t slot = range * 32 + q;
            for (const auto* source : sources) {
                const size_t begin = source->offsets[slot], end = source->offsets[slot + 1];
                slice(
                    source->csr_ids.data() + begin, source->csr_scores.data() + begin, end - begin);
            }
        });
}
}  // namespace mars::search::detail
