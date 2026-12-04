#pragma once
// Candidate and timing types shared by the bucket-owned scan and its reduces.
#include "kernels/query_luts.hpp"
#include "kernels/scan/bucket_tile_avx512.hpp"
#include "search/stages/ivf_scan/scan_plan.hpp"

#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>
#include "core/query.hpp"
#include "core/rabitq/highacc_fastscan.hpp"
#include "core/rabitq/lut.hpp"
#include "kernels/fastscan/fastscan_avx512.hpp"

namespace mars::search {
// A document and its selection score (the sum over query tokens of its best scan score).
struct grouped_candidate {
    int doc_id;
    float score;
};

// The candidates' order: higher score first, ties by lower document ID (deterministic results).
inline bool grouped_better(const grouped_candidate& a, const grouped_candidate& b) {
    return a.score != b.score ? a.score > b.score : a.doc_id < b.doc_id;
}

// Timers of one scan in milliseconds: *_ms are elapsed, *_work_ms are summed over the workers.
struct grouped_scan_timing {
    double prepare_ms = 0, scan_ms = 0, reduce_ms = 0;
    double lut_ms = 0, scan_work_ms = 0, accumulate_work_ms = 0, topk_work_ms = 0;
    // Parts of scan_work_ms: the scan kernels, and the regroup of their output (the local merge).
    double score_work_ms = 0, regroup_work_ms = 0;
    double merge_ms = 0;  // part of reduce_ms: the serial merge of the workers' top-k lists
};
}  // namespace mars::search
