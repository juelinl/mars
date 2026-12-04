#pragma once
// Per-query trace: each stage's wall time and reads, sub-stage timers when detailed
// (MARS_DISK_PROFILE), and the traced ID lists. A stage records into its entry with a span:
//
//     { trace::span s(t, trace::stage::doc_filter); ... }
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace mars::trace {
// The query's stages in order: preparation, routing, the IVF scan and the reduction (together
// the selection), refinement on the flat one-bit records, reranking on the residuals.
enum class stage : uint8_t {
    query_prep,
    routing,
    ivf_scan,
    reduce,
    doc_filter,
    rerank
};
inline constexpr size_t stage_count = 6;
const char* stage_name(stage s);

struct stage_record {
    double ms = 0;  // wall time in the stage
    // Summed worker time in the stage's reads. It overlaps compute, so it does not add to ms.
    double fetch_ms = 0;
    double submit_ms = 0;   // cross-query pipeline: time submitting the stage's reads
    double blocked_ms = 0;  // summed idle worker time with none of the stage's reads completed
    size_t reads = 0;       // reads issued, after merging
    size_t bytes = 0;       // bytes read
    // Documents the stage scored: the candidates in doc_filter, the shortlist in rerank.
    size_t items = 0;
};

// The audit of progressive reranking (--progressive-audit). Per shortlisted document: its score
// bounds from the high plane, the decision (0: out; 1: low plane read and rescored;
// 2: certainly in, kept its estimate) and its full 8-bit score.
struct progressive_audit {
    std::vector<size_t> docs;
    std::vector<float> lo, hi, exact8;
    std::vector<uint8_t> decision;
    // The thresholds: k-th largest lower bound, (k+1)-th largest upper bound, m-th largest
    // lower bound.
    float tau_k = 0, above_k = 0, tau_m = 0;
    size_t k = 0, m = 0;
};

// --rerank-calibrate: the shortlisted documents in the calibration window, best first by one-bit
// score, with their one-bit score R, 8-bit score S and variance V (search::adaptive_cut).
struct rerank_calibration {
    std::vector<float> r, s, v;
};

struct query_trace {
    std::array<stage_record, stage_count> stages{};

    stage_record& operator[](stage s) { return stages[size_t(s)]; }

    const stage_record& operator[](stage s) const { return stages[size_t(s)]; }

    // Sub-stage timers, recorded only when detailed: (name, ms) in order.
    bool detailed = false;
    std::vector<std::pair<const char*, double>> details;

    void detail(const char* name, double ms) {
        if (detailed)
            details.emplace_back(name, ms);
    }

    size_t shortlist_bytes = 0;  // the shortlist's residual bytes, before page rounding
    std::vector<size_t> shortlist_ids, candidate_ids;  // traced (MARS_DISK_TRACE, _CANDIDATE_TRACE)
    std::vector<std::vector<size_t>> cluster_routes;   // per query token (MARS_DISK_CLUSTER_TRACE)
    progressive_audit progressive;                     // --progressive-audit
    rerank_calibration calibration;                    // --rerank-calibrate
    // Time from query preparation through the reduction: finding the candidates.
    double discovery_ms() const;
};

// Adds the wall time from construction to destruction to a stage's entry.
class span {
public:
    span(query_trace& t, stage s) : record_(t[s]), start_(std::chrono::steady_clock::now()) {}

    ~span() {
        record_.ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_)
                .count();
    }

    span(const span&) = delete;
    span& operator=(const span&) = delete;

private:
    stage_record& record_;
    std::chrono::steady_clock::time_point start_;
};

// Appends JSON object members to `out`, each preceded by a comma: "stages":{...}, the detail
// timers, and flat per-query summary keys (discovery_ms, refine_ms, wait_ms, flat_*, ...).
void write_json_fields(std::string& out, const query_trace& t);
}  // namespace mars::trace
