#pragma once
// Per-query trace: each stage's wall time and reads, sub-stage timers when detailed
// (MARS_DISK_PROFILE), and the traced ID lists. A stage records into its entry with a span:
//
//     { trace::span s(t, trace::stage::kDocFilter); ... }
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
    kQueryPrep,
    kRouting,
    kIvfScan,
    kReduce,
    kDocFilter,
    kRerank
};
inline constexpr size_t kStageCount = 6;
const char* stage_name(stage stage_id);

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

// Fitting gamma (mars_tune): the shortlisted documents in the calibration window, best first by one-bit
// score, with their one-bit score R, 8-bit score S and variance V (search::adaptive_cut).
struct rerank_calibration {
    std::vector<float> one_bit_scores, exact_scores, variances;  // R, S and V
};

struct query_trace {
    std::array<stage_record, kStageCount> stages{};

    stage_record& operator[](stage stage_id) { return stages[size_t(stage_id)]; }

    const stage_record& operator[](stage stage_id) const { return stages[size_t(stage_id)]; }

    // Sub-stage timers, recorded only when detailed: (name, ms) in order.
    bool detailed = false;
    std::vector<std::pair<const char*, double>> details;

    void detail(const char* name, double ms) {
        if (detailed)
            details.emplace_back(name, ms);
    }

    size_t shortlist_bytes = 0;         // the shortlist's residual bytes, before page rounding
    std::vector<size_t> shortlist_ids;  // traced (--trace)
    rerank_calibration calibration;     // fitting gamma (mars_tune)
    // Time from query preparation through the reduction: finding the candidates.
    double discovery_ms() const;
};

// Adds the wall time from construction to destruction to a stage's entry.
class span {
public:
    span(query_trace& trace, stage stage_id)
        : record_(trace[stage_id]), start_(std::chrono::steady_clock::now()) {}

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
void write_json_fields(std::string& out, const query_trace& trace);
}  // namespace mars::trace
