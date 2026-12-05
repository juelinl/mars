#include "trace/trace.hpp"
#include <fmt/format.h>
#include <iterator>

namespace mars::trace {
using namespace fmt::literals;

const char* stage_name(stage stage_id) {
    static constexpr const char* names[kStageCount] = {
        "query_prep", "ivf_route", "ivf_scan", "merge", "doc_filter", "rerank"};
    return names[size_t(stage_id)];
}

double query_trace::discovery_ms() const {
    return (*this)[stage::kQueryPrep].ms + (*this)[stage::kRouting].ms +
           (*this)[stage::kIvfScan].ms + (*this)[stage::kReduce].ms;
}

void write_json_fields(std::string& out, const query_trace& trace) {
    auto output = std::back_inserter(out);
    out += R"(,"stages":{)";
    for (size_t i = 0; i < kStageCount; ++i) {
        const auto& record = trace.stages[i];
        fmt::format_to(output,
                       R"({comma}"{stage}":{{"ms":{ms:g})",
                       "comma"_a = i ? "," : "",
                       "stage"_a = stage_name(stage(i)),
                       "ms"_a = record.ms);
        if (record.reads || record.fetch_ms || record.submit_ms)
            fmt::format_to(output,
                           R"(,"reads":{reads},"bytes":{bytes},"fetch_ms":{fetch_ms:g},)"
                           R"("submit_ms":{submit_ms:g},"blocked_ms":{blocked_ms:g})",
                           "reads"_a = record.reads,
                           "bytes"_a = record.bytes,
                           "fetch_ms"_a = record.fetch_ms,
                           "submit_ms"_a = record.submit_ms,
                           "blocked_ms"_a = record.blocked_ms);
        if (record.items)
            fmt::format_to(output, R"(,"items":{items})", "items"_a = record.items);
        out += "}";
    }
    fmt::format_to(output,
                   R"(}},"profile_enabled":{detailed})",
                   "detailed"_a = trace.detailed ? "true" : "false");
    for (const auto& [name, ms] : trace.details)
        fmt::format_to(output, R"(,"{name}":{ms:g})", "name"_a = name, "ms"_a = ms);
    // Flat summary keys, derived from the stage records.
    const auto& flat = trace[stage::kDocFilter];
    const auto& residual = trace[stage::kRerank];
    fmt::format_to(output,
                   R"(,"discovery_ms":{discovery_ms:g},"refine_ms":{refine_ms:g},)"
                   R"("wait_ms":{wait_ms:g},"flat_fetch_ms":{flat_fetch_ms:g},)"
                   R"("flat_reads":{flat_reads},"flat_bytes":{flat_bytes},)"
                   R"("fetch_requests":{fetch_requests},"request_bytes":{request_bytes},)"
                   R"("read_work_ms":{read_work_ms:g},"submit_ms":{submit_ms:g},)"
                   R"("documents_read":{documents_read},"logical_bytes":{shortlist_bytes},)"
                   R"("shortlist_bytes":{shortlist_bytes})",
                   "discovery_ms"_a = trace.discovery_ms(),
                   "refine_ms"_a = flat.ms,
                   "wait_ms"_a = residual.ms,
                   "flat_fetch_ms"_a = flat.fetch_ms,
                   "flat_reads"_a = flat.reads,
                   "flat_bytes"_a = flat.bytes,
                   "fetch_requests"_a = residual.reads,
                   "request_bytes"_a = residual.bytes,
                   "read_work_ms"_a = residual.fetch_ms,
                   "submit_ms"_a = flat.submit_ms + residual.submit_ms,
                   "documents_read"_a = residual.items,
                   "shortlist_bytes"_a = trace.shortlist_bytes);
}
}  // namespace mars::trace
