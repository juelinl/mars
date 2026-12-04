#include "trace/trace.hpp"
#include <fmt/format.h>
#include <iterator>

namespace mars::trace {
using namespace fmt::literals;

const char* stage_name(stage s) {
    static constexpr const char* names[stage_count] = {
        "query_prep", "ivf_route", "ivf_scan", "merge", "doc_filter", "rerank"};
    return names[size_t(s)];
}

double query_trace::discovery_ms() const {
    return (*this)[stage::query_prep].ms + (*this)[stage::routing].ms +
           (*this)[stage::ivf_scan].ms + (*this)[stage::reduce].ms;
}

void write_json_fields(std::string& out, const query_trace& t) {
    auto to = std::back_inserter(out);
    out += R"(,"stages":{)";
    for (size_t i = 0; i < stage_count; ++i) {
        const auto& r = t.stages[i];
        fmt::format_to(to,
                       R"({comma}"{stage}":{{"ms":{ms:g})",
                       "comma"_a = i ? "," : "",
                       "stage"_a = stage_name(stage(i)),
                       "ms"_a = r.ms);
        if (r.reads || r.fetch_ms || r.submit_ms)
            fmt::format_to(to,
                           R"(,"reads":{reads},"bytes":{bytes},"fetch_ms":{fetch_ms:g},)"
                           R"("submit_ms":{submit_ms:g},"blocked_ms":{blocked_ms:g})",
                           "reads"_a = r.reads,
                           "bytes"_a = r.bytes,
                           "fetch_ms"_a = r.fetch_ms,
                           "submit_ms"_a = r.submit_ms,
                           "blocked_ms"_a = r.blocked_ms);
        if (r.items)
            fmt::format_to(to, R"(,"items":{items})", "items"_a = r.items);
        out += "}";
    }
    fmt::format_to(
        to, R"(}},"profile_enabled":{detailed})", "detailed"_a = t.detailed ? "true" : "false");
    for (const auto& [name, ms] : t.details)
        fmt::format_to(to, R"(,"{name}":{ms:g})", "name"_a = name, "ms"_a = ms);
    // Flat summary keys, derived from the stage records.
    const auto& flat = t[stage::doc_filter];
    const auto& residual = t[stage::rerank];
    fmt::format_to(to,
                   R"(,"discovery_ms":{discovery_ms:g},"refine_ms":{refine_ms:g},)"
                   R"("wait_ms":{wait_ms:g},"flat_fetch_ms":{flat_fetch_ms:g},)"
                   R"("flat_reads":{flat_reads},"flat_bytes":{flat_bytes},)"
                   R"("fetch_requests":{fetch_requests},"request_bytes":{request_bytes},)"
                   R"("read_work_ms":{read_work_ms:g},"submit_ms":{submit_ms:g},)"
                   R"("documents_read":{documents_read},"logical_bytes":{shortlist_bytes},)"
                   R"("shortlist_bytes":{shortlist_bytes})",
                   "discovery_ms"_a = t.discovery_ms(),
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
                   "shortlist_bytes"_a = t.shortlist_bytes);
}
}  // namespace mars::trace
