// Runs one query through the six stages. Each stage has its own header in search/stages/:
//
//   query_prep       rotate the query tokens and build the query's tables
//   routing          find each token's IVF leaves (router)
//   ivf_scan         score the leaves' IVF one-bit codes    \  selection, one call:
//   reduce           per-document maxima -> the candidates   /  the two are coupled
//   doc_filter       filtering: score each candidate on its flat one-bit record; the shortlist
//   rerank           reranking: score the shortlist with its residuals; the top k
//
// search_query runs the stages in order with synchronous reads. The residual read is two reads:
// the high plane, then the low plane where progressive reranking needs it.
// This file only sequences the stages and records the trace.
#include "search/search.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <optional>
#include <stdexcept>
#include "exec/team.hpp"
#include "search/stages/doc_filter/doc_filter.hpp"
#include "search/stages/doc_filter/flat_store.hpp"
#include "search/stages/doc_filter/shortlist.hpp"
#include "search/stages/ivf_scan/ivf_scan.hpp"
#include "search/stages/ivf_scan/leaf_owned_scan.hpp"
#include "search/stages/query_prep/query_prep.hpp"
#include "search/stages/rerank/progressive.hpp"
#include "search/stages/rerank/rerank.hpp"
#include "search/stages/rerank/residual_store.hpp"
#include "search/stages/routing/route.hpp"
#include "trace/trace.hpp"

namespace mars::search {
namespace {
// Progressive reranking's settings (progressive_bounds): the query's C_low.
progressive_bounds progressive_bounds_of(const query_settings& query) {
    progressive_bounds b;
    b.confidence = query.c_low;
    return b;
}

using clock = std::chrono::steady_clock;
using trace::stage;

double ms_since(clock::time_point a) {
    return std::chrono::duration<double, std::milli>(clock::now() - a).count();
}

void check_parameters(const float* query, size_t num_query_tokens, const query_settings& settings) {
    if (!num_query_tokens || !query || !settings.nprobe || !settings.k_doc || !settings.shortlist)
        throw std::invalid_argument("invalid search settings");
}

// Routing. With `stream`, each token's leaves go to the IVF scan's leaf stream as soon as
// the token is routed. Only the first `active` rows (the non-zero tokens) are routed; the other
// rows get no leaves.
leaf_routes route_query(const exec::team& team,
                        const centroid_router& router,
                        query_tables& tables,
                        size_t num_query_tokens,
                        size_t active,
                        const query_settings& settings,
                        trace::query_trace& trace) {
    trace::span s(trace, stage::kRouting);
    auto routes = route(team, router, tables.objects.data(), active, settings.nprobe);
    routes.resize(num_query_tokens);
    return routes;
}

// Selection: the IVF scan and the reduction in one call. The trace splits its time between the
// two stages using the scan's own timers.
std::vector<size_t> scan_and_reduce(const exec::team& team,
                                    const corpus_shape& shape,
                                    const ivf_store& store,
                                    query_tables& tables,
                                    size_t num_query_tokens,
                                    const leaf_routes& routes,
                                    const query_settings& settings,
                                    trace::query_trace& trace) {
    search_profile p;
    const auto start = clock::now();
    auto candidates = scan_candidates(team,
                                      shape,
                                      store,
                                      tables.objects.data(),
                                      num_query_tokens,
                                      routes,
                                      settings.k_doc,
                                      kScanGroupBatch,
                                      p);
    const double total = ms_since(start);
    p.stage1_cleanup_ms =
        std::max(0.0, total - p.stage1_prepare_ms - p.stage1_scan_ms - p.stage1_reduce_ms);
    const double reduce = p.stage1_reduce_ms + p.stage1_cleanup_ms;
    trace[stage::kReduce].ms += reduce;
    trace[stage::kIvfScan].ms += std::max(0.0, total - reduce);
    trace[stage::kIvfScan].reads += p.stage1_reads;
    trace[stage::kIvfScan].bytes += p.stage1_read_bytes;
    trace[stage::kIvfScan].blocked_ms += p.stage1_blocked_ms;
    trace.detail("stage1_probe_ms", trace[stage::kRouting].ms);
    trace.detail("stage1_prepare_ms", p.stage1_prepare_ms);
    trace.detail("stage1_scan_ms", p.stage1_scan_ms);
    trace.detail("stage1_reduce_ms", p.stage1_reduce_ms);
    trace.detail("stage1_cleanup_ms", p.stage1_cleanup_ms);
    trace.detail("stage1_lut_work_ms", p.stage1_lut_work_ms);
    trace.detail("stage1_scan_work_ms", p.stage1_scan_work_ms);
    trace.detail("stage1_score_work_ms", p.stage1_score_work_ms);
    trace.detail("stage1_regroup_work_ms", p.stage1_regroup_work_ms);
    trace.detail("stage1_reduce_setup_ms", p.stage1_reduce_serial_setup_ms);
    trace.detail("stage1_accumulate_work_ms", p.stage1_reduce_partition_accumulate_work_ms);
    trace.detail("stage1_topk_work_ms", p.stage1_reduce_partition_sort_work_ms);
    trace.detail("stage1_final_merge_ms", p.stage1_reduce_merge_ms);
    trace.detail("stage1_scratch_bytes", double(p.stage1_scratch_bytes));  // bytes, not ms
    return candidates;
}

// Appends the candidates' page-mates (search_query) to the candidates when the flat tier is read
// from SSD.
void add_page_mates(const flat_store& flat,
                    std::vector<size_t>& candidates,
                    trace::query_trace& trace) {
    if (!flat.reads())
        return;
    const auto start = clock::now();
    const auto mates = flat.page_mates(candidates);
    candidates.insert(candidates.end(), mates.begin(), mates.end());
    trace.detail("page_mates", double(mates.size()));
    trace.detail("page_mates_ms", ms_since(start));
}

// Whether to use the adaptive shortlist: the query sets C_shortlist and asks for results. Fitting
// gamma (query_settings::rerank_calibrate) reranks every candidate instead.
bool adaptive_on(const query_settings& settings) {
    return settings.c_shortlist > 0 && settings.k && !settings.rerank_calibrate;
}

// The fixed shortlist size: query_settings::shortlist, at most the number of candidates.
size_t shortlist_count(const query_settings& settings, size_t candidates) {
    return settings.k ? std::min(settings.shortlist, candidates) : 0;
}
}  // namespace

std::vector<size_t> search_query(const exec::team& team,
                                 const search_context& ctx,
                                 const float* query,
                                 size_t num_query_tokens,
                                 const query_settings& settings,
                                 trace::query_trace* out,
                                 std::vector<float>* scores) {
    check_parameters(query, num_query_tokens, settings);
    const auto& shape = ctx.shape;
    const auto& ivf = ctx.ivf;
    const auto& flat = ctx.flat;
    const auto& residual = ctx.residual;
    const size_t k = settings.k;
    trace::query_trace trace;
    trace.detailed = ctx.profile;

    query_tables tables;
    std::vector<float> reordered;
    size_t active = num_query_tokens;
    {
        trace::span s(trace, stage::kQueryPrep);
        query = active_rows(query, num_query_tokens, shape.dim, reordered, active);
        if (active < num_query_tokens)
            trace.detail("query_rows_active", double(active));
        prepare_query(ctx.rotation, ctx.query_ex_bits, query, num_query_tokens, tables);
    }
    const auto routes =
        route_query(team, ctx.router, tables, num_query_tokens, active, settings, trace);
    auto candidates =
        scan_and_reduce(team, shape, ivf, tables, num_query_tokens, routes, settings, trace);
    add_page_mates(flat, candidates, trace);
    {
        trace::span s(trace, stage::kQueryPrep);
        const auto start = clock::now();
        prepare_refine_tables(shape, flat, residual, active, tables);
        trace.detail("stage2_lut_ms", ms_since(start));
    }

    const stage_context stages{team, shape, flat, residual, tables, active};
    std::optional<adaptive_cut> adaptive;
    if (adaptive_on(settings))
        adaptive.emplace(stages, adaptive_rule{settings.c_shortlist, settings.gamma});
    shortlist best;
    {
        trace::span s(trace, stage::kDocFilter);
        auto start = clock::now();
        search::check_candidates(team, shape.document_offsets, candidates);
        trace.detail("rerank_validation_ms", ms_since(start));
        if (const size_t count = adaptive || settings.rerank_calibrate
                                     ? candidates.size()
                                     : shortlist_count(settings, candidates.size()))
            best = refine_select(stages,
                                 candidates,
                                 count,
                                 ctx.stream,
                                 residual.bytes_per_token(),
                                 trace,
                                 io::fetch_slot::kFlat,
                                 adaptive ? &*adaptive : nullptr,
                                 k);
    }
    std::vector<size_t> result;
    if (scores)
        scores->clear();
    if (!best.docs.empty()) {
        trace::span s(trace, stage::kRerank);
        // Calibration needs every document's exact score: with k and m the whole shortlist, no
        // document can be ruled out, so every one reads its low plane.
        const size_t kk = settings.rerank_calibrate ? best.docs.size() : k;
        const size_t mm = settings.rerank_calibrate ? best.docs.size() : ctx.top_m ? ctx.top_m : k;
        const auto exact = rerank_progressive(stages,
                                              best,
                                              ctx.residual_high,
                                              ctx.residual_low,
                                              progressive_bounds_of(settings),
                                              kk,
                                              mm,
                                              ctx.stream,
                                              trace[stage::kRerank],
                                              trace);
        // Calibration of the adaptive shortlist: keep the refined score R, the exact score S and
        // the variance V of the first 2 x shortlist documents. It runs inside the rerank's
        // timer, so a calibration run is not a timing run.
        if (settings.rerank_calibrate) {
            const adaptive_cut cut(stages, adaptive_rule{0, settings.gamma});
            const size_t window = std::min(best.docs.size(), 2 * settings.shortlist);
            const auto v = shortlist_variances(cut, best, window);
            auto& out = trace.calibration;
            out.one_bit_scores.assign(best.scores.begin(), best.scores.begin() + long(window));
            out.exact_scores.assign(exact.begin(), exact.begin() + long(window));
            out.variances.assign(v.begin(), v.end());
        }
        const auto start = clock::now();
        result = search::top_k(exact, best.docs, k, scores);
        trace.detail("final_select_ms", ms_since(start));
    }
    if (out)
        *out = std::move(trace);
    return result;
}

}  // namespace mars::search
