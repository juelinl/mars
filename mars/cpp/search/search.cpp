// Runs one query through the six stages. Each stage has its own header in search/stages/:
//
//   query_prep       rotate the query tokens and build the query's tables
//   routing          find each token's IVF buckets (router)
//   ivf_scan         score the buckets' IVF one-bit codes    \  selection, one call:
//   reduce           per-document maxima -> the candidates   /  the two are coupled
//   doc_filter       filtering: score each candidate on its flat one-bit record; the shortlist
//   rerank           reranking: score the shortlist with its residuals; the top k
//
// search_query runs the stages in order with synchronous reads. disk_query runs the same stage
// calls with each read split into submit and finish, for the cross-query pipeline. With
// progressive reranking the residual read is two reads: the high, then the low plane.
// This file only sequences the stages and records the trace.
#include "search/search.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <optional>
#include <stdexcept>
#include "exec/team.hpp"
#include "search/stages/doc_filter/doc_filter.hpp"
#include "search/stages/doc_filter/shortlist.hpp"
#include "search/stages/ivf_scan/bucket_owned_scan.hpp"
#include "search/stages/ivf_scan/ivf_scan.hpp"
#include "search/stages/query_prep/query_prep.hpp"
#include "search/stages/rerank/progressive.hpp"
#include "search/stages/rerank/rerank.hpp"
#include "search/stages/routing/route.hpp"
#include "trace/trace.hpp"

namespace mars::search {
namespace {
// Progressive reranking's settings (progressive_bounds) from the options and the query's C_low.
progressive_bounds progressive_bounds_of(const disk_search_options& o,
                                         const search_params& runtime) {
    progressive_bounds b;
    b.z = o.progressive_z;
    b.audit = o.progressive_audit;
    b.split = o.progressive_split;
    b.confidence = runtime.c_low;
    b.reads = o.progressive_reads == "top-m"  ? progressive_bounds::low_reads::top_m
              : o.progressive_reads == "none" ? progressive_bounds::low_reads::none
                                              : progressive_bounds::low_reads::all;
    b.early = o.progressive_early == "on"    ? progressive_bounds::early_reads::on
              : o.progressive_early == "off" ? progressive_bounds::early_reads::off
                                             : progressive_bounds::early_reads::automatic;
    return b;
}

using clock = std::chrono::steady_clock;
using trace::stage;

double ms_since(clock::time_point a) {
    return std::chrono::duration<double, std::milli>(clock::now() - a).count();
}

void check_parameters(const float* query, size_t nq, const search_params& runtime) {
    if (!nq || !query || runtime.nprobe <= 0 || runtime.k_doc <= 0 || runtime.shortlist <= 0)
        throw std::invalid_argument("invalid disk search parameters");
}

scan_choice choice_of(const disk_search_options& config) {
    return {config.scan_group_batch, config.scan_variant};
}

// Routing. With `stream`, each token's buckets go to the IVF scan's bucket stream as soon as
// the token is routed. Only the first `active` rows (the non-zero tokens) are routed; the other
// rows get no buckets.
bucket_routes route_query(const exec::team& team,
                          const mvr_index& index,
                          const ivf_tier& tier,
                          query_tables& q,
                          size_t nq,
                          size_t active,
                          const search_params& runtime,
                          const disk_search_options& config,
                          bool stream,
                          trace::query_trace& t) {
    trace::span s(t, stage::routing);
    const auto hook = stream ? begin_bucket_stream(team, tier, choice_of(config)) : route_hook{};
    auto routes = route(team, index, q.objects.data(), active, runtime.nprobe, hook);
    routes.resize(nq);
    if (config.route_only)
        t.cluster_routes = routes;
    return routes;
}

// Selection: the IVF scan and the reduction in one call. The trace splits its time between the
// two stages using the scan's own timers.
std::vector<size_t> scan_and_reduce(const exec::team& team,
                                    const mvr_index& index,
                                    const ivf_tier& tier,
                                    query_tables& q,
                                    size_t nq,
                                    const bucket_routes& routes,
                                    const search_params& runtime,
                                    const disk_search_options& config,
                                    trace::query_trace& t) {
    search_profile p;
    const auto start = clock::now();
    auto candidates = scan_candidates(
        team, index, tier, q.objects.data(), nq, routes, runtime.k_doc, choice_of(config), p);
    const double total = ms_since(start);
    p.stage1_cleanup_ms =
        std::max(0.0, total - p.stage1_prepare_ms - p.stage1_scan_ms - p.stage1_reduce_ms);
    const double reduce = p.stage1_reduce_ms + p.stage1_cleanup_ms;
    t[stage::reduce].ms += reduce;
    t[stage::ivf_scan].ms += std::max(0.0, total - reduce);
    t[stage::ivf_scan].reads += p.stage1_reads;
    t[stage::ivf_scan].bytes += p.stage1_read_bytes;
    t[stage::ivf_scan].blocked_ms += p.stage1_blocked_ms;
    t.detail("stage1_probe_ms", t[stage::routing].ms);
    t.detail("stage1_prepare_ms", p.stage1_prepare_ms);
    t.detail("stage1_scan_ms", p.stage1_scan_ms);
    t.detail("stage1_reduce_ms", p.stage1_reduce_ms);
    t.detail("stage1_cleanup_ms", p.stage1_cleanup_ms);
    t.detail("stage1_lut_work_ms", p.stage1_lut_work_ms);
    t.detail("stage1_scan_work_ms", p.stage1_scan_work_ms);
    t.detail("stage1_score_work_ms", p.stage1_score_work_ms);
    t.detail("stage1_regroup_work_ms", p.stage1_regroup_work_ms);
    t.detail("stage1_sorted_merge_work_ms", p.stage1_sorted_merge_work_ms);
    t.detail("stage1_reduce_setup_ms", p.stage1_reduce_serial_setup_ms);
    t.detail("stage1_accumulate_work_ms", p.stage1_reduce_partition_accumulate_work_ms);
    t.detail("stage1_topk_work_ms", p.stage1_reduce_partition_sort_work_ms);
    t.detail("stage1_final_merge_ms", p.stage1_reduce_merge_ms);
    t.detail("stage1_scratch_bytes", double(p.stage1_scratch_bytes));  // bytes, not ms
    if (config.trace_candidates)
        t.candidate_ids = candidates;
    return candidates;
}

// Appends the candidates' page-mates (disk_search_options::page_mates) to the candidates.
// Only when the flat tier is read from SSD.
void add_page_mates(const disk_search_options& config,
                    std::vector<size_t>& candidates,
                    trace::query_trace& t) {
    if (!config.page_mates || !config.flat || !config.flat->reads())
        return;
    const auto start = clock::now();
    const auto mates = config.flat->page_mates(candidates);
    candidates.insert(candidates.end(), mates.begin(), mates.end());
    t.detail("page_mates", double(mates.size()));
    t.detail("page_mates_ms", ms_since(start));
}

// Whether to use the adaptive shortlist: the query sets C_shortlist (c_shortlist) and asks
// for results. Calibration (--rerank-calibrate) reranks every candidate instead.
bool adaptive_on(const search_params& runtime, const disk_search_options& o, size_t k) {
    return runtime.c_shortlist > 0 && k && !o.rerank_calibrate;
}

adaptive_rule adaptive_rule_of(const search_params& runtime, const disk_search_options& o) {
    return {runtime.c_shortlist, o.gamma};
}

// The fixed shortlist size: search_params::shortlist, at most the number of candidates.
size_t shortlist_count(size_t k, const search_params& runtime, size_t candidates) {
    return k ? std::min<size_t>(runtime.shortlist, candidates) : 0;
}
}  // namespace

std::vector<size_t> search_query(const exec::team& team,
                                 const mvr_index& index,
                                 const ivf_tier& tier,
                                 const float* query,
                                 size_t nq,
                                 size_t k,
                                 const search_params& runtime,
                                 const disk_search_options& config,
                                 trace::query_trace* out) {
    check_parameters(query, nq, runtime);
    if (!config.flat)
        throw std::invalid_argument("search needs a flat tier (disk or resident)");
    if (!(config.residual && (config.direct_fetch || config.residual->resident())))
        throw std::invalid_argument("search needs a residual tier with direct or resident reads");
    const auto& flat = *config.flat;
    const auto& residual = *config.residual;
    trace::query_trace t;
    t.detailed = config.profile && !config.route_only;

    query_tables q;
    std::vector<float> reordered;
    size_t active = nq;
    {
        trace::span s(t, stage::query_prep);
        query = active_rows(query, nq, index.d, reordered, active);
        if (active < nq)
            t.detail("query_rows_active", double(active));
        prepare_query(index, query, nq, q);
    }
    const auto routes =
        route_query(team, index, tier, q, nq, active, runtime, config, !config.route_only, t);
    if (config.route_only) {
        if (out)
            *out = std::move(t);
        return {};
    }
    auto candidates = scan_and_reduce(team, index, tier, q, nq, routes, runtime, config, t);
    add_page_mates(config, candidates, t);
    {
        trace::span s(t, stage::query_prep);
        const auto start = clock::now();
        prepare_refine_tables(index, flat, residual, active, q);
        t.detail("stage2_lut_ms", ms_since(start));
    }

    const stage_context stages{team, index, flat, residual, q, active};
    std::optional<adaptive_cut> adaptive;
    if (adaptive_on(runtime, config, k))
        adaptive.emplace(stages, adaptive_rule_of(runtime, config));
    shortlist best;
    {
        trace::span s(t, stage::doc_filter);
        auto start = clock::now();
        search::check_candidates(team, index.doc_offsets, candidates);
        t.detail("rerank_validation_ms", ms_since(start));
        if (const size_t count = adaptive || config.rerank_calibrate
                                     ? candidates.size()
                                     : shortlist_count(k, runtime, candidates.size()))
            best = refine_select(stages,
                                 candidates,
                                 count,
                                 config.stream,
                                 residual.bytes_per_token(),
                                 t,
                                 io::fetch_slot::flat,
                                 adaptive ? &*adaptive : nullptr,
                                 k);
    }
    std::vector<size_t> result;
    if (!best.docs.empty()) {
        trace::span s(t, stage::rerank);
        const auto exact =
            config.residual_high
                ? rerank_progressive(stages,
                                     best,
                                     *config.residual_high,
                                     *config.residual_low,
                                     progressive_bounds_of(config, runtime),
                                     k,
                                     config.progressive_top_m ? config.progressive_top_m : k,
                                     config.stream,
                                     t[stage::rerank],
                                     t)
                : rerank_shortlist(stages, best, config.stream, t[stage::rerank]);
        // Calibration of the adaptive shortlist: keep the refined score R, the exact score S and
        // the variance V of the first 2 x shortlist documents. It runs inside the rerank's
        // timer, so a calibration run is not a timing run.
        if (config.rerank_calibrate) {
            const adaptive_cut cut(stages, adaptive_rule{0, config.gamma});
            const size_t window = std::min(best.docs.size(), 2 * size_t(runtime.shortlist));
            const auto v = shortlist_variances(cut, best, window);
            auto& out = t.calibration;
            out.r.assign(best.scores.begin(), best.scores.begin() + long(window));
            out.s.assign(exact.begin(), exact.begin() + long(window));
            out.v.assign(v.begin(), v.end());
        }
        const auto start = clock::now();
        result = search::top_k(exact, best.docs, k);
        t.detail("final_select_ms", ms_since(start));
    }
    if (out)
        *out = std::move(t);
    return result;
}

// One pipelined query's state between its steps.
struct disk_query::impl {
    const exec::team& team;
    const mvr_index& index;
    const ivf_tier& tier;
    const float* query;
    size_t nq, k, active;
    std::vector<float> reordered;  // the query with non-zero rows first, when active_rows reorders
    search_params runtime;
    const disk_search_options& config;
    io::fetch_slot flat_slot, residual_slot;
    query_tables q;
    bucket_routes routes;
    std::vector<size_t> candidates;
    shortlist best;
    io::fetch_job flat_job, residual_job;
    // Progressive reranking (config.residual_high), created once the shortlist is known.
    std::unique_ptr<progressive_rerank> progressive;
    bool progressive_pending = false;  // its reads in residual_job are not yet consumed
    trace::query_trace t;

    impl(const exec::team& team,
         const mvr_index& index,
         const ivf_tier& tier,
         const float* query,
         size_t tokens,
         size_t k,
         const search_params& runtime,
         const disk_search_options& config,
         size_t sequence)
        : team(team),
          index(index),
          tier(tier),
          query(query),
          nq(tokens),
          k(k),
          active(tokens),
          runtime(runtime),
          config(config),
          // Queries in flight at the same time use different read slots (search.hpp).
          flat_slot(std::array{io::fetch_slot::flat,
                               io::fetch_slot::flat_alt,
                               io::fetch_slot::flat_alt2}[sequence % 3]),
          residual_slot(config.residual_high
                            ? std::array{io::fetch_slot::residual,
                                         io::fetch_slot::residual_alt,
                                         io::fetch_slot::residual_alt2,
                                         io::fetch_slot::residual_alt3}[sequence % 4]
                        : sequence % 2 ? io::fetch_slot::residual_alt
                                       : io::fetch_slot::residual),
          arena_slot(sequence % 4) {}

    // Which of the lane thread's four progressive-reranking arenas this query uses (sequence mod
    // 4, as for the residual slots).
    size_t arena_slot;

    progressive_arena& arena() const {
        thread_local std::array<progressive_arena, 4>
            arenas;  // per lane thread; reused across queries
        return arenas[arena_slot];
    }

    stage_context stages() const {
        return {team, index, *config.flat, *config.residual, q, active};
    }
};

disk_query::disk_query(const exec::team& team,
                       const mvr_index& index,
                       const ivf_tier& tier,
                       const float* query,
                       size_t tokens,
                       size_t k,
                       const search_params& runtime,
                       const disk_search_options& options,
                       size_t sequence)
    : state_(
          std::make_unique<impl>(team, index, tier, query, tokens, k, runtime, options, sequence)) {
    check_parameters(query, tokens, runtime);
    if (!options.flat || !options.residual || !options.direct_fetch || options.route_only)
        throw std::invalid_argument("pipelined queries need a flat tier and direct residual reads");
}

disk_query::~disk_query() = default;

const trace::query_trace& disk_query::recorded() const {
    return state_->t;
}

bool disk_query::route() {
    auto& s = *state_;
    {
        trace::span span(s.t, stage::query_prep);
        s.query = active_rows(s.query, s.nq, s.index.d, s.reordered, s.active);
        if (s.active < s.nq)
            s.t.detail("query_rows_active", double(s.active));
        prepare_query(s.index, s.query, s.nq, s.q);
    }
    s.routes =
        route_query(s.team, s.index, s.tier, s.q, s.nq, s.active, s.runtime, s.config, true, s.t);
    trace::span span(s.t, stage::ivf_scan);
    return submit_bucket_reads(s.team, s.tier, s.routes, choice_of(s.config));
}

void disk_query::scan() {
    auto& s = *state_;
    s.candidates =
        scan_and_reduce(s.team, s.index, s.tier, s.q, s.nq, s.routes, s.runtime, s.config, s.t);
    add_page_mates(s.config, s.candidates, s.t);
    {
        trace::span span(s.t, stage::query_prep);
        prepare_refine_tables(s.index, *s.config.flat, *s.config.residual, s.active, s.q);
    }
    trace::span span(s.t, stage::doc_filter);
    search::check_candidates(s.team, s.index.doc_offsets, s.candidates);
}

bool disk_query::submit_flat() {
    auto& s = *state_;
    search::submit_flat(
        s.team, *s.config.flat, s.candidates, s.flat_slot, s.flat_job, s.t[stage::doc_filter]);
    return s.flat_job.submitted();
}

void disk_query::finish_flat() {
    auto& s = *state_;
    trace::span span(s.t, stage::doc_filter);
    const auto r = search::finish_flat(
        s.stages(), s.candidates, s.flat_slot, s.flat_job, s.t[stage::doc_filter]);
    std::optional<adaptive_cut> adaptive;
    if (adaptive_on(s.runtime, s.config, s.k))
        adaptive.emplace(s.stages(), adaptive_rule_of(s.runtime, s.config));
    s.best = select(
        s.index,
        s.candidates,
        r,
        adaptive ? s.candidates.size() : shortlist_count(s.k, s.runtime, s.candidates.size()),
        s.config.residual->bytes_per_token(),
        s.t,
        adaptive ? &*adaptive : nullptr,
        s.k);
}

bool disk_query::submit_residual() {
    auto& s = *state_;
    if (s.config.residual_high) {
        if (s.best.docs.empty())
            return false;
        trace::span span(s.t, stage::rerank);
        const auto& c = s.config;
        s.progressive =
            std::make_unique<progressive_rerank>(s.stages(),
                                                 s.best,
                                                 *c.residual_high,
                                                 *c.residual_low,
                                                 progressive_bounds_of(c, s.runtime),
                                                 s.k,
                                                 c.progressive_top_m ? c.progressive_top_m : s.k,
                                                 s.arena());
        return s.progressive_pending =
                   s.progressive->submit_high(s.residual_slot, s.residual_job, s.t[stage::rerank]);
    }
    search::submit_residual(s.team,
                            *s.config.residual,
                            s.best.docs,
                            s.residual_slot,
                            s.residual_job,
                            s.t[stage::rerank]);
    return s.residual_job.submitted();
}

bool disk_query::submit_low() {
    auto& s = *state_;
    if (!s.progressive)
        return false;
    trace::span span(s.t, stage::rerank);
    if (s.progressive_pending)
        s.progressive->finish_high(s.residual_job, s.t[stage::rerank]);
    // Inline: read the low plane now, in the query's own slot (its high-plane reads are done).
    if (s.config.progressive_low_inline) {
        s.progressive->read_low(s.config.stream, s.t[stage::rerank], s.t, s.residual_slot);
        return s.progressive_pending = false;
    }
    return s.progressive_pending =
               s.progressive->submit_low(s.residual_slot, s.residual_job, s.t[stage::rerank], s.t);
}

std::vector<size_t> disk_query::finish_residual() {
    auto& s = *state_;
    if (s.best.docs.empty())
        return {};
    trace::span span(s.t, stage::rerank);
    if (s.progressive) {
        if (s.progressive_pending)
            s.progressive->finish_low(s.residual_job, s.t[stage::rerank]);
        s.progressive_pending = false;
        const auto exact = s.progressive->scores(s.config.stream, s.t, s.residual_slot);
        s.progressive.reset();
        const auto start = clock::now();
        auto result = search::top_k(exact, s.best.docs, s.k);
        s.t.detail("final_select_ms", ms_since(start));
        return result;
    }
    const auto exact =
        search::finish_residual(s.stages(), s.best, s.residual_job, s.t[stage::rerank]);
    return search::top_k(exact, s.best.docs, s.k);
}
}  // namespace mars::search
