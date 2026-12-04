// search::pipelined: each query is a coroutine (search_task) that suspends after each stage whose
// reads it submitted. The loop below interleaves up to four queries on one team, so those reads
// complete while the team computes the other queries' stages.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <deque>
#include <memory>
#include "exec/team.hpp"
#include "search/schedule/coroutine/task.hpp"
#include "search/schedule/schedule.hpp"
#include "search/searcher.hpp"

namespace mars::search {
namespace {
using coroutine::next_step;
using coroutine::task;
using clock = std::chrono::steady_clock;

double since(clock::time_point a, clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// One query. Each co_await ends the query's part of a scheduler step; the step order (below) keeps
// its reads in flight while other queries compute. A stage that queued no reads, because its tier
// is in DRAM, does not wait, so tiers in DRAM shorten the pipeline and the query's latency.
task<std::vector<size_t>> search_task(search::disk_query& q) {
    if (q.route())
        co_await next_step{};  // query_prep, routing; the bucket reads queued
    q.scan();                  // ivf_scan, reduce
    if (q.submit_flat())
        co_await next_step{};
    q.finish_flat();  // doc_filter and the shortlist
    if (q.submit_residual())
        co_await next_step{};
    if (q.submit_low())
        co_await next_step{};       // progressive reranking's low plane (no step without it)
    co_return q.finish_residual();  // rerank and the top k
}

// A query in flight: its batch index, its stage calls, its coroutine and its start time.
struct flight {
    size_t q = 0;
    std::unique_ptr<search::disk_query> query;
    task<std::vector<size_t>> run;
    clock::time_point begin;
};
}  // namespace

// The pipeline over the queries handed out by `claim` (the next query index, or b.size() when none
// is left); each result is stored in out[q]. One pipeline (pipelined) claims its batch in order.
// Several (pipelined_shared) share one counter, so a pipeline that finishes early takes more
// queries and no lane idles at the end of a pass.
namespace {
template <class Claim>
void run_pipeline(const request& r,
                  const batch& b,
                  const exec::team& team,
                  Claim&& claim,
                  std::vector<result>& out,
                  clock::time_point wall_start,
                  size_t lane) {
    const auto& s = *r.searcher;
    std::deque<flight> flights;  // oldest first
    size_t next = claim();
    // This pipeline's admission count. Its queries' read slots rotate by it, not by the query
    // index, which is not consecutive per pipeline when pipelines share the batch.
    size_t sequence = 0;
    // Each step: start the next query (it routes and queues its bucket reads), then resume every
    // query in flight once, newest first. With four queries that is
    //   route(q + 3) | scan(q + 2), submit_flat(q + 2) | finish_flat(q + 1),
    //   submit_residual(q + 1) | finish_residual(q),
    // so every read has about one step of other queries' compute to complete in. The slots each
    // query reads into are chosen by search::disk_query.
    auto step = [&](flight& f) {
        f.run.resume();
        if (!f.run.done())
            return;
        auto& res = out[f.q];
        res.ids = f.run.take();
        res.trace = f.query->recorded();
        const auto end = clock::now();
        res.ms = res.latency_ms = since(f.begin, end);
        res.start_ms = since(wall_start, f.begin);
        res.lane = lane;
    };
    while (next < b.size() || !flights.empty()) {
        const size_t in_flight = flights.size();
        const bool room = !r.pipeline_depth || in_flight < r.pipeline_depth;
        if (next < b.size() && room) {
            flight f;
            f.q = next;
            next = claim();
            f.begin = clock::now();
            f.query = std::make_unique<search::disk_query>(team,
                                                           s.index(),
                                                           s.stage1(),
                                                           b.query(f.q),
                                                           b.tokens,
                                                           r.k,
                                                           r.params,
                                                           r.options,
                                                           sequence++);
            f.run = search_task(*f.query);
            step(f);  // route (and on, while its stages queue no reads)
            flights.push_back(std::move(f));
        }
        for (size_t i = in_flight; i-- > 0;)
            step(flights[i]);
        std::erase_if(flights, [](const flight& f) { return f.run.done(); });
    }
}
}  // namespace

pass pipelined(const request& r, const batch& b, const exec::team& team) {
    pass p;
    p.queries.resize(b.size());
    const auto wall_start = clock::now();
    size_t next = 0;
    run_pipeline(
        r, b, team, [&] { return next < b.size() ? next++ : b.size(); }, p.queries, wall_start, 0);
    p.wall_ms = since(wall_start, clock::now());
    return p;
}

void pipelined_shared(const request& r,
                      const batch& b,
                      const exec::team& team,
                      std::atomic<size_t>& next,
                      std::vector<result>& out,
                      clock::time_point wall_start,
                      size_t lane) {
    run_pipeline(
        r,
        b,
        team,
        [&] { return std::min(next.fetch_add(1, std::memory_order_relaxed), b.size()); },
        out,
        wall_start,
        lane);
}
}  // namespace mars::search
