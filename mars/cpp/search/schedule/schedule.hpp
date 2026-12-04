#pragma once
// How a batch of queries runs: the same query (search/search.hpp) under different scheduling
// policies. Each returns one result per query and the pass's wall time; the application prints
// them.
//
//   sequential  one query at a time on one team
//   lanes       several queries in flight, each on its own team (a query lane)
//   pipelined   the cross-query pipeline: up to four queries in flight on one team, each stage's
//               reads completing while the team computes another query's stage (disk_query).
//               Each query is a coroutine (schedule/coroutine/).
#include <atomic>
#include <chrono>
#include <cstddef>
#include <functional>
#include <vector>
#include "core/search_params.hpp"
#include "search/search.hpp"
#include "trace/trace.hpp"

namespace mars::exec {
class team;
class pool;
}  // namespace mars::exec

namespace mars::search {
class searcher;
}

namespace mars::search {
// The queries of a pass: rows of a query matrix.
struct batch {
    const float* queries = nullptr;  // rows of tokens x dim floats
    size_t tokens = 0, dim = 0;
    std::vector<size_t> rows;  // the query rows to run, in order

    const float* query(size_t i) const { return queries + rows[i] * tokens * dim; }

    size_t size() const { return rows.size(); }
};

// What every query of the batch runs.
struct request {
    const search::searcher* searcher = nullptr;
    search_params params;
    search::disk_search_options options;
    size_t k = 0;
    // Pipelined: the most queries in flight per pipeline; 0: admit one per step, up to four.
    size_t pipeline_depth = 0;
};

// One query's result and timing.
struct result {
    std::vector<size_t> ids;
    trace::query_trace trace;
    // The query's wall time. Pipelined: from its routing to the end of its reranking.
    double ms = 0;
    double start_ms = 0;    // its start, from the pass start
    double arrival_ms = 0;  // open loop: its arrival, from the pass start
    double latency_ms = 0;  // from its arrival (open loop) or its start to its end
    size_t lane = 0;        // the lane that ran it
    bool censored = false;  // open loop: not run, not started by lane_options::drain_deadline_ms
};

// One pass over a batch: a result per query, in batch order, and the pass's wall time.
struct pass {
    std::vector<result> queries;
    double wall_ms = 0;

    double qps() const { return wall_ms > 0 ? 1000.0 * double(queries.size()) / wall_ms : 0; }
};

// around(i, run): the caller's wrapper for query i, e.g. process counters sampled right before
// and after. It must call run() once, which returns the query's result.
using query_wrapper = std::function<void(size_t, const std::function<const result&()>&)>;
// One query at a time on `team`, each through `around` when given.
pass sequential(const request& r,
                const batch& b,
                const exec::team& team,
                const query_wrapper& around = {});

// How lanes get their threads.
struct lane_options {
    size_t lanes = 1, lane_threads = 1;
    // The shared worker pool (exec backend pool); null: an OpenMP team per lane.
    exec::pool* pool = nullptr;
    bool lane_pin = false;  // OpenMP: pin lane l's team to CPUs [l*T, (l+1)*T)
    bool exec_pin = false;  // pool: pin lane l's caller thread to CPU l
    // Lane l on physical core l (mod the cores): its caller on the core's first CPU and its other
    // lane_threads - 1 threads in a private pool pinned to the core's sibling CPUs. A query's
    // threads then share one core's caches and AMX unit, instead of using any free worker of the
    // shared pool.
    bool sibling_lanes = false;
    bool oldest_first = true;  // pool: the oldest query in flight gets free workers first
    // Open loop: one arrival offset per batch row (ms from the pass start, nondecreasing; e.g.
    // continuous_arrivals); a lane waits for its next query's arrival. Null: closed loop.
    const std::vector<double>* arrivals = nullptr;
    // Open loop, > 0: a query not started this many ms after the pass start is not run and is
    // marked censored (the drain deadline of a fixed-window run: its latency is unknown, not short).
    double drain_deadline_ms = 0;
};

// Poisson arrival offsets (ms) at `qps` from 0 until window_ms, seeded: one continuous schedule
// for a fixed-window open-loop run (mars_search --arrival-qps with --arrival-window-s).
std::vector<double> continuous_arrivals(double qps, double window_ms, uint64_t seed);

// Each lane, a thread with its own team, takes the next query not yet claimed: closed loop, or
// open loop with options.arrivals (each query starts no earlier than its arrival; its latency
// counts from the arrival, so it includes the wait for a free lane).
pass lanes(const request& r, const batch& b, const lane_options& options);
// The cross-query pipeline on one team (schedule/coroutine/pipeline.cpp).
pass pipelined(const request& r, const batch& b, const exec::team& team);
// One of several pipelines over one batch. It admits the next query not yet claimed (`next`,
// shared by the pipelines) and stores its result in out[q], with lane = `lane` and times measured
// from wall_start.
void pipelined_shared(const request& r,
                      const batch& b,
                      const exec::team& team,
                      std::atomic<size_t>& next,
                      std::vector<result>& out,
                      std::chrono::steady_clock::time_point wall_start,
                      size_t lane);
// Several pipelines at once, one per lane on its own team, sharing the batch through
// pipelined_shared: a lane takes the next unclaimed query, as in lanes().
pass pipelined_lanes(const request& r, const batch& b, const lane_options& options);
}  // namespace mars::search
