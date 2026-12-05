#pragma once
// How a batch of queries runs: the same query (search/search.hpp) under different scheduling
// policies. Each returns one result per query and the pass's wall time; the application prints
// them.
//
//   sequential  one query at a time on one team
//   lanes       several queries in flight, each on its own team (a query lane)
#include <atomic>
#include <chrono>
#include <cstddef>
#include <functional>
#include <vector>
#include "search/config.hpp"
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

// What every query of the batch runs: the loaded searcher and the setting.
struct request {
    const search::searcher* searcher = nullptr;
    query_settings settings;
};

// One query's result and timing.
struct result {
    std::vector<size_t> ids;
    std::vector<float> scores;  // the ids' scores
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
    bool lane_pin = false;     // OpenMP: pin lane l's team to CPUs [l*T, (l+1)*T)
    bool exec_pin = false;     // pool: pin lane l's caller thread to CPU l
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
}  // namespace mars::search
