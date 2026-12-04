// The scheduling policies of schedule.hpp except the single pipeline, which is in
// coroutine/pipeline.cpp.
#include "search/schedule/schedule.hpp"
#include <omp.h>
#include <atomic>
#include <chrono>
#include <exception>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>
#include "exec/affinity.hpp"
#include "exec/pool.hpp"
#include "exec/team.hpp"
#include "search/searcher.hpp"

namespace mars::search {
namespace {
using clock = std::chrono::steady_clock;

double since(clock::time_point a, clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
}  // namespace

pass sequential(const request& r,
                const batch& b,
                const exec::team& team,
                const query_wrapper& around) {
    pass p;
    p.queries.resize(b.size());
    const auto pass_start = clock::now();
    for (size_t i = 0; i < b.size(); ++i) {
        auto& q = p.queries[i];
        auto run = [&]() -> const result& {
            const auto start = clock::now();
            q.ids =
                r.searcher->search(team, b.query(i), b.tokens, r.k, r.params, r.options, &q.trace);
            const auto end = clock::now();
            q.ms = q.latency_ms = since(start, end);
            q.start_ms = since(pass_start, start);
            return q;
        };
        if (around)
            around(i, run);
        else
            run();
    }
    p.wall_ms = since(pass_start, clock::now());
    return p;
}

std::vector<double> continuous_arrivals(double qps, double window_ms, uint64_t seed) {
    std::vector<double> arrival;
    std::mt19937_64 rng(seed);
    std::exponential_distribution<double> gap(qps / 1000.0);
    for (double t = 0; t < window_ms; t += gap(rng))
        arrival.push_back(t);
    return arrival;
}

pass lanes(const request& r, const batch& b, const lane_options& o) {
    const size_t n = b.size();
    pass p;
    p.queries.resize(n);
    if (o.arrivals && o.arrivals->size() != n)
        throw std::invalid_argument("lanes: one arrival per batch row");
    const bool open = o.arrivals != nullptr;
    std::atomic<size_t> next{0};
    std::exception_ptr failure;
    std::mutex failure_mutex;
    const auto wall_start = clock::now();
    std::vector<std::thread> workers;
    for (size_t l = 0; l < o.lanes; ++l)
        workers.emplace_back([&, l] {
            // OpenMP code on this lane's thread uses lane_threads threads.
            omp_set_dynamic(0);
            omp_set_num_threads(int(o.lane_threads));
            // sibling_lanes: this lane's workers, on its cores' other CPUs.
            std::unique_ptr<exec::pool> own;
            if (o.sibling_lanes) {
                // A lane takes as few physical cores as its threads need: ceil(threads / CPUs per
                // core) consecutive cores, filled one hyperthread after another. One-thread lanes
                // beyond the core count take the core's next hyperthread. For example, on 48 cores
                // of two CPUs: 48 lanes of 2 threads take one core each, 24 lanes of 4 threads two
                // cores each, and 96 one-thread lanes put lanes l and l + 48 on core l.
                const auto cores = exec::allowed_cores();
                const size_t per_core = cores[0].size(),
                             span = (o.lane_threads + per_core - 1) / per_core;
                std::vector<int> cpus;
                for (size_t j = 0; j < span; ++j) {
                    const auto& core = cores[(l * span + j) % cores.size()];
                    cpus.insert(cpus.end(), core.begin(), core.end());
                }
                const size_t first = o.lane_threads == 1 ? (l / cores.size()) % cpus.size() : 0;
                exec::pin_current_thread(cpus[first]);
                exec::pool::options po;
                po.workers = o.lane_threads > 1 ? o.lane_threads - 1 : 0;
                for (size_t t = 1; t < o.lane_threads; ++t)
                    po.cpus.push_back(cpus[(first + t) % cpus.size()]);
                own = std::make_unique<exec::pool>(po);
            }
            auto team = own      ? std::make_unique<exec::team>(*own, o.lane_threads)
                        : o.pool ? std::make_unique<exec::team>(*o.pool, o.lane_threads)
                                 : std::make_unique<exec::team>(o.lane_threads);
            if (o.lane_pin) {
                // The OpenMP backend keeps this lane's team threads, so pinning each once holds
                // for the whole run.
                const auto cpus = exec::allowed_cpus();
                team->run([&](exec::region& region) {
                    exec::pin_current_thread(
                        cpus[(l * o.lane_threads + region.worker()) % cpus.size()]);
                });
            }
            // The lane's caller thread on CPU l; the pool's workers follow the callers.
            if (o.pool && o.exec_pin) {
                const auto cpus = exec::allowed_cpus();
                exec::pin_current_thread(cpus[l % cpus.size()]);
            }
            try {
                for (size_t q; (q = next.fetch_add(1)) < n;) {
                    auto& res = p.queries[q];
                    res.lane = l;
                    if (open) {
                        res.arrival_ms = (*o.arrivals)[q];
                        std::this_thread::sleep_until(
                            wall_start +
                            std::chrono::duration_cast<clock::duration>(
                                std::chrono::duration<double, std::milli>(res.arrival_ms)));
                        if (o.drain_deadline_ms > 0 &&
                            since(wall_start, clock::now()) > o.drain_deadline_ms) {
                            res.censored = true;  // past the drain deadline: not run
                            continue;
                        }
                    }
                    const auto start = clock::now();
                    if (o.oldest_first)
                        team->set_priority(q);  // the oldest query in flight goes first
                    res.ids = r.searcher->search(
                        *team, b.query(q), b.tokens, r.k, r.params, r.options, &res.trace);
                    const auto end = clock::now();
                    res.ms = since(start, end);
                    res.start_ms = since(wall_start, start);
                    // Open loop: from the arrival, including the wait for a free lane.
                    res.latency_ms = open ? since(wall_start, end) - res.arrival_ms : res.ms;
                }
            } catch (...) {
                std::lock_guard<std::mutex> lock(failure_mutex);
                if (!failure)
                    failure = std::current_exception();
                next = n;
            }
        });
    for (auto& w : workers)
        w.join();
    if (failure)
        std::rethrow_exception(failure);
    p.wall_ms = since(wall_start, clock::now());
    return p;
}

pass pipelined_lanes(const request& r, const batch& b, const lane_options& o) {
    pass p;
    p.queries.resize(b.size());
    std::exception_ptr failure;
    std::mutex failure_mutex;
    std::atomic<size_t> shared_next{0};
    const auto wall_start = clock::now();
    std::vector<std::thread> workers;
    for (size_t l = 0; l < o.lanes; ++l)
        workers.emplace_back([&, l] {
            try {
                omp_set_dynamic(0);
                omp_set_num_threads(int(o.lane_threads));
                auto team = o.pool ? std::make_unique<exec::team>(*o.pool, o.lane_threads)
                                   : std::make_unique<exec::team>(o.lane_threads);
                if (o.pool && o.exec_pin) {
                    const auto cpus = exec::allowed_cpus();
                    exec::pin_current_thread(cpus[l % cpus.size()]);
                }
                // The lanes share the batch: each takes the next unclaimed query.
                pipelined_shared(r, b, *team, shared_next, p.queries, wall_start, l);
            } catch (...) {
                std::lock_guard<std::mutex> lock(failure_mutex);
                if (!failure)
                    failure = std::current_exception();
            }
        });
    for (auto& w : workers)
        w.join();
    if (failure)
        std::rethrow_exception(failure);
    p.wall_ms = since(wall_start, clock::now());
    return p;
}

}  // namespace mars::search
