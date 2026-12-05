// The scheduling policies of schedule.hpp.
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

double since(clock::time_point start, clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}
}  // namespace

pass sequential(const request& request,
                const batch& batch,
                const exec::team& team,
                const query_wrapper& around) {
    pass pass_result;
    pass_result.queries.resize(batch.size());
    const auto pass_start = clock::now();
    for (size_t i = 0; i < batch.size(); ++i) {
        auto& q = pass_result.queries[i];
        auto run = [&]() -> const result& {
            const auto start = clock::now();
            q.ids = request.searcher->search(
                team, batch.query(i), batch.tokens, request.settings, &q.trace, &q.scores);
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
    pass_result.wall_ms = since(pass_start, clock::now());
    return pass_result;
}

std::vector<double> continuous_arrivals(double qps, double window_ms, uint64_t seed) {
    std::vector<double> arrival;
    std::mt19937_64 rng(seed);
    std::exponential_distribution<double> gap(qps / 1000.0);
    for (double t = 0; t < window_ms; t += gap(rng))
        arrival.push_back(t);
    return arrival;
}

pass lanes(const request& request, const batch& batch, const lane_options& options) {
    const size_t n = batch.size();
    pass pass_result;
    pass_result.queries.resize(n);
    if (options.arrivals && options.arrivals->size() != n)
        throw std::invalid_argument("lanes: one arrival per batch row");
    const bool open = options.arrivals != nullptr;
    std::atomic<size_t> next{0};
    std::exception_ptr failure;
    std::mutex failure_mutex;
    const auto wall_start = clock::now();
    std::vector<std::thread> workers;
    for (size_t l = 0; l < options.lanes; ++l)
        workers.emplace_back([&, l] {
            // OpenMP code on this lane's thread uses lane_threads threads.
            omp_set_dynamic(0);
            omp_set_num_threads(int(options.lane_threads));
            auto team = options.pool
                            ? std::make_unique<exec::team>(*options.pool, options.lane_threads)
                            : std::make_unique<exec::team>(options.lane_threads);
            if (options.lane_pin) {
                // The OpenMP backend keeps this lane's team threads, so pinning each once holds
                // for the whole run.
                const auto cpus = exec::allowed_cpus();
                team->run([&](exec::region& region) {
                    exec::pin_current_thread(
                        cpus[(l * options.lane_threads + region.worker()) % cpus.size()]);
                });
            }
            // The lane's caller thread on CPU l; the pool's workers follow the callers.
            if (options.pool && options.exec_pin) {
                const auto cpus = exec::allowed_cpus();
                exec::pin_current_thread(cpus[l % cpus.size()]);
            }
            try {
                for (size_t q; (q = next.fetch_add(1)) < n;) {
                    auto& res = pass_result.queries[q];
                    res.lane = l;
                    if (open) {
                        res.arrival_ms = (*options.arrivals)[q];
                        std::this_thread::sleep_until(
                            wall_start +
                            std::chrono::duration_cast<clock::duration>(
                                std::chrono::duration<double, std::milli>(res.arrival_ms)));
                        if (options.drain_deadline_ms > 0 &&
                            since(wall_start, clock::now()) > options.drain_deadline_ms) {
                            res.censored = true;  // past the drain deadline: not run
                            continue;
                        }
                    }
                    const auto start = clock::now();
                    if (options.oldest_first)
                        team->set_priority(q);  // the oldest query in flight goes first
                    res.ids = request.searcher->search(*team,
                                                       batch.query(q),
                                                       batch.tokens,
                                                       request.settings,
                                                       &res.trace,
                                                       &res.scores);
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
    pass_result.wall_ms = since(wall_start, clock::now());
    return pass_result;
}

}  // namespace mars::search
