#pragma once
// exec::team: the workers one query runs on, passed explicitly to every parallel stage instead
// of read from OpenMP's per-thread settings.
//
//   team.for_each(n, [&](size_t i, size_t worker) {...});   // dynamic loop
//   team.for_blocks(n, [&](size_t i, size_t worker) {...}); // contiguous blocks
//   team.run([&](exec::region& region) {                          // one body per worker
//       region.for_each(n, [&](size_t i) {...});                  // shared loop, no wait
//   });
//   auto& s = team.local<my_scratch>(worker);  // per-worker, kept across calls
//   auto& w = team.shared<my_workspace>();     // one per team, kept across calls
//
// There are no barriers: a phase boundary is a separate team call. So no call needs all its
// workers running at once, and a backend may run region bodies on fewer threads, or one after
// another; a shared loop then simply hands all remaining items to whoever arrives.
//
// Exceptions thrown by loop items are caught: the loop skips its remaining items and the team
// call rethrows the first exception. Every worker must meet the same sequence of shared loops,
// so a region body must not throw before one of them; it records the error with region::fail.
//
// Scratch types for local and shared must be dedicated structs: two uses of one type share a
// slot.
//
// Two backends. team(workers) runs each call as one OpenMP parallel region of size() threads.
// The region must get exactly that many, so a nested call, which OpenMP runs on one thread, is
// an error. team(pool, workers) posts each call as one exec::pool job, and the caller runs slots
// too (see pool.hpp). Shared loops use an atomic counter with either backend. A call on one
// worker (a one-thread team, or run_on(1)) runs inline on the caller with either backend: no
// pool job, no lock, no OpenMP region.
#include <omp.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>
#include "exec/pool.hpp"

namespace mars::exec {
namespace detail {
// Type-indexed scratch: each type T gets a process-wide index (type_id), and a `slots` vector
// holds at most one T at that index, created on first use.
struct slot_base {
    virtual ~slot_base() = default;
};

template <class T>
struct slot final : slot_base {
    T value{};
};

inline size_t next_type_id() {
    static std::atomic<size_t> next{0};
    return next.fetch_add(1, std::memory_order_relaxed);
}

template <class T>
size_t type_id() {
    static const size_t id = next_type_id();
    return id;
}

using slots = std::vector<std::unique_ptr<slot_base>>;

template <class T>
T& slot_in(slots& table) {
    const size_t id = type_id<T>();
    if (table.size() <= id)
        table.resize(id + 1);
    if (!table[id])
        table[id] = std::make_unique<slot<T>>();
    return static_cast<slot<T>&>(*table[id]).value;
}

// First exception of one team call; later ones are dropped.
struct failure {
    std::atomic<bool> failed{false};
    std::mutex mutex;
    std::exception_ptr error;

    void record(std::exception_ptr exception = std::current_exception()) {
        failed.store(true, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lock(mutex);
        if (!error)
            error = exception;
    }

    void rethrow() {
        if (error)
            std::rethrow_exception(error);
    }
};

// Next-item counters of one team call's shared loops, in the order the region bodies meet them.
struct loop_counters {
    static constexpr size_t kMaxLoops = 8;
    std::array<std::atomic<size_t>, kMaxLoops> next;

    loop_counters() {
        for (auto& counter : next)
            counter.store(0, std::memory_order_relaxed);
    }
};
}  // namespace detail

class team;

// A worker's view of one team.run call.
class region {
public:
    size_t worker() const { return worker_; }

    size_t size() const { return size_; }

    const team& owner() const { return owner_; }

    // True once any item or body of this call has thrown.
    bool failed() const { return failure_.failed.load(std::memory_order_relaxed); }

    // Records `error` as a failure of this call (the first one is rethrown) and returns, so the
    // worker still meets the later shared loops, whose items are then skipped.
    void fail(std::exception_ptr error) { failure_.record(error); }

    // body(i) for items [0, n), shared among the workers in chunks, first come first served.
    // Returns without waiting for the other workers. At most kMaxLoops shared loops per call.
    template <class F>
    void for_each(size_t count, F&& body, size_t chunk = 1) {
        if (loop_ == detail::loop_counters::kMaxLoops)
            throw std::logic_error("exec::region: too many shared loops");
        auto& next = loops_.next[loop_++];
        chunk = std::max<size_t>(chunk, 1);
        for (size_t begin; (begin = next.fetch_add(chunk, std::memory_order_relaxed)) < count;) {
            const size_t end = std::min(count, begin + chunk);
            for (size_t i = begin; i < end; ++i) {
                if (failed())
                    return;
                try {
                    body(i);
                } catch (...) {
                    failure_.record();
                }
            }
        }
    }
    template <class T>
    T& local() const;

private:
    friend class team;

    region(const team& owner,
           size_t worker,
           size_t size,
           detail::failure& failure,
           detail::loop_counters& loops)
        : owner_(owner), worker_(worker), size_(size), failure_(failure), loops_(loops) {}

    const team& owner_;
    size_t worker_, size_, loop_ = 0;
    detail::failure& failure_;
    detail::loop_counters& loops_;
};

class team {
public:
    // OpenMP backend.
    explicit team(size_t workers) : workers_(workers), locals_(workers) {
        if (!workers)
            throw std::invalid_argument("a team needs at least one worker");
    }

    // Pool backend: calls run on the caller plus free workers of `pool`.
    team(pool& shared, size_t workers) : team(workers) { pool_ = &shared; }

    team(const team&) = delete;
    team& operator=(const team&) = delete;

    size_t size() const { return workers_; }

    // Pool backend: lower values get free workers first. With the query's admission order, the
    // oldest query in flight goes first.
    void set_priority(uint64_t priority) { priority_ = priority; }

    // body(region&) once for every worker index, concurrently as far as the backend provides
    // threads.
    template <class F>
    void run(F&& body) const {
        run_on(workers_, std::forward<F>(body));
    }

    // As run, on worker indices [0, min(slots, size())) only: a stage that scales poorly can
    // leave the rest of a shared pool to other queries. Bodies must split static work by
    // region::size(), not size().
    template <class F>
    void run_on(size_t slots, F&& body) const {
        const size_t used = std::max<size_t>(1, std::min(slots, workers_));
        detail::failure failure;
        detail::loop_counters loops;
        auto slot = [&](size_t worker) {
            region worker_region(*this, worker, used, failure, loops);
            try {
                body(worker_region);
            } catch (...) {
                failure.record();
            }
        };
        if (used == 1) {
            // One worker: the caller runs it inline, with no pool job (whose record and open
            // list take the pool's mutex, shared by every lane) and no OpenMP region.
            slot(0);
        } else if (pool_) {
            using slot_fn = decltype(slot);
            pool_->run(
                used,
                priority_,
                [](void* context, size_t worker) { (*static_cast<slot_fn*>(context))(worker); },
                &slot);
        } else {
            const int threads = int(used);
#pragma omp parallel num_threads(threads)
            {
                if (omp_get_num_threads() == threads)
                    slot(size_t(omp_get_thread_num()));
                else if (omp_get_thread_num() == 0)
                    failure.record(std::make_exception_ptr(std::logic_error(
                        "exec::team: region got fewer threads than workers (nested call?)")));
            }
        }
        failure.rethrow();
    }

    // body(i, worker) for i in [0, n), dynamically in chunks.
    template <class F>
    void for_each(size_t n, F&& body, size_t chunk = 1) const {
        if (!n)
            return;
        run([&](region& worker_region) {
            worker_region.for_each(
                n, [&](size_t i) { body(i, worker_region.worker()); }, chunk);
        });
    }

    // body(i, worker) for i in [0, n); worker w takes the w-th of size() contiguous blocks.
    template <class F>
    void for_blocks(size_t n, F&& body) const {
        if (!n)
            return;
        run([&](region& worker_region) {
            const size_t worker = worker_region.worker(), workers = worker_region.size();
            const size_t begin = n * worker / workers, end = n * (worker + 1) / workers;
            for (size_t i = begin; i < end && !worker_region.failed(); ++i)
                body(i, worker);
        });
    }

    // Worker w's instance of T, created on first use and kept for the team's lifetime. Only
    // worker w may call this for w during a team call.
    template <class T>
    T& local(size_t worker) const {
        return detail::slot_in<T>(locals_[worker].slots);
    }

    // The team's single instance of T, created on first use. The lookup is locked; access to
    // the instance is not.
    template <class T>
    T& shared() const {
        std::lock_guard<std::mutex> lock(shared_mutex_);
        return detail::slot_in<T>(shared_);
    }

private:
    struct alignas(64) worker_slots {  // a cache line each, so workers do not share one
        detail::slots slots;
    };

    pool* pool_ = nullptr;
    uint64_t priority_ = 0;
    size_t workers_;
    mutable std::vector<worker_slots> locals_;
    mutable std::mutex shared_mutex_;
    mutable detail::slots shared_;
};

template <class T>
T& region::local() const {
    return owner_.local<T>(worker_);
}
}  // namespace mars::exec
