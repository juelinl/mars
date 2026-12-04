// The IVF partition loader (storage/partition_prefetch.hpp): planning a query's bucket reads,
// the pread reader threads, and the ready queue the compute workers take from.
#include "storage/partition_prefetch.hpp"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include "io/fetch.hpp"

namespace mars::storage {
struct partition_prefetch::impl {
    // A bucket of a read: its position in the query's list and its id.
    struct member {
        size_t ordinal, cid;
    };

    // One read: an extent of the file and the buckets it covers.
    struct job {
        uint64_t offset;
        size_t bytes;
        std::vector<member> members;
    };

    const persisted_ivf& file;
    const size_t coalesce_bytes;
    // Coalescing also reads through gaps up to this size (extra bytes for fewer reads).
    const size_t gap_bytes;
    io::aligned_buffer_pool pool;
    mutable std::mutex mutex;
    std::condition_variable work_ready, buffer_ready, drained;
    std::vector<std::thread> threads;
    std::vector<job> jobs;
    std::deque<item> ready;
    size_t next = 0, busy = 0;
    bool barrier = false;
    bool active = false, cancelled = false, stop = false;
    // Streaming state: closed once no more buckets can be added. Jobs and trace rows are
    // reserved up front, so that reader threads may read them while add() appends under the
    // lock.
    bool closed = true;
    std::vector<uint8_t> submitted;
    std::vector<size_t> submitted_list;
    size_t next_ordinal = 0;
    std::exception_ptr failure;
    counters count;
    std::chrono::steady_clock::time_point load_started;
    // Timeline: one row per job; job_of maps a bucket's ordinal to its job.
    const bool tracing;
    std::vector<read_trace> trace;
    std::vector<size_t> job_of;

    double since_start() const {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                         load_started)
            .count();
    }

    impl(const persisted_ivf& f, const partition_settings& p)
        : file(f),
          coalesce_bytes(p.coalesce_bytes),
          gap_bytes(p.gap_bytes),
          tracing(p.fetch_trace) {
        const size_t workers = p.io_workers, cap = p.coalesce_bytes;
        if (!workers || workers > 256 || !f.has_partition_reader() || cap % 4096)
            throw std::invalid_argument("partition prefetch configuration");
        try {
            for (size_t i = 0; i < workers; ++i)
                threads.emplace_back([this] { run(); });
        } catch (...) {
            shutdown();
            throw;
        }
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
            cancelled = true;
        }
        work_ready.notify_all();
        buffer_ready.notify_all();
        for (auto& t : threads)
            if (t.joinable())
                t.join();
    }

    ~impl() { shutdown(); }

    // Plans a whole query's reads: the buckets become jobs, sorted by offset and merged when
    // coalescing.
    void plan(const std::vector<size_t>& clusters) {
        const auto start = std::chrono::steady_clock::now();
        std::vector<job> sorted;
        sorted.reserve(clusters.size());
        for (size_t i = 0; i < clusters.size(); ++i) {
            auto extent = file.cluster_extent(clusters[i]);
            sorted.push_back({extent.offset, extent.bytes, {{i, clusters[i]}}});
            count.independent_bytes += extent.bytes;
        }
        // Without coalescing, the jobs keep the query's bucket order. Either way, the union of the
        // extents is counted (unique_bytes), which separates page duplication from content reuse
        // across queries.
        if (!coalesce_bytes)
            jobs = sorted;
        std::stable_sort(sorted.begin(), sorted.end(), [](const job& a, const job& b) {
            return a.offset < b.offset;
        });
        uint64_t end = 0;
        for (const auto& j : sorted)
            if (j.bytes) {
                const auto limit = j.offset + j.bytes;
                if (limit > end)
                    count.unique_bytes += limit - std::max(j.offset, end);
                end = std::max(end, limit);
            }
        if (coalesce_bytes) {
            for (auto& j : sorted) {
                if (!jobs.empty() && j.bytes && jobs.back().bytes) {
                    auto& previous = jobs.back();
                    const auto limit =
                        std::max(previous.offset + previous.bytes, j.offset + j.bytes);
                    if (j.offset <= previous.offset + previous.bytes + gap_bytes &&
                        limit - previous.offset <= coalesce_bytes) {
                        previous.bytes = size_t(limit - previous.offset);
                        previous.members.push_back(j.members.front());
                        continue;
                    }
                }
                jobs.push_back(std::move(j));
            }
        }
        count.peak_ready = ready.size();
        for (const auto& j : jobs)
            if (j.bytes) {
                ++count.planned_reads;
                count.planned_bytes += j.bytes;
            }
        if (tracing) {
            trace.assign(jobs.size(), {});
            job_of.assign(clusters.size(), SIZE_MAX);
            for (size_t j = 0; j < jobs.size(); ++j) {
                trace[j].bytes = jobs[j].bytes;
                trace[j].members = jobs[j].members.size();
                for (const auto& m : jobs[j].members)
                    job_of[m.ordinal] = j;
            }
        }
        count.plan_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                .count();
    }

    // Streaming, with the lock held: plans the buckets not yet submitted, coalesced within this
    // batch, and appends them as jobs.
    void add_locked(const std::vector<size_t>& clusters) {
        const auto start = std::chrono::steady_clock::now();
        std::vector<job> batch;
        for (size_t cid : clusters) {
            if (cid >= submitted.size())
                throw std::out_of_range("streamed cluster id");
            if (submitted[cid])
                continue;
            submitted[cid] = 1;
            submitted_list.push_back(cid);
            auto extent = file.cluster_extent(cid);
            batch.push_back({extent.offset, extent.bytes, {{next_ordinal++, cid}}});
            count.independent_bytes += extent.bytes;
        }
        std::stable_sort(batch.begin(), batch.end(), [](const job& a, const job& b) {
            return a.offset < b.offset;
        });
        const size_t first = jobs.size();
        for (auto& j : batch) {
            if (coalesce_bytes && jobs.size() > first && j.bytes && jobs.back().bytes) {
                auto& previous = jobs.back();
                const auto limit = std::max(previous.offset + previous.bytes, j.offset + j.bytes);
                if (j.offset <= previous.offset + previous.bytes + gap_bytes &&
                    limit - previous.offset <= coalesce_bytes) {
                    previous.bytes = size_t(limit - previous.offset);
                    previous.members.push_back(j.members.front());
                    continue;
                }
            }
            if (jobs.size() == jobs.capacity())
                throw std::logic_error("streamed job capacity exceeded");
            jobs.push_back(std::move(j));
        }
        for (size_t k = first; k < jobs.size(); ++k) {
            const auto& j = jobs[k];
            if (j.bytes) {
                ++count.planned_reads;
                count.planned_bytes += j.bytes;
            }
            if (tracing) {
                if (trace.size() == trace.capacity())
                    throw std::logic_error("streamed trace capacity exceeded");
                trace.push_back({});
                trace.back().bytes = j.bytes;
                trace.back().members = j.members.size();
                for (const auto& m : j.members) {
                    if (m.ordinal >= job_of.size())
                        job_of.resize(m.ordinal + 1, SIZE_MAX);
                    job_of[m.ordinal] = k;
                }
            }
        }
        count.plan_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                .count();
    }

    // With the lock held: the query's load span, once every read has finished.
    void report_locked() {
        count.load_span_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - load_started)
                                 .count();
    }

    // A reader thread reads one job at a time with pread and publishes its buckets.
    void run() {
        for (;;) {
            size_t selected;
            {
                std::unique_lock<std::mutex> lock(mutex);
                work_ready.wait(
                    lock, [&] { return stop || (active && !cancelled && next < jobs.size()); });
                if (stop)
                    return;
                selected = next++;
                ++busy;
            }
            const auto& task = jobs[selected];
            std::vector<item> results;
            std::exception_ptr error;
            auto start = std::chrono::steady_clock::now();
            try {
                std::shared_ptr<io::aligned_buffer> owner;
                if (task.bytes)
                    owner = pool.acquire(task.bytes);
                file.read_partition_extent(task.offset,
                                           task.bytes,
                                           owner ? owner->data : nullptr,
                                           owner ? owner->capacity : 0);
                results.reserve(task.members.size());
                for (const auto& member : task.members) {
                    auto view = file.partition_view(
                        member.cid, task.offset, owner ? owner->data : nullptr, task.bytes);
                    results.push_back({member.ordinal, owner, view, member.cid});
                }
            } catch (...) {
                error = std::current_exception();
            }
            const double elapsed =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                    .count();
            bool terminal = false;
            size_t published = 0;
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (error) {
                    if (!failure)
                        failure = error;
                    cancelled = true;
                } else if (!cancelled) {
                    try {
                        for (auto& result : results) {
                            ready.push_back(std::move(result));
                            ++published;
                        }
                        count.peak_ready = std::max(count.peak_ready, ready.size());
                    } catch (...) {
                        if (!failure)
                            failure = std::current_exception();
                        cancelled = true;
                    }
                }
                if (task.bytes) {
                    ++count.reads;
                    count.read_bytes += task.bytes;
                }
                count.load_work_ms += elapsed;
                results.clear();
                --busy;
                terminal = cancelled || (closed && next == jobs.size() && !busy);
                if (terminal)
                    count.load_span_ms = std::chrono::duration<double, std::milli>(
                                             std::chrono::steady_clock::now() - load_started)
                                             .count();
            }
            if (terminal) {
                buffer_ready.notify_all();
                drained.notify_all();
            } else
                for (size_t i = 0; i < published; ++i)
                    buffer_ready.notify_one();
        }
    }
};

partition_prefetch::partition_prefetch(const persisted_ivf& f, const partition_settings& partition)
    : state_(std::make_unique<impl>(f, partition)) {}

partition_prefetch::~partition_prefetch() = default;

void partition_prefetch::begin(const std::vector<size_t>& clusters) {
    auto& s = *state_;
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        if (s.active || s.busy || !s.ready.empty())
            throw std::logic_error("partition query not drained");
        s.jobs.clear();
        s.next = 0;
        s.barrier = false;
        s.failure = nullptr;
        s.cancelled = false;
        s.count = {};
        s.closed = true;
        s.plan(clusters);
        s.active = true;
        s.load_started = std::chrono::steady_clock::now();
    }
    s.work_ready.notify_all();
    s.buffer_ready.notify_all();
}

void partition_prefetch::begin_stream() {
    auto& s = *state_;
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        if (s.active || s.busy || !s.ready.empty())
            throw std::logic_error("partition query not drained");
        const size_t clusters = s.file.info().clusters;
        if (s.submitted.size() != clusters)
            s.submitted.assign(clusters, 0);
        for (size_t cid : s.submitted_list)
            s.submitted[cid] = 0;
        s.submitted_list.clear();
        s.next_ordinal = 0;
        s.jobs.clear();
        s.jobs.reserve(clusters);
        s.next = 0;
        s.barrier = false;
        s.failure = nullptr;
        s.cancelled = false;
        s.count = {};
        if (s.tracing) {
            s.trace.clear();
            s.trace.reserve(clusters);
            s.job_of.clear();
        }
        s.closed = false;
        s.active = true;
        s.load_started = std::chrono::steady_clock::now();
    }
}

void partition_prefetch::add(const std::vector<size_t>& clusters) {
    auto& s = *state_;
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        if (!s.active || s.closed)
            throw std::logic_error("partition stream not open");
        if (s.cancelled)
            return;
        s.add_locked(clusters);
    }
    s.work_ready.notify_all();
}

void partition_prefetch::close() {
    auto& s = *state_;
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        s.closed = true;
        if (!s.busy && s.next == s.jobs.size())
            s.report_locked();
    }
    s.work_ready.notify_all();
    s.buffer_ready.notify_all();
    s.drained.notify_all();
}

void partition_prefetch::wait_loaded() {
    auto& s = *state_;
    std::unique_lock<std::mutex> lock(s.mutex);
    if (!s.active)
        throw std::logic_error("partition query not active");
    s.barrier = true;
    s.work_ready.notify_all();
    s.drained.wait(
        lock, [&] { return !s.busy && (s.cancelled || (s.closed && s.next == s.jobs.size())); });
    if (s.failure)
        std::rethrow_exception(s.failure);
    if (s.cancelled)
        throw std::runtime_error("partition load cancelled");
}

partition_prefetch::item partition_prefetch::take() {
    auto& s = *state_;
    auto start = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> lock(s.mutex);
    s.buffer_ready.wait(lock, [&] {
        return !s.active || s.cancelled || !s.ready.empty() ||
               (s.closed && s.next == s.jobs.size() && !s.busy);
    });
    s.count.wait_work_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (s.failure)
        std::rethrow_exception(s.failure);
    if (s.cancelled || s.ready.empty())
        throw std::runtime_error("partition stream exhausted/cancelled");
    auto result = std::move(s.ready.front());
    s.ready.pop_front();
    if (s.tracing && result.ordinal < s.job_of.size() && s.job_of[result.ordinal] != SIZE_MAX) {
        auto& row = s.trace[s.job_of[result.ordinal]];
        const double now = s.since_start();
        if (row.first_take_ms < 0)
            row.first_take_ms = now;
        row.last_take_ms = now;
    }
    s.work_ready.notify_one();
    return result;
}

void partition_prefetch::finish(bool cancel) {
    auto& s = *state_;
    std::exception_ptr error;
    {
        std::unique_lock<std::mutex> lock(s.mutex);
        if (cancel)
            s.cancelled = true;
        s.closed = true;
        s.barrier = true;
        s.work_ready.notify_all();
        s.buffer_ready.notify_all();
        s.drained.wait(lock, [&] {
            return !s.busy && (s.cancelled || (s.closed && s.next == s.jobs.size()));
        });
        s.active = false;
        s.ready.clear();
        error = s.failure;
    }
    s.buffer_ready.notify_all();
    if (error)
        std::rethrow_exception(error);
}

partition_prefetch::counters partition_prefetch::stats() const {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.mutex);
    auto result = s.count;
    result.pool = s.pool.stats();
    if (s.tracing)
        result.trace = s.trace;
    return result;
}
}  // namespace mars::storage
