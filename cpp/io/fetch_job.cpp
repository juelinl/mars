// fetch_job, a stage's reads submitted now and consumed later (early low-plane reads), and
// fetch_trickle, reads added during a team region and consumed after it (io/fetch.hpp).
#include "io/fetch.hpp"
#include "io/fetch_worker.hpp"

namespace mars::io {
using namespace fetch_detail;

struct fetch_job::impl {
    std::unique_ptr<read_plan> plan;
    size_t budget = 0;  // IOPOLL: most reads a worker keeps at the device (poll_budget)
    striped_file file;
    fetch_slot slot = fetch_slot::kFlat;
    clock::time_point submitted;
    // Per worker: its reads and their arena offsets.
    std::vector<worker_reads> workers;
    std::vector<size_t> sent,
        limit;  // per worker: reads enqueued; most in flight at once (slot_limit)
    std::vector<std::vector<size_t>>
        remaining;  // per worker and read: pieces still in flight (striped files)
};

fetch_job::fetch_job() : state_(std::make_unique<impl>()) {}

fetch_job::~fetch_job() = default;
fetch_job::fetch_job(fetch_job&&) noexcept = default;
fetch_job& fetch_job::operator=(fetch_job&&) noexcept = default;

bool fetch_job::submitted() const {
    return state_ && state_->plan;
}

void fetch_job::submit(const exec::team& team,
                       const striped_file& file,
                       std::vector<fetch_extent> extents,
                       fetch_slot slot,
                       const fetch_config& config) {
    auto& state = *state_;
    if (state.plan)
        throw std::logic_error("fetch_job: submitted twice");
    state.plan = std::make_unique<read_plan>(std::move(extents), config);
    state.plan->balance(team.size());
    state.file = file;
    state.slot = slot;
    state.budget = poll_budget(config.uring);
    state.submitted = clock::now();
    state.workers.assign(team.size(), {});
    state.sent.assign(team.size(), 0);
    state.limit.assign(team.size(), 0);
    state.remaining.assign(team.size(), {});
    team.run([&](exec::region& region) {
        const size_t tid = region.worker();
        auto& scratch = region.local<worker_fetch>();
        auto& worker = state.workers[tid];
        const size_t need = state.plan->assign(tid, region.size(), worker.mine, worker.at);
        state.remaining[tid].assign(worker.mine.size(), 0);
        if (worker.mine.empty())
            return;
        try {
            worker.base = arena_for(scratch, slot, need);
            auto& ring = ring_for(scratch, config.uring);
            state.limit[tid] = slot_limit(worker.mine.size(), tid, config.uring);
            // Everything that fits now, in one submission; consume() sends the rest.
            for (size_t& j = state.sent[tid]; j < worker.mine.size(); ++j) {
                const auto& extent = state.plan->reads[worker.mine[j]];
                if (!can_queue(scratch, slot, extent.bytes, state.limit[tid], state.budget))
                    break;
                state.remaining[tid][j] = enqueue_pieces(
                    scratch, slot, state.file, worker.base + worker.at[j], extent, j);
            }
            ring.flush();
        } catch (...) {
            region.fail(std::current_exception());
        }
    });
}

void fetch_job::consume(const exec::team& team,
                        const fetch_consumer& consume,
                        fetch_timing* timing,
                        std::vector<const uint8_t*>* records_out) {
    auto& state = *state_;
    if (!state.plan)
        throw std::logic_error("fetch_job: consumed before submit");
    if (state.workers.size() != team.size())
        throw std::logic_error("fetch_job: consumed on another team");
    const auto& plan = *state.plan;
    std::vector<const uint8_t*> records(plan.items.size(), nullptr);
    const auto started = clock::now();
    std::vector<double> fetched(team.size(), 0), computed(team.size(), 0), blocked(team.size(), 0);
    team.run([&](exec::region& region) {
        const size_t tid = region.worker(), stride = region.size();
        const double blocked_from = uring_reader::thread_blocked_ms();
        auto& scratch = region.local<worker_fetch>();
        auto& worker = state.workers[tid];
        ring_set* ring = nullptr;
        std::exception_ptr error;
        try {
            auto deliver = [&](size_t j) {
                const auto start = clock::now();
                plan.deliver(worker.mine[j], worker.base + worker.at[j], tid, consume, records);
                computed[tid] += ms_since(start);
            };
            if (!worker.mine.empty()) {
                ring = scratch.ring.get();
                size_t& sent = state.sent[tid];
                const size_t limit = state.limit[tid];
                auto top_up = [&] {
                    bool any = false;
                    for (; sent < worker.mine.size(); ++sent) {
                        const auto& extent = plan.reads[worker.mine[sent]];
                        if (!can_queue(scratch, state.slot, extent.bytes, limit, state.budget))
                            break;
                        state.remaining[tid][sent] = enqueue_pieces(scratch,
                                                                    state.slot,
                                                                    state.file,
                                                                    worker.base + worker.at[sent],
                                                                    extent,
                                                                    sent);
                        any = true;
                    }
                    if (any)
                        ring->flush();
                };
                auto& remaining = state.remaining[tid];
                for (size_t left = worker.mine.size(); left;) {
                    top_up();
                    // Nothing of ours in flight: other slots' reads hold the ring or the budget.
                    while (!scratch.outstanding(state.slot)) {
                        receive_any(scratch);
                        top_up();
                    }
                    const auto done = wait_slot(scratch, state.slot);
                    check(done);
                    const size_t j = index_of(done.tag);
                    if (--remaining[j])
                        continue;  // more pieces of read j in flight
                    deliver(j);
                    --left;
                }
            }
            fetched[tid] = ms_since(started);
        } catch (...) {
            error = std::current_exception();
            try {
                if (ring)
                    drain_slot(scratch, state.slot);
            } catch (...) {
            }
        }
        blocked[tid] = uring_reader::thread_blocked_ms() - blocked_from;
        if (!error)
            try {
                for (size_t k = tid; k < plan.empty.size(); k += stride)
                    consume(plan.empty[k], nullptr, tid);
            } catch (...) {
                error = std::current_exception();
            }
        if (error)
            region.fail(error);
    });
    if (timing) {
        plan.summarize(timing);
        timing->span_ms = ms_since(started);
        timing->fetch_ms = *std::max_element(fetched.begin(), fetched.end());
        timing->compute_ms = *std::max_element(computed.begin(), computed.end());
        timing->blocked_ms = std::accumulate(blocked.begin(), blocked.end(), 0.0);
    }
    if (records_out)
        *records_out = std::move(records);
    state.plan.reset();
}

// fetch_trickle's state: per worker, the added batches (read plans and their items' ids) and
// their reads in the order added. Reads are queued in that order as the ring, the slot's limit
// and the IOPOLL budget allow, from add() and from consume().
struct fetch_trickle::impl {
    // One read: its batch (plan), its index in that plan, its arena offset, pieces in flight.
    struct read_ref {
        size_t plan = 0, index = 0, at = 0, remaining = 0;
    };

    // One worker's batches and reads; `used` of its arena's `capacity` bytes are taken, and its
    // first `sent` reads are queued.
    struct worker_state {
        std::vector<read_plan> plans;
        std::vector<std::vector<size_t>> ids;
        std::vector<read_ref> reads;
        size_t used = 0, sent = 0, capacity = 0;
        uint8_t* base = nullptr;
    };

    std::vector<worker_state> workers;
    striped_file file;
    fetch_slot slot = fetch_slot::kResidualAlt;
    fetch_config config;
    size_t limit = 0, budget = 0;
    bool begun = false;
    clock::time_point started;

    // Queues worker w's unsent reads while they fit, in one submission.
    void top_up(worker_fetch& scratch, worker_state& worker) {
        bool any = false;
        for (; worker.sent < worker.reads.size(); ++worker.sent) {
            auto& read = worker.reads[worker.sent];
            const auto& extent = worker.plans[read.plan].reads[read.index];
            if (!can_queue(scratch, slot, extent.bytes, limit, budget))
                break;
            read.remaining =
                enqueue_pieces(scratch, slot, file, worker.base + read.at, extent, worker.sent);
            any = true;
        }
        if (any)
            scratch.ring->flush();
    }
};

fetch_trickle::fetch_trickle() : state_(std::make_unique<impl>()) {}

fetch_trickle::~fetch_trickle() = default;
fetch_trickle::fetch_trickle(fetch_trickle&&) noexcept = default;
fetch_trickle& fetch_trickle::operator=(fetch_trickle&&) noexcept = default;

bool fetch_trickle::begun() const {
    return state_ && state_->begun;
}

void fetch_trickle::begin(const exec::team& team,
                          const striped_file& file,
                          fetch_slot slot,
                          const fetch_config& config,
                          size_t capacity) {
    auto& state = *state_;
    if (state.begun)
        throw std::logic_error("fetch_trickle: begun twice");
    state.file = file;
    state.slot = slot;
    state.config = config;
    state.limit = slot_limit(0, 0, config.uring);
    state.budget = poll_budget(config.uring);
    state.workers.assign(team.size(), {});
    capacity = std::max(capacity, kPageBytes);
    for (size_t worker = 0; worker < team.size(); ++worker) {
        auto& scratch = team.local<worker_fetch>(worker);
        if (scratch.outstanding(slot))
            throw std::logic_error("fetch_trickle: the slot has reads in flight");
        state.workers[worker].base = arena_for(scratch, slot, capacity);
        state.workers[worker].capacity = capacity;
    }
    state.started = clock::now();
    state.begun = true;
}

bool fetch_trickle::add(const exec::team& team,
                        size_t worker,
                        const std::vector<fetch_extent>& extents,
                        const std::vector<size_t>& ids) {
    auto& state = *state_;
    if (!state.begun)
        throw std::logic_error("fetch_trickle: add before begin");
    auto& worker_state = state.workers.at(worker);
    read_plan plan(extents, state.config);
    size_t need = 0;
    for (const auto& read : plan.reads)
        need += read.bytes;
    if (worker_state.used + need > worker_state.capacity)
        return false;
    const size_t plan_index = worker_state.plans.size();
    for (size_t index = 0; index < plan.reads.size(); ++index) {
        worker_state.reads.push_back({plan_index, index, worker_state.used, 0});
        worker_state.used += plan.reads[index].bytes;
    }
    worker_state.plans.push_back(std::move(plan));
    worker_state.ids.push_back(ids);
    auto& scratch = team.local<worker_fetch>(worker);
    ring_for(scratch, state.config.uring);
    state.top_up(scratch, worker_state);
    return true;
}

void fetch_trickle::consume(const exec::team& team,
                            const fetch_consumer& consume,
                            fetch_timing* timing) {
    auto& state = *state_;
    if (!state.begun)
        throw std::logic_error("fetch_trickle: consumed before begin");
    if (state.workers.size() != team.size())
        throw std::logic_error("fetch_trickle: consumed on another team");
    std::vector<double> fetched(team.size(), 0), blocked(team.size(), 0);
    team.run([&](exec::region& region) {
        const size_t tid = region.worker();
        const double blocked_from = uring_reader::thread_blocked_ms();
        auto& scratch = region.local<worker_fetch>();
        auto& worker = state.workers[tid];
        std::exception_ptr error;
        try {
            std::vector<std::vector<const uint8_t*>> records(worker.plans.size());
            for (size_t plan_index = 0; plan_index < worker.plans.size(); ++plan_index)
                records[plan_index].assign(worker.plans[plan_index].items.size(), nullptr);
            for (size_t left = worker.reads.size(); left;) {
                state.top_up(scratch, worker);
                while (
                    !scratch.outstanding(state.slot)) {  // the ring is held by other slots' reads
                    receive_any(scratch);
                    state.top_up(scratch, worker);
                }
                const auto done = wait_slot(scratch, state.slot);
                check(done);
                const auto& ref = worker.reads[index_of(done.tag)];
                if (--worker.reads[index_of(done.tag)].remaining)
                    continue;
                const auto& ids = worker.ids[ref.plan];
                worker.plans[ref.plan].deliver(
                    ref.index,
                    worker.base + ref.at,
                    tid,
                    [&](size_t i, const uint8_t* data, size_t worker) {
                        consume(ids[i], data, worker);
                    },
                    records[ref.plan]);
                --left;
            }
            fetched[tid] = ms_since(state.started);
            for (size_t plan_index = 0; plan_index < worker.plans.size(); ++plan_index)
                for (size_t i : worker.plans[plan_index].empty)
                    consume(worker.ids[plan_index][i], nullptr, tid);
        } catch (...) {
            error = std::current_exception();
            try {
                if (scratch.ring)
                    drain_slot(scratch, state.slot);
            } catch (...) {
            }
        }
        blocked[tid] = uring_reader::thread_blocked_ms() - blocked_from;
        if (error)
            region.fail(error);
    });
    if (timing) {
        timing->reads = timing->bytes = 0;
        for (const auto& worker : state.workers)
            for (const auto& plan : worker.plans) {
                timing->reads += plan.reads.size();
                for (const auto& rd : plan.reads)
                    timing->bytes += rd.bytes;
            }
        timing->span_ms = ms_since(state.started);
        timing->fetch_ms = *std::max_element(fetched.begin(), fetched.end());
        timing->blocked_ms = std::accumulate(blocked.begin(), blocked.end(), 0.0);
    }
    state.workers.clear();
    state.begun = false;
}
}  // namespace mars::io
