// fetch_job, a stage's reads submitted now and consumed later (the cross-query pipeline), and
// fetch_trickle, reads added during a team region and consumed after it (io/fetch.hpp).
#include "io/fetch.hpp"
#include "io/fetch_worker.hpp"

namespace mars::io {
using namespace fetch_detail;

struct fetch_job::impl {
    std::unique_ptr<read_plan> plan;
    size_t budget = 0;  // IOPOLL: most reads a worker keeps at the device (poll_budget)
    striped_file file;
    fetch_slot slot = fetch_slot::flat;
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
    auto& s = *state_;
    if (s.plan)
        throw std::logic_error("fetch_job: submitted twice");
    s.plan = std::make_unique<read_plan>(std::move(extents), config);
    s.plan->balance(team.size());
    s.file = file;
    s.slot = slot;
    s.budget = poll_budget(config.uring);
    s.submitted = clock::now();
    s.workers.assign(team.size(), {});
    s.sent.assign(team.size(), 0);
    s.limit.assign(team.size(), 0);
    s.remaining.assign(team.size(), {});
    team.run([&](exec::region& r) {
        const size_t tid = r.worker();
        auto& scratch = r.local<worker_fetch>();
        auto& w = s.workers[tid];
        const size_t need = s.plan->assign(tid, r.size(), w.mine, w.at);
        s.remaining[tid].assign(w.mine.size(), 0);
        if (w.mine.empty())
            return;
        try {
            w.base = arena_for(scratch, slot, need);
            auto& ring = ring_for(scratch, config.uring);
            s.limit[tid] = slot_limit(w.mine.size(), tid, config.uring);
            // Everything that fits now, in one submission; consume() sends the rest.
            for (size_t& j = s.sent[tid]; j < w.mine.size(); ++j) {
                const auto& e = s.plan->reads[w.mine[j]];
                if (!can_queue(scratch, slot, e.bytes, s.limit[tid], s.budget))
                    break;
                s.remaining[tid][j] = enqueue_pieces(scratch, slot, s.file, w.base + w.at[j], e, j);
            }
            ring.flush();
        } catch (...) {
            r.fail(std::current_exception());
        }
    });
}

void fetch_job::consume(const exec::team& team,
                        const fetch_consumer& consume,
                        fetch_timing* timing,
                        std::vector<const uint8_t*>* records_out) {
    auto& s = *state_;
    if (!s.plan)
        throw std::logic_error("fetch_job: consumed before submit");
    if (s.workers.size() != team.size())
        throw std::logic_error("fetch_job: consumed on another team");
    const auto& plan = *s.plan;
    std::vector<const uint8_t*> records(plan.items.size(), nullptr);
    const auto started = clock::now();
    std::vector<double> fetched(team.size(), 0), computed(team.size(), 0), blocked(team.size(), 0);
    team.run([&](exec::region& r) {
        const size_t tid = r.worker(), stride = r.size();
        const double blocked_from = uring_reader::thread_blocked_ms();
        auto& scratch = r.local<worker_fetch>();
        auto& w = s.workers[tid];
        ring_set* ring = nullptr;
        std::exception_ptr error;
        try {
            auto deliver = [&](size_t j) {
                const auto t = clock::now();
                plan.deliver(w.mine[j], w.base + w.at[j], tid, consume, records);
                computed[tid] += ms_since(t);
            };
            if (!w.mine.empty()) {
                ring = scratch.ring.get();
                size_t& sent = s.sent[tid];
                const size_t limit = s.limit[tid];
                auto top_up = [&] {
                    bool any = false;
                    for (; sent < w.mine.size(); ++sent) {
                        const auto& e = plan.reads[w.mine[sent]];
                        if (!can_queue(scratch, s.slot, e.bytes, limit, s.budget))
                            break;
                        s.remaining[tid][sent] =
                            enqueue_pieces(scratch, s.slot, s.file, w.base + w.at[sent], e, sent);
                        any = true;
                    }
                    if (any)
                        ring->flush();
                };
                auto& remaining = s.remaining[tid];
                for (size_t left = w.mine.size(); left;) {
                    top_up();
                    // Nothing of ours in flight: other slots' reads hold the ring or the budget.
                    while (!scratch.outstanding(s.slot)) {
                        receive_any(scratch);
                        top_up();
                    }
                    const auto done = wait_slot(scratch, s.slot);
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
                    drain_slot(scratch, s.slot);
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
            r.fail(error);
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
    s.plan.reset();
}

// fetch_trickle's state: per worker, the added batches (read plans and their items' ids) and
// their reads in the order added. Reads are queued in that order as the ring, the slot's limit
// and the IOPOLL budget allow, from add() and from consume().
struct fetch_trickle::impl {
    // One read: its batch (plan), its index in that plan, its arena offset, pieces in flight.
    struct read_ref {
        size_t plan = 0, g = 0, at = 0, remaining = 0;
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
    fetch_slot slot = fetch_slot::residual_alt;
    fetch_config config;
    size_t limit = 0, budget = 0;
    bool begun = false;
    clock::time_point started;

    // Queues worker w's unsent reads while they fit, in one submission.
    void top_up(worker_fetch& scratch, worker_state& w) {
        bool any = false;
        for (; w.sent < w.reads.size(); ++w.sent) {
            auto& r = w.reads[w.sent];
            const auto& e = w.plans[r.plan].reads[r.g];
            if (!can_queue(scratch, slot, e.bytes, limit, budget))
                break;
            r.remaining = enqueue_pieces(scratch, slot, file, w.base + r.at, e, w.sent);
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
    auto& s = *state_;
    if (s.begun)
        throw std::logic_error("fetch_trickle: begun twice");
    s.file = file;
    s.slot = slot;
    s.config = config;
    s.limit = slot_limit(0, 0, config.uring);
    s.budget = poll_budget(config.uring);
    s.workers.assign(team.size(), {});
    capacity = std::max(capacity, page_bytes);
    for (size_t w = 0; w < team.size(); ++w) {
        auto& scratch = team.local<worker_fetch>(w);
        if (scratch.outstanding(slot))
            throw std::logic_error("fetch_trickle: the slot has reads in flight");
        s.workers[w].base = arena_for(scratch, slot, capacity);
        s.workers[w].capacity = capacity;
    }
    s.started = clock::now();
    s.begun = true;
}

bool fetch_trickle::add(const exec::team& team,
                        size_t worker,
                        const std::vector<fetch_extent>& extents,
                        const std::vector<size_t>& ids) {
    auto& s = *state_;
    if (!s.begun)
        throw std::logic_error("fetch_trickle: add before begin");
    auto& w = s.workers.at(worker);
    read_plan plan(extents, s.config);
    size_t need = 0;
    for (const auto& r : plan.reads)
        need += r.bytes;
    if (w.used + need > w.capacity)
        return false;
    const size_t p = w.plans.size();
    for (size_t g = 0; g < plan.reads.size(); ++g) {
        w.reads.push_back({p, g, w.used, 0});
        w.used += plan.reads[g].bytes;
    }
    w.plans.push_back(std::move(plan));
    w.ids.push_back(ids);
    auto& scratch = team.local<worker_fetch>(worker);
    ring_for(scratch, s.config.uring);
    s.top_up(scratch, w);
    return true;
}

void fetch_trickle::consume(const exec::team& team,
                            const fetch_consumer& consume,
                            fetch_timing* timing) {
    auto& s = *state_;
    if (!s.begun)
        throw std::logic_error("fetch_trickle: consumed before begin");
    if (s.workers.size() != team.size())
        throw std::logic_error("fetch_trickle: consumed on another team");
    std::vector<double> fetched(team.size(), 0), blocked(team.size(), 0);
    team.run([&](exec::region& r) {
        const size_t tid = r.worker();
        const double blocked_from = uring_reader::thread_blocked_ms();
        auto& scratch = r.local<worker_fetch>();
        auto& w = s.workers[tid];
        std::exception_ptr error;
        try {
            std::vector<std::vector<const uint8_t*>> records(w.plans.size());
            for (size_t p = 0; p < w.plans.size(); ++p)
                records[p].assign(w.plans[p].items.size(), nullptr);
            for (size_t left = w.reads.size(); left;) {
                s.top_up(scratch, w);
                while (!scratch.outstanding(s.slot)) {  // the ring is held by other slots' reads
                    receive_any(scratch);
                    s.top_up(scratch, w);
                }
                const auto done = wait_slot(scratch, s.slot);
                check(done);
                const auto& ref = w.reads[index_of(done.tag)];
                if (--w.reads[index_of(done.tag)].remaining)
                    continue;
                const auto& ids = w.ids[ref.plan];
                w.plans[ref.plan].deliver(
                    ref.g,
                    w.base + ref.at,
                    tid,
                    [&](size_t i, const uint8_t* data, size_t worker) {
                        consume(ids[i], data, worker);
                    },
                    records[ref.plan]);
                --left;
            }
            fetched[tid] = ms_since(s.started);
            for (size_t p = 0; p < w.plans.size(); ++p)
                for (size_t i : w.plans[p].empty)
                    consume(w.ids[p][i], nullptr, tid);
        } catch (...) {
            error = std::current_exception();
            try {
                if (scratch.ring)
                    drain_slot(scratch, s.slot);
            } catch (...) {
            }
        }
        blocked[tid] = uring_reader::thread_blocked_ms() - blocked_from;
        if (error)
            r.fail(error);
    });
    if (timing) {
        timing->reads = timing->bytes = 0;
        for (const auto& w : s.workers)
            for (const auto& plan : w.plans) {
                timing->reads += plan.reads.size();
                for (const auto& rd : plan.reads)
                    timing->bytes += rd.bytes;
            }
        timing->span_ms = ms_since(s.started);
        timing->fetch_ms = *std::max_element(fetched.begin(), fetched.end());
        timing->blocked_ms = std::accumulate(blocked.begin(), blocked.end(), 0.0);
    }
    s.workers.clear();
    s.begun = false;
}
}  // namespace mars::io
