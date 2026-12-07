// The leaf-owned scan and its reduction (see leaf_owned_scan.hpp): the leaf reads (on the
// team's io_uring rings, or DRAM), the scan into per-range bins, and the partitioned
// reduction into the candidates.
#include "search/stages/ivf_scan/leaf_owned_scan.hpp"
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include "core/aligned_allocator.hpp"
#include "core/token_types.hpp"
#include "exec/team.hpp"
#include "io/fetch.hpp"
#include "kernels/scan/leaf_tile_signs_avx512.hpp"
#include "search/ivf_store.hpp"
#include "search/query_tokens.hpp"
#include "search/stages/ivf_scan/direct_leaf_scan.hpp"
#include "search/stages/ivf_scan/scan_profile.hpp"
#include "search/stages/reduce/bins.hpp"
#include "search/stages/reduce/partitioned.hpp"
#include "storage/persisted_ivf.hpp"

namespace mars::search {
struct leaf_scan_workspace::impl {
    struct alignas(64) worker {
        detail::packed_score_bins bins16;  // the scan's kept entries, by (document range, token)
        detail::partitioned_reduce_scratch partitioned_scratch;
        std::vector<grouped_candidate> top;
        // Parallel top-k selection (select_top): the worker's score range, its counts per score,
        // and where its entries go in the output.
        int score_min = 0, score_max = 0;
        bool integral = true;
        std::vector<uint32_t> counts;
        std::vector<size_t> place;
        size_t equal_place = 0;
        storage::ivf_leaf_buffer fallback;
        leaf_scan_metrics metrics;
        leaf_worker_metrics profile;

        void reset() {
            top.clear();
            metrics = {};
            profile = {};
        }

        size_t capacity_bytes() const { return bins16.capacity_bytes(); }
    };

    std::vector<worker> workers;
    // The top k, best first, when select_top produced it (selected_valid); otherwise merge_tops
    // merges the workers' lists. `equal` holds the ties at the cutoff score.
    std::vector<grouped_candidate> selected, equal;
    bool selected_valid = false;
    size_t inline_reads = 0, inline_read_bytes = 0;  // the last query's reads on the team
    double inline_blocked_ms = 0;

    // O_DIRECT read granularity of the store's partition file (resolved once).
    size_t read_align = 0;

    size_t align(const ivf_store& store) {
        if (!read_align)
            read_align =
                io::direct_align(store.persisted().partition_fd(), store.scan_config().fetch.align);
        return read_align;
    }
};

leaf_scan_workspace::leaf_scan_workspace() : state_(std::make_unique<impl>()) {}

leaf_scan_workspace::~leaf_scan_workspace() = default;

leaf_scan_workspace& team_leaf_workspace(const exec::team& team) {
    return team.shared<leaf_scan_workspace>();
}

namespace {
// The calling thread's last reduce: each worker's final trim-and-sort time and the parallel
// selection's time, for the profile.
std::vector<double>& last_finish_work() {
    thread_local std::vector<double> v;
    return v;
}

double& last_select_ms() {
    thread_local double ms = 0;
    return ms;
}

// The top k of the union of the workers' buffers, best first (grouped_better), computed in
// parallel. Each buffer holds its worker's own top k of the documents it reduced (the buffered
// top-k), so the union holds the global top k. With integer scores, merged per-worker score
// histograms give the k-th score. Entries above it are scattered to their score's slots, each
// score's slots are sorted by document ID, and the ties at the k-th score are taken by ascending
// document ID. The result equals trimming each buffer to k, sorting and merging the lists.
// Returns false, with no result, when a score is not an integer; the caller then trims, sorts
// and merges.
template <class State>
bool select_top(const exec::team& team, State& state, size_t slots, size_t k) {
    const size_t used = std::max<size_t>(1, std::min(slots, state.workers.size()));
    // 1. Each worker's score range. Scores must be integers of magnitude at most 2^20, which
    // bounds the histogram's size.
    team.run_on(used, [&](exec::region& region) {
        auto& w = state.workers[region.worker()];
        w.integral = true;
        w.score_min = std::numeric_limits<int>::max();
        w.score_max = std::numeric_limits<int>::min();
        for (const auto& c : w.top) {
            const int s = int(c.score);
            if (float(s) != c.score || std::abs(s) > (1 << 20)) {
                w.integral = false;
                break;
            }
            w.score_min = std::min(w.score_min, s);
            w.score_max = std::max(w.score_max, s);
        }
    });
    int lo = std::numeric_limits<int>::max(), hi = std::numeric_limits<int>::min();
    size_t total = 0;
    for (size_t w = 0; w < used; ++w) {
        const auto& worker = state.workers[w];
        if (!worker.integral)
            return false;
        if (worker.top.empty())
            continue;
        lo = std::min(lo, worker.score_min), hi = std::max(hi, worker.score_max);
        total += worker.top.size();
    }
    auto& out = state.selected;
    out.clear();
    state.selected_valid = true;
    if (!total || !k)
        return true;
    const size_t span = size_t(hi - lo) + 1;
    // 2. Per-worker counts by score (index: hi - score, so index 0 is the best score).
    team.run_on(used, [&](exec::region& region) {
        auto& w = state.workers[region.worker()];
        w.counts.assign(span, 0);
        for (const auto& c : w.top)
            ++w.counts[size_t(hi - int(c.score))];
    });
    // 3. The cutoff: scores above it fill fewer than k slots; ties at it are taken by document ID.
    std::vector<size_t> merged(span, 0);
    for (size_t w = 0; w < used; ++w)
        for (size_t i = 0; i < span; ++i)
            merged[i] += state.workers[w].counts[i];
    size_t cut = span, above = 0;  // cut: index of the cutoff score (span: every entry is above it)
    if (total > k)
        for (size_t i = 0; i < span; ++i) {
            if (above + merged[i] >= k) {
                cut = i;
                break;
            }
            above += merged[i];
        }
    else
        above = total;
    // Score i's slots start at first[i], for i < cut. The workers fill each score's slots in
    // worker order, through a running prefix over the workers (linear in workers x scores).
    std::vector<size_t> first(cut + 1, 0);
    for (size_t i = 0; i < cut; ++i)
        first[i + 1] = first[i] + merged[i];
    std::vector<size_t> running(first.begin(), first.begin() + std::ptrdiff_t(cut));
    size_t equal_total = 0;
    for (size_t w = 0; w < used; ++w) {
        auto& worker = state.workers[w];
        worker.place.assign(running.begin(), running.end());
        for (size_t i = 0; i < cut; ++i)
            running[i] += worker.counts[i];
        worker.equal_place = equal_total;
        if (cut < span)
            equal_total += worker.counts[cut];
    }
    out.resize(above);
    auto& equal = state.equal;
    equal.resize(equal_total);
    // 4. Scatter.
    team.run_on(used, [&](exec::region& region) {
        auto& w = state.workers[region.worker()];
        for (const auto& c : w.top) {
            const size_t i = size_t(hi - int(c.score));
            if (i < cut)
                out[w.place[i]++] = c;
            else if (i == cut)
                equal[w.equal_place++] = c;
        }
    });
    // 5. Sort each score's slots by document ID; take the first k - above ties at the cutoff by
    // document ID.
    const auto by_id = [](const grouped_candidate& a, const grouped_candidate& b) {
        return a.doc_id < b.doc_id;
    };
    team.for_each(cut, [&](size_t i, size_t) {
        if (merged[i] > 1)
            std::sort(out.begin() + std::ptrdiff_t(first[i]),
                      out.begin() + std::ptrdiff_t(first[i + 1]),
                      by_id);
    });
    if (above < k && !equal.empty()) {
        const size_t take = std::min(k - above, equal.size());
        std::nth_element(
            equal.begin(), equal.begin() + std::ptrdiff_t(take - 1), equal.end(), by_id);
        std::sort(equal.begin(), equal.begin() + std::ptrdiff_t(take), by_id);
        out.insert(out.end(), equal.begin(), equal.begin() + std::ptrdiff_t(take));
    }
    return true;
}

// The partitioned reduction: each document range is reduced from every worker's bins
// (bins_range_topk) into the reducing worker's buffered top k, so all of a document's
// contributions meet before its sum. The integer scores then go through one parallel selection
// (select_top); a single worker trims and sorts its own buffer. Returns each worker's reduce time.
template <class State>
std::vector<double> reduce_ranges(
    const exec::team& team, State& state, size_t docs, size_t k, int threads, bool details) {
    using clock = std::chrono::steady_clock;
    auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    std::mutex error_mutex;
    std::exception_ptr error;
    std::atomic<bool> failed{false};
    // Each worker's reduce time; finish_work_of holds its final trim and sort.
    std::vector<double> merge_work_of(threads, 0);
    auto& finish_work_of = last_finish_work();
    finish_work_of.assign(threads, 0);
    state.selected_valid = false;
    last_select_ms() = 0;
    detail::packed_bins_sources bins16;
    for (const auto& worker : state.workers)
        bins16.push_back(&worker.bins16);
    const size_t ranges = state.workers.front().bins16.ranges;
    for (auto& worker : state.workers) {
        worker.top.clear();
        worker.partitioned_scratch.threshold = -std::numeric_limits<float>::infinity();
    }
    const size_t slots = size_t(threads);
    const bool select = slots > 1;
    team.run_on(slots, [&](exec::region& region) {
        const int tid = int(region.worker());
        auto& worker = state.workers[tid];
        worker.top.reserve(std::min(k, docs));
        const auto began = clock::now();
        region.for_each(ranges, [&](size_t range) {
            if (failed.load(std::memory_order_relaxed))
                return;
            try {
                const auto counts = detail::bins_range_topk(
                    bins16, range, docs, k, worker.top, worker.partitioned_scratch);
                if (details) {
                    worker.profile.final_input_rows += counts.entries;
                    worker.profile.final_documents += counts.documents;
                    worker.profile.final_unique_pairs += counts.unique_pairs;
                }
            } catch (...) {
                failed.store(true, std::memory_order_relaxed);
                std::lock_guard<std::mutex> lock(error_mutex);
                if (!error)
                    error = std::current_exception();
            }
        });
        const auto finishing = clock::now();
        if (!select) {
            detail::finish_buffered_topk(worker.top, std::min(k, docs));
            std::sort_heap(worker.top.begin(), worker.top.end(), grouped_better);
        }
        finish_work_of[tid] = ms(finishing, clock::now());
        const double elapsed = ms(began, clock::now());
        merge_work_of[tid] = elapsed;
        if (details)
            worker.profile.final_merge_ms = elapsed;
    });
    if (error)
        std::rethrow_exception(error);
    if (select) {
        const auto selecting = clock::now();
        if (!select_top(team, state, slots, std::min(k, docs)))
            throw std::logic_error("IVF scan: a candidate score is not an integer");
        last_select_ms() = ms(selecting, clock::now());
    }
    return merge_work_of;
}

// Sums the workers' counters, keeps their per-worker profiles when profiling, and adds the leaf
// read statistics.
template <class State>
leaf_scan_metrics collect_metrics(State& state, bool details, bool partition) {
    leaf_scan_metrics total;
    total.profile_workers = details;
    for (const auto& w : state.workers) {
        total.leaves += w.metrics.leaves;
        total.partial_bytes += w.capacity_bytes();
        total.materialize_work_ms += w.metrics.materialize_work_ms;
        total.score_work_ms += w.metrics.score_work_ms;
        total.local_merge_work_ms += w.metrics.local_merge_work_ms;
        if (details) {
            auto p = w.profile;
            p.leaves = w.metrics.leaves;
            p.partial_rows = w.bins16.entries();
            p.materialize_ms = w.metrics.materialize_work_ms;
            p.score_ms = w.metrics.score_work_ms;
            p.local_merge_ms = w.metrics.local_merge_work_ms;
            total.workers.push_back(p);
        }
    }
    if (partition) {
        total.reads = state.inline_reads;
        total.read_bytes = state.inline_read_bytes;
        total.inline_blocked_ms = state.inline_blocked_ms;
    }
    return total;
}

// The missing-token fill. A candidate's scan score A sums only the query tokens it has a kept
// match for. The fill adds, for each query token it misses, that token's level: kFillLevel x the
// mean of the token's kept scan scores, exact from the sums and counts the scan workers keep.
// Ranking by A plus the missing tokens' levels equals ranking by the sum over the matched tokens
// of (maximum - level), so the reduce adds shift = round(-level) to each per-token maximum. The
// shifts are integers, so the integer selection stays exact. Each document's sum starts at 2^19,
// more than 64 x the largest |shift| (at most half the score bound, 7 x dim / 2 <= 3584), so sums
// stay positive. One fraction of a token's typical
// kept score serves every corpus.
constexpr double kFillLevel = 0.5;

template <class State>
void fill_missing_shifts(State& state) {
    const size_t tokens = state.workers.front().bins16.tokens;
    std::array<uint64_t, kMaxQueryTokens> sum{}, count{};
    for (const auto& w : state.workers)
        for (size_t q = 0; q < tokens; ++q)
            sum[q] += w.bins16.sums[q], count[q] += w.bins16.kept[q];
    std::array<float, kMaxQueryTokens> shift{};
    for (size_t q = 0; q < tokens; ++q)
        if (count[q])
            shift[q] = float(std::nearbyint(-kFillLevel * double(sum[q]) / double(count[q])));
    for (auto& w : state.workers) {
        w.partitioned_scratch.shifted = true;
        std::copy(shift.begin(), shift.end(), w.partitioned_scratch.shift);
        w.partitioned_scratch.shift_base = float(1 << 19);
    }
}

// The global top k from the workers' sorted lists (one worker: no parallel selection). Each
// document lies in one range, hence in one worker's list, so merging the lists' heads gives
// exactly the sorted top k.
template <class State>
std::vector<grouped_candidate> merge_tops(const State& state, size_t k) {
    std::vector<grouped_candidate> result;
    std::vector<size_t> head(state.workers.size(), 0);
    size_t available = 0;
    for (const auto& w : state.workers)
        available += w.top.size();
    result.reserve(std::min(k, available));
    while (result.size() < k) {
        const grouped_candidate* best = nullptr;
        size_t from = 0;
        for (size_t w = 0; w < state.workers.size(); ++w) {
            const auto& top = state.workers[w].top;
            if (head[w] < top.size() && (!best || grouped_better(top[head[w]], *best))) {
                best = &top[head[w]];
                from = w;
            }
        }
        if (!best)
            break;
        result.push_back(*best);
        ++head[from];
    }
    return result;
}
}  // namespace

std::vector<grouped_candidate> leaf_owned_candidates(const exec::team& team,
                                                     const ivf_store& store,
                                                     const leaf_scan_query& query,
                                                     leaf_scan_workspace& workspace,
                                                     const leaf_scan_report& report) {
    const auto& routes = query.routes;
    const query_object* queries = query.queries;
    const size_t dim = query.dim, docs = query.docs, k = query.k, batch = query.batch;
    grouped_scan_timing& timing = report.timing;
    direct_scan_diagnostics* diagnostics = report.diagnostics;
    leaf_scan_metrics* metrics = report.metrics;
    using clock = std::chrono::steady_clock;
    auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const size_t tokens = routes.size();
    if (!supported_query_tokens(tokens) || (batch != 1 && batch != 2 && batch != 4) ||
        docs > size_t(INT32_MAX))
        throw std::invalid_argument(
            "leaf-owned scan requires 16, 32 or 64 query tokens, tiles 1/2/4, and int document IDs");
    const bool details = metrics && metrics->profile_workers;
    const auto& config = store.scan_config().scan;
    const unsigned range_shift = config.range_shift;
    const auto started = clock::now();
    // The query's 4-bit tables, one quantization step for all its tokens
    // (kernels/fastscan/fastscan_bits4_avx512.hpp): every scan score is an exact integer,
    // sum - 7 x dim, so the bins store it unscaled and the selection is exact.
    const float* rows[kMaxQueryTokens];
    for (size_t q = 0; q < tokens; ++q)
        rows[q] = queries[q].rotated_query;
    const auto bits4_tables = kernels::make_bits4_query_tables(rows, tokens, dim);
    timing = {};
    timing.lut_ms = ms(started, clock::now());
    const auto plan = make_ivf_scan_plan(routes, false);
    const auto& groups = plan.groups;
    const auto& visits = plan.visits;
    if (team.size() > 32)
        throw std::invalid_argument("leaf-owned scan supports at most 32 workers");
    const int threads = int(team.size());
    auto& state = *workspace.state_;
    // The largest score a bin entry can carry (|score| <= 7 x dim < 65535, make_bits4_tables
    // checks dim): the fused reduce keeps 32-bit states when it fits.
    const int32_t score_bound = int32_t(7 * dim);
    // Tokens routed to each query token (the probed leaves' sizes), for the bins' chunk sizes.
    std::array<int64_t, kMaxQueryTokens> routed{};
    for (const auto& [cid, q] : visits)
        routed[q] += int64_t(store.packed_leaf_token_count(cid));
    state.workers.resize(threads);
    for (auto& worker : state.workers) {
        worker.reset();
        // The missing-token fill needs per-token sums and counts of the kept scores.
        worker.bins16.counting = true;
        worker.bins16.reset(docs, range_shift, tokens);
        worker.bins16.plan_chunks(routed.data(), threads);
        worker.bins16.scale = 1;
        worker.partitioned_scratch.score_bound = score_bound;
    }
    const auto* storage = &store.persisted();
    const bool resident_view = store.has_resident_view();
    const bool partition = storage && storage->has_partition_reader();
    // IVF on SSD: the scanning workers read their own leaves, one io_uring ring each, so reads
    // never compete with compute for cores.
    const bool measure = diagnostics && diagnostics->leaf_profile;
    if (diagnostics) {
        *diagnostics = {};
        diagnostics->leaf_profile = measure;
        if (measure)
            diagnostics->leaves.resize(groups.size());
    }
    std::mutex error_mutex;
    std::exception_ptr error;
    std::atomic<bool> failed{false};
    const auto prepared = clock::now();
    if (metrics && metrics->phase_mark)
        metrics->phase_mark(0);
    // Scans one leaf (group `selected`) on worker `tid`. Its payload comes from `given` (read
    // on the team), from the DRAM-resident IVF, or from a synchronous read into the worker's
    // fallback buffer.
    auto scan_leaf = [&](int tid,
                         size_t selected,
                         const storage::ivf_leaf_view* given,
                         clock::time_point began) {
        auto& worker = state.workers[tid];
        const auto& g = groups[selected];
        auto* sample = measure ? &diagnostics->leaves[selected] : nullptr;
        const size_t n = store.packed_leaf_token_count(g.leaf);
        storage::ivf_leaf_view payload;
        if (given)
            payload = *given;
        else if (resident_view)
            payload = store.resident_view(g.leaf);
        else {
            store.read_packed_leaf(g.leaf, worker.fallback);
            payload = worker.fallback.view();
        }
        const auto loaded = clock::now();
        size_t partition_documents = 0;
        const auto* ids = payload.doc_ids();
        for (size_t i = 0; i < n; ++i) {
            if (!resident_view && (ids[i] < 0 || size_t(ids[i]) >= docs))
                throw std::runtime_error("leaf document ID out of range");
            if (!resident_view && i && ids[i] < ids[i - 1])
                throw std::runtime_error("leaf document IDs are not sorted");
            if (details && (!i || ids[i] != ids[i - 1]))
                ++partition_documents;
        }
        const shared_leaf_view view{payload};
        // The group's visits in tiles of 4, 2 or 1 query tokens: the sign-code kernel scores the
        // leaf's codes for the tile's tokens and appends each kept (document, score) entry to its
        // (document range, query token) bin.
        const size_t before = worker.bins16.entries();
        auto tile = [&](auto width, size_t q) {
            constexpr size_t W = decltype(width)::value;
            kernels::scan_leaf_tile_signs<W>(
                view, g.leaf, visits.data() + q, bits4_tables, dim, n, worker.bins16);
        };
        for (size_t q = g.begin; q < g.end;) {
            if (batch >= 4 && g.end - q >= 4) {
                tile(std::integral_constant<size_t, 4>{}, q);
                q += 4;
            } else if (batch >= 2 && g.end - q >= 2) {
                tile(std::integral_constant<size_t, 2>{}, q);
                q += 2;
            } else {
                tile(std::integral_constant<size_t, 1>{}, q);
                ++q;
            }
        }
        if (details)
            worker.profile.emitted_pairs += worker.bins16.entries() - before;
        const auto scored = clock::now();
        if (details)
            worker.profile.leaf_bytes +=
                (n + 31) / 32 * 32 * (store.code_bytes_per_vector() + sizeof(doc_id_t));
        ++worker.metrics.leaves;
        if (details) {
            worker.profile.document_tokens += n;
            worker.profile.token_pairs += n * (g.end - g.begin);
            worker.profile.partition_documents += partition_documents;
        }
        worker.metrics.materialize_work_ms += ms(began, loaded);
        worker.metrics.score_work_ms += ms(loaded, scored);
        if (sample) {
            sample->part = tid;
            sample->ordinal = selected;
            sample->cid = g.leaf;
            sample->tokens = sample->owned_tokens = n;
            sample->visits = g.end - g.begin;
            sample->start_ms = ms(prepared, began);
            sample->materialize_ms = ms(began, loaded);
            sample->compute_ms = ms(loaded, scored);
        }
    };
    auto record_error = [&] {
        failed.store(true, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lock(error_mutex);
        if (!error)
            error = std::current_exception();
    };
    if (partition) {
        // Each worker reads its share of the leaves, assigned by load, on its own ring and scans
        // each one as its read completes.
        std::vector<io::fetch_extent> extents(groups.size());
        std::vector<storage::persisted_ivf::read_extent> sources(groups.size());
        for (size_t i = 0; i < groups.size(); ++i) {
            sources[i] = storage->leaf_extent(groups[i].leaf, state.align(store));
            extents[i] = {sources[i].offset, sources[i].bytes, sources[i].payload_offset};
        }
        io::fetch_timing io;
        const auto consume = [&](size_t i, const uint8_t* data, size_t tid) {
            if (failed.load(std::memory_order_relaxed))
                return;
            try {
                const auto began = clock::now();
                const auto view =
                    storage->partition_view(groups[i].leaf,
                                            sources[i].offset,
                                            data ? data - sources[i].payload_offset : nullptr,
                                            sources[i].bytes);
                scan_leaf(int(tid), i, &view, began);
            } catch (...) {
                record_error();
            }
        };
        try {
            io::fetch_batch(team,
                            storage->partition_file(),
                            extents,
                            io::fetch_slot::kIvf,
                            store.scan_config().fetch,
                            true,
                            consume,
                            &io);
        } catch (...) {
            record_error();
        }
        state.inline_reads = io.reads;
        state.inline_read_bytes = io.bytes;
        state.inline_blocked_ms = io.blocked_ms;
    } else {
        std::vector<clock::time_point> loop_done(threads);
        team.run([&](exec::region& region) {
            const int tid = int(region.worker());
            region.for_each(groups.size(), [&](size_t ordinal) {
                if (failed.load(std::memory_order_relaxed))
                    return;
                try {
                    scan_leaf(tid, ordinal, nullptr, clock::now());
                } catch (...) {
                    record_error();
                }
            });
            if (details)
                loop_done[tid] = clock::now();
        });
        if (details) {
            const auto now = clock::now();
            for (int w = 0; w < threads; ++w) {
                auto& profile = state.workers[w].profile;
                profile.scan_loop_ms = ms(prepared, loop_done[w]);
                profile.scan_barrier_ms = ms(loop_done[w], now);
            }
        }
    }
    if (error)
        std::rethrow_exception(error);
    const auto scanned = clock::now();
    if (metrics && metrics->phase_mark)
        metrics->phase_mark(1);
    fill_missing_shifts(state);
    const std::vector<double> merge_work_of = reduce_ranges(team, state, docs, k, threads, details);
    double merge_work = 0;
    for (double w : merge_work_of)
        merge_work += w;
    leaf_scan_metrics total = collect_metrics(state, details, partition);
    const auto merging = clock::now();
    std::vector<grouped_candidate> result =
        state.selected_valid ? state.selected : merge_tops(state, k);
    timing.merge_ms = ms(merging, clock::now()) + last_select_ms();
    timing.topk_work_ms = 0;
    for (double w : last_finish_work())
        timing.topk_work_ms += w;
    total.reduce_row_bytes = sizeof(int) + sizeof(float);
    timing.prepare_ms = ms(started, prepared);
    timing.scan_ms = ms(prepared, scanned);
    timing.reduce_ms = ms(scanned, clock::now());
    if (metrics && metrics->phase_mark) {
        metrics->phase_mark(2);
        total.phase_mark = std::move(metrics->phase_mark);
    }
    timing.scan_work_ms =
        total.materialize_work_ms + total.score_work_ms + total.local_merge_work_ms;
    timing.score_work_ms = total.score_work_ms;
    timing.regroup_work_ms = total.local_merge_work_ms;
    timing.accumulate_work_ms = merge_work;
    if (diagnostics)
        diagnostics->scratch_capacity_bytes = total.partial_bytes;
    if (metrics)
        *metrics = total;
    return result;
}
}  // namespace mars::search
