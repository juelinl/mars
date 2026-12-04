// The bucket-owned scan and its reduces (see bucket_owned_scan.hpp): the scan dispatch over query
// precision and reduce, the bucket reads (loader threads, reads on the team, or DRAM), and the
// final reduce into the candidates.
#include "search/stages/ivf_scan/bucket_owned_scan.hpp"
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <deque>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include "core/aligned_allocator.hpp"
#include "core/token_types.hpp"
#include "exec/team.hpp"
#include "io/fetch.hpp"
#include "kernels/scan/bucket_tile_binned_avx512.hpp"
#include "kernels/scan/bucket_tile_bits1_avx512.hpp"
#include "kernels/scan/bucket_tile_bits4_avx512.hpp"
#include "kernels/scan/bucket_tile_partitioned_avx512.hpp"
#include "search/ivf_tier.hpp"
#include "search/stages/ivf_scan/direct_cluster_scan.hpp"
#include "search/stages/ivf_scan/scan_profile.hpp"
#include "search/stages/reduce/bins.hpp"
#include "search/stages/reduce/partitioned.hpp"
#include "search/stages/reduce/sorted_merge.hpp"
#include "storage/persisted_ivf.hpp"
#include "trace/pmu_marks.hpp"

namespace mars::search {
struct bucket_scan_workspace::impl {
    struct alignas(64) worker {
        detail::query_token_runs tokens;     // merge, and dense with a 16-bit query: runs
        detail::partitioned_score_runs csr;  // partitioned reduction, csr regroup: the run arena
        detail::packed_score_bins bins16;    // partitioned reduction, bins16 regroup: the bins
        detail::partitioned_reduce_scratch partitioned_scratch;

        // The dense reduce (corpus-wide direct arrays): the scan appends each token's kept matches
        // unsorted, and the reduce folds them into corpus-sized accumulators. Each slot holds a
        // value and a generation stamp, so a query never clears them. dense_max is per query
        // token, dense_sum sums over this worker's tokens.
        // A list holds its first n entries; the vectors are its storage, kept at least 16 entries
        // longer than n while the scan appends, so a 16-lane group is stored with plain stores.
        struct dense_list {
            std::vector<doc_id_t> ids;
            std::vector<float> scores;
            size_t n = 0;

            void clear() { n = 0; }

            // Room for `more` entries after the first n (their values are undefined until set).
            void reserve_tail(size_t more) {
                if (ids.size() < n + more) {
                    const size_t grown = std::max(n + more, 2 * ids.size());
                    ids.resize(grown);
                    scores.resize(grown);
                }
            }
        };

        struct dense_slot {
            float value;
            uint32_t stamp;
        };

        std::array<dense_list, 32> dense_runs;
        std::vector<dense_slot> dense_max, dense_sum;
        // The documents touched by the current token, and by this query.
        std::vector<int> dense_token_docs, dense_docs;
        uint32_t dense_max_stamp = 0, dense_sum_stamp = 0;
        std::vector<grouped_candidate> top;
        // Parallel top-k selection (select_top): the worker's score range, its counts per score,
        // and where its entries go in the output.
        int score_min = 0, score_max = 0;
        bool integral = true;
        std::vector<uint32_t> counts;
        std::vector<size_t> place;
        size_t equal_place = 0;
        storage::ivf_cluster_buffer fallback;
        std::vector<doc_id_t> delta_ids;  // a bucket's decoded document IDs (delta-coded on SSD)
        // A bucket's fp16 factors widened to fp32, and ones for buckets stored without factors.
        std::vector<float> factors, ones;
        bucket_scan_metrics metrics;
        bucket_worker_metrics profile;

        void reset() {
            top.clear();
            metrics = {};
            profile = {};
            for (auto& token : tokens)
                token.reset();
            for (auto& list : dense_runs)
                list.clear();
        }

        size_t capacity_bytes() const {
            size_t bytes = 0;
            for (const auto& token : tokens)
                bytes += token.capacity_bytes();
            for (const auto& list : dense_runs)
                bytes += list.ids.capacity() * sizeof(int) + list.scores.capacity() * sizeof(float);
            bytes += (dense_max.capacity() + dense_sum.capacity()) * sizeof(dense_slot) +
                     (dense_token_docs.capacity() + dense_docs.capacity()) * sizeof(int);
            return bytes + csr.capacity_bytes() + bins16.capacity_bytes();
        }
    };

    std::vector<worker> workers;
    // The top k, best first, when select_top produced it (selected_valid); otherwise merge_tops
    // merges the workers' lists. `equal` holds the ties at the cutoff score.
    std::vector<grouped_candidate> selected, equal;
    bool selected_valid = false;
    detail::query_token_runs combined;  // merge: each token's runs merged across workers
    // Keeps the IVF file open even when this reusable workspace outlives its tier.
    std::shared_ptr<storage::persisted_ivf> partition_file;
    std::unique_ptr<storage::partition_prefetch> partition_loader;
    uint64_t partition_file_id = 0;
    size_t partition_workers = 0, partition_coalesce_bytes = 0;
    // Streaming fetch opened by stream_begin(); consumed by the next scan.
    bool streaming = false;
    // Bucket ID -> its group in the current plan; loaded buckets arrive in any order.
    std::vector<uint32_t> group_of;
    size_t inline_reads = 0, inline_read_bytes = 0;  // the last query's reads on the team
    double inline_blocked_ms = 0;

    // Reads queued by submit_bucket_reads, oldest first: at most two, in alternating fetch slots.
    // Each holds its fetch job and its buckets in plan order, which the consuming scan checks
    // against its own plan.
    struct queued_reads {
        io::fetch_job job;
        std::vector<size_t> buckets;
    };

    std::deque<queued_reads> submitted;
    size_t submissions = 0;
    // O_DIRECT read granularity of the tier's partition file (resolved once).
    size_t read_align = 0;

    size_t align(const ivf_tier& tier) {
        if (!read_align)
            read_align = io::direct_align(tier.persisted_storage()->partition_fd(),
                                          tier.scan_config().fetch.align);
        return read_align;
    }

    // Creates the bucket loader for this IVF file and the tier's partition settings, or reuses
    // the current one when both are unchanged.
    void ensure_partition_loader(const ivf_tier& cache) {
        const auto* storage = cache.persisted_storage();
        if (!storage || !storage->has_partition_reader())
            throw std::invalid_argument("partition loader needs a partition-backed IVF");
        const auto& config = cache.scan_config().partition;
        const size_t io_workers = config.io_workers, coalesce_bytes = config.coalesce_bytes;
        const bool rebuild = !partition_loader || partition_file_id != storage->instance_id() ||
                             partition_workers != io_workers ||
                             partition_coalesce_bytes != coalesce_bytes;
        if (rebuild && streaming)
            throw std::logic_error("partition settings changed during a bucket stream");
        if (rebuild) {
            partition_loader = std::make_unique<storage::partition_prefetch>(*storage, config);
            partition_file = cache.persisted_storage_owner();
            partition_file_id = storage->instance_id();
            partition_workers = io_workers;
            partition_coalesce_bytes = coalesce_bytes;
        }
    }
};

bucket_scan_workspace::bucket_scan_workspace() : state_(std::make_unique<impl>()) {}

bucket_scan_workspace::~bucket_scan_workspace() = default;

void bucket_scan_workspace::stream_begin(const ivf_tier& cache) {
    auto& state = *state_;
    state.ensure_partition_loader(cache);
    if (state.streaming)
        state.partition_loader->finish(true);
    state.partition_loader->begin_stream();
    state.streaming = true;
}

void bucket_scan_workspace::stream_cancel() {
    if (!state_->streaming)
        return;
    state_->streaming = false;
    state_->partition_loader->finish(true);
}

bucket_scan_workspace& team_bucket_workspace(const exec::team& team) {
    return team.shared<bucket_scan_workspace>();
}

void bucket_scan_workspace::submit_bucket_reads(const exec::team& team,
                                                const ivf_tier& cache,
                                                const std::vector<std::vector<size_t>>& routes) {
    auto& state = *state_;
    const auto* storage = cache.persisted_storage();
    if (!storage || !storage->has_partition_reader() ||
        !io::reads_on_team(cache.scan_config().fetch.mode))
        throw std::invalid_argument(
            "bucket reads can be submitted only for a partition tier read on the team");
    if (state.submitted.size() >= 2)
        throw std::logic_error("two bucket reads already submitted");
    const auto plan = make_ivf_scan_plan(routes, false);
    std::vector<io::fetch_extent> extents(plan.groups.size());
    auto& queued = state.submitted.emplace_back();
    queued.buckets.resize(plan.groups.size());
    for (size_t i = 0; i < plan.groups.size(); ++i) {
        const auto source = storage->cluster_extent(plan.groups[i].cid, state.align(cache));
        extents[i] = {source.offset, source.bytes, source.payload_offset};
        queued.buckets[i] = plan.groups[i].cid;
    }
    const auto slot = state.submissions++ % 2 ? io::fetch_slot::ivf_alt : io::fetch_slot::ivf;
    try {
        queued.job.submit(
            team, storage->partition_file(), std::move(extents), slot, cache.scan_config().fetch);
    } catch (...) {
        state.submitted.pop_back();
        throw;
    }
}

void bucket_scan_workspace::stream_submit(const std::vector<size_t>& clusters) {
    if (!state_->streaming)
        throw std::logic_error("bucket stream not open");
    state_->partition_loader->add(clusters);
}

namespace {
// The dense reduction's document-ID table (ivf_settings::dense_ids; Section 7.3): the scan appends
// perm[id] to the dense runs and the reduction maps its candidates back with inverse. identity:
// perm[id] = id (the table's indirection alone); permuted: a random permutation (seed 1), which
// scatters a bucket's documents over the arrays. Null for direct. Built once per process, for the
// corpus's document count (every query of a process has the same settings).
struct dense_id_map {
    std::string mode;
    std::vector<int> perm, inverse;
};
const dense_id_map* dense_id_table(const std::string& mode, size_t docs) {
    if (mode == "direct")
        return nullptr;
    static dense_id_map map;
    static std::once_flag built;
    std::call_once(built, [&] {
        map.mode = mode;
        map.perm.resize(docs);
        std::iota(map.perm.begin(), map.perm.end(), 0);
        if (mode == "permuted") {
            std::mt19937_64 rng{1};
            std::shuffle(map.perm.begin(), map.perm.end(), rng);
        }
        map.inverse.resize(docs);
        for (size_t i = 0; i < docs; ++i)
            map.inverse[size_t(map.perm[i])] = int(i);
    });
    if (map.mode != mode || map.perm.size() != docs)
        throw std::logic_error("--dense-ids: one table per process");
    return &map;
}

// The dense reduction's scan output (1- or 4-bit scan query): each 16-lane group's kept lanes go
// straight to the token's list, one register compress and one plain store per vector, as the
// binned output does, instead of one add per match into a per-token run that is copied into the
// list after the bucket. The lists stay 16 entries longer than their fill (reserve_tail), so the
// stores need no mask. With a document-ID table, the IDs pass through perm (a vector gather).
template <class Lists>
struct dense_sink {
    using score_type = float;
    Lists& lists;
    const int* perm;  // dense_id_map::perm, or null (direct)

    void add_lanes(size_t token, __mmask16 keep, __m512i id, __m512 score) {
        auto& list = lists[token];
        list.reserve_tail(16);
        if (perm)
            id = _mm512_mask_i32gather_epi32(id, keep, id, perm, 4);
        _mm512_storeu_si512(list.ids.data() + list.n, _mm512_maskz_compress_epi32(keep, id));
        _mm512_storeu_ps(list.scores.data() + list.n, _mm512_maskz_compress_ps(keep, score));
        list.n += size_t(__builtin_popcount(keep));
    }

    // add_kept's per-lane path, which add_lanes replaces; kept for sinks' common interface.
    void add(size_t token, int doc, float score) {
        auto& list = lists[token];
        list.reserve_tail(1);
        list.ids[list.n] = perm ? perm[size_t(doc)] : doc;
        list.scores[list.n] = score;
        ++list.n;
    }
};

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
    team.run_on(used, [&](exec::region& r) {
        auto& w = state.workers[r.worker()];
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
    team.run_on(used, [&](exec::region& r) {
        auto& w = state.workers[r.worker()];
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
    team.run_on(used, [&](exec::region& r) {
        auto& w = state.workers[r.worker()];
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

// The final reduce, partitioned by document ID so that all of a document's contributions meet
// before its sum and the top k. The partitioned reduction reduces each document range from every
// worker's partials (bins_range_topk for the bins16 regroup, partitioned_range_topk for csr).
// merge, WARP's sorted-list merge (the baseline), joins the 32 consolidated token streams over
// each worker's document range. Returns each worker's merge time.
template <class State>
std::vector<double> reduce_ranges(const exec::team& team,
                                  State& state,
                                  const ivf_settings& config,
                                  size_t docs,
                                  size_t k,
                                  int threads,
                                  bool partitioned,
                                  bool packed,
                                  bool details) {
    using clock = std::chrono::steady_clock;
    auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    std::mutex error_mutex;
    std::exception_ptr error;
    std::atomic<bool> failed{false};
    // Each worker's merge time, summed after the loops in worker order; finish_work_of holds its
    // final trim and sort.
    std::vector<double> merge_work_of(threads, 0);
    auto& finish_work_of = last_finish_work();
    finish_work_of.assign(threads, 0);
    state.selected_valid = false;
    last_select_ms() = 0;
    if (partitioned) {
        detail::partitioned_sources sources;
        detail::packed_bins_sources bins16;
        for (const auto& worker : state.workers) {
            sources.push_back(&worker.csr);
            bins16.push_back(&worker.bins16);
        }
        const auto& first = state.workers.front();
        const size_t ranges = packed ? first.bins16.ranges : first.csr.ranges;
        // bins16 uses the buffered top-k (bins_range_topk); csr keeps a heap.
        const bool buffered = packed;
        for (auto& worker : state.workers) {
            worker.top.clear();
            worker.partitioned_scratch.threshold = -std::numeric_limits<float>::infinity();
        }
        // MARS_IVF_REDUCE_WORKERS: the reduce may use fewer slots than the scan; the other
        // workers contribute empty lists.
        const size_t reduce_slots = config.reduce_workers ? config.reduce_workers : size_t(threads);
        // With several reduce slots and integer scores (the 1-bit query, or the 4-bit query with
        // one step per query), skip the per-worker trim and sort and run one parallel selection
        // (select_top, which falls back when a score is not an integer).
        const bool select = buffered && reduce_slots > 1 &&
                            (config.scan_query_bits == 1 ||
                             (config.scan_query_bits == 4 && config.scan_query_scale == "query"));
        team.run_on(reduce_slots, [&](exec::region& r) {
            const int tid = int(r.worker());
            auto& worker = state.workers[tid];
            worker.top.reserve(std::min(k, docs));
            const auto began = clock::now();
            r.for_each(ranges, [&](size_t range) {
                if (failed.load(std::memory_order_relaxed))
                    return;
                try {
                    auto& top = worker.top;
                    auto& scratch = worker.partitioned_scratch;
                    const auto counts =
                        packed
                            ? detail::bins_range_topk(
                                  bins16, range, docs, k, top, scratch, config.reduce_passes)
                            : detail::partitioned_range_topk(sources, range, docs, k, top, scratch);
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
            // Each worker sorts its list best first, so the serial tail merges sorted lists
            // instead of sorting all the candidates together.
            const auto finishing = clock::now();
            if (!select) {
                if (buffered)
                    detail::finish_buffered_topk(worker.top, std::min(k, docs));
                std::sort_heap(worker.top.begin(), worker.top.end(), grouped_better);
            }
            finish_work_of[tid] = ms(finishing, clock::now());
            const double elapsed = ms(began, clock::now());
            merge_work_of[tid] = elapsed;
            if (details)
                worker.profile.final_merge_ms = elapsed;
        });
        if (select && !failed.load()) {
            const auto selecting = clock::now();
            // A non-integer score: each worker trims and sorts its list, and merge_tops merges.
            if (!select_top(team, state, reduce_slots, std::min(k, docs)))
                team.run_on(reduce_slots, [&](exec::region& r) {
                    auto& top = state.workers[r.worker()].top;
                    detail::finish_buffered_topk(top, std::min(k, docs));
                    std::sort_heap(top.begin(), top.end(), grouped_better);
                });
            last_select_ms() = ms(selecting, clock::now());
        } else
            last_select_ms() = 0;
    } else {
        // merge: one document range per worker index; any slot may take a range.
        team.for_each(size_t(threads), [&](size_t part_index, size_t) {
            const int part = int(part_index);
            try {
                const auto began = clock::now();
                const int lo = int(docs * size_t(part) / threads);
                const int hi = int(docs * size_t(part + 1) / threads);
                auto& top = state.workers[part].top;
                top.reserve(std::min(k, docs));
                auto keep = [&](int doc, float sum) {
                    grouped_candidate candidate{doc, sum};
                    if (top.size() < k) {
                        top.push_back(candidate);
                        std::push_heap(top.begin(), top.end(), grouped_better);
                    } else if (k && grouped_better(candidate, top.front())) {
                        std::pop_heap(top.begin(), top.end(), grouped_better);
                        top.back() = candidate;
                        std::push_heap(top.begin(), top.end(), grouped_better);
                    }
                };
                {
                    // Exactly 32 sorted token streams: the vector minimum finds the next document,
                    // and an equality mask finds every token that contributes to it. Walking the
                    // mask bits sums the tokens in ascending order.
                    alignas(64) int heads[32];
                    std::array<size_t, 32> positions{}, ends{};
                    for (size_t q = 0; q < 32; ++q) {
                        const auto& run = state.combined[q].run;
                        positions[q] =
                            std::lower_bound(run.ids.begin(), run.ids.end(), lo) - run.ids.begin();
                        ends[q] =
                            std::lower_bound(run.ids.begin() + positions[q], run.ids.end(), hi) -
                            run.ids.begin();
                        heads[q] = positions[q] < ends[q] ? run.ids[positions[q]] : INT32_MAX;
                    }
                    // heads[q] is token q's next document (INT32_MAX once its stream is
                    // exhausted), loaded as two registers of 16 lanes. Each step takes their
                    // lane-wise minimum, then the minimum across lanes, and sets mask bit q where
                    // heads[q] equals it (the second compare shifted to bits 16-31).
                    while (true) {
                        const auto a = _mm512_load_si512(heads), b = _mm512_load_si512(heads + 16);
                        const int doc = _mm512_reduce_min_epi32(_mm512_min_epi32(a, b));
                        if (doc == INT32_MAX)
                            break;
                        const auto key = _mm512_set1_epi32(doc);
                        uint32_t mask = uint32_t(_mm512_cmpeq_epi32_mask(a, key)) |
                                        (uint32_t(_mm512_cmpeq_epi32_mask(b, key)) << 16);
                        float sum = 0;
                        while (mask) {
                            const auto q = unsigned(__builtin_ctz(mask));
                            mask &= mask - 1;
                            const auto& run = state.combined[q].run;
                            sum += run.scores[positions[q]];
                            if (details)
                                ++state.workers[part].profile.final_input_rows;
                            heads[q] = ++positions[q] < ends[q] ? run.ids[positions[q]] : INT32_MAX;
                        }
                        if (details)
                            ++state.workers[part].profile.final_documents;
                        keep(doc, sum);
                    }
                }
                const double elapsed = ms(began, clock::now());
                merge_work_of[part] = elapsed;
                if (details)
                    state.workers[part].profile.final_merge_ms = elapsed;
            } catch (...) {
                std::lock_guard<std::mutex> lock(error_mutex);
                if (!error)
                    error = std::current_exception();
            }
        });
    }
    if (error)
        std::rethrow_exception(error);
    return merge_work_of;
}

// The dense reduce with corpus-wide direct arrays. Each worker folds whole query tokens: for token
// q it takes every scan worker's matches, keeps each document's maximum in dense_max (stamped, so
// never cleared), then adds those maxima into its own dense_sum. The second pass gives each
// touched document to the lowest-numbered worker that touched it, which adds the other workers'
// partial sums and keeps the document in its top k. Sums follow each worker's token order, so
// they equal the other reduces' exactly only for integer scores. Returns each worker's work time.
template <class State>
std::vector<double> reduce_dense(const exec::team& team,
                                 State& state,
                                 size_t docs,
                                 size_t k,
                                 int threads,
                                 bool details,
                                 const dense_id_map* ids) {
    using clock = std::chrono::steady_clock;
    auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    std::vector<double> work(threads, 0);
    auto& finish_work_of = last_finish_work();  // thread-local: take it on the calling thread
    finish_work_of.assign(threads, 0);
    state.selected_valid = false;
    last_select_ms() = 0;
    std::mutex error_mutex;
    std::exception_ptr error;
    auto next_stamp = [docs](auto& slots, uint32_t& stamp) {
        if (slots.size() != docs)
            slots.assign(docs, {0.f, 0});
        if (++stamp == 0) {  // wrapped: clear once, start over
            for (auto& s : slots)
                s.stamp = 0;
            stamp = 1;
        }
    };
    // Every worker's arrays are sized and stamped before the folds: the combine below reads all of
    // them, including those of workers that took no token.
    for (auto& w : state.workers) {
        next_stamp(w.dense_sum, w.dense_sum_stamp);
        if (w.dense_max.size() != docs)
            w.dense_max.assign(docs, {0.f, 0});
        w.dense_docs.clear();
    }
    team.run([&](exec::region& r) {
        auto& me = state.workers[r.worker()];
        const auto began = clock::now();
        try {
            r.for_each(32, [&](size_t q) {
                next_stamp(me.dense_max, me.dense_max_stamp);
                const uint32_t mark = me.dense_max_stamp, sum_mark = me.dense_sum_stamp;
                me.dense_token_docs.clear();
                for (const auto& from : state.workers) {
                    const auto& list = from.dense_runs[q];
                    for (size_t i = 0; i < list.n; ++i) {
                        auto& slot = me.dense_max[size_t(list.ids[i])];
                        if (slot.stamp != mark) {
                            slot = {list.scores[i], mark};
                            me.dense_token_docs.push_back(list.ids[i]);
                        } else
                            slot.value = std::max(slot.value, list.scores[i]);
                    }
                    if (details)
                        me.profile.final_input_rows += list.n;
                }
                for (int d : me.dense_token_docs) {
                    auto& sum = me.dense_sum[size_t(d)];
                    if (sum.stamp != sum_mark) {
                        sum = {me.dense_max[size_t(d)].value, sum_mark};
                        me.dense_docs.push_back(d);
                    } else
                        sum.value += me.dense_max[size_t(d)].value;
                }
            });
        } catch (...) {
            std::lock_guard<std::mutex> lock(error_mutex);
            if (!error)
                error = std::current_exception();
        }
        work[r.worker()] = ms(began, clock::now());
    });
    if (error)
        std::rethrow_exception(error);
    team.run([&](exec::region& r) {
        const size_t w = r.worker();
        auto& me = state.workers[w];
        const auto began = clock::now();
        auto& top = me.top;
        top.clear();
        top.reserve(std::min(k, docs));
        for (int d : me.dense_docs) {
            bool owned = true;
            for (size_t v = 0; v < w && owned; ++v)
                owned =
                    state.workers[v].dense_sum[size_t(d)].stamp != state.workers[v].dense_sum_stamp;
            if (!owned)
                continue;
            float total = me.dense_sum[size_t(d)].value;
            for (size_t v = w + 1; v < size_t(threads); ++v) {
                const auto& other = state.workers[v];
                if (other.dense_sum[size_t(d)].stamp == other.dense_sum_stamp)
                    total += other.dense_sum[size_t(d)].value;
            }
            if (details)
                ++me.profile.final_documents;
            const grouped_candidate candidate{ids ? ids->inverse[size_t(d)] : d, total};
            if (top.size() < k) {
                top.push_back(candidate);
                std::push_heap(top.begin(), top.end(), grouped_better);
            } else if (k && grouped_better(candidate, top.front())) {
                std::pop_heap(top.begin(), top.end(), grouped_better);
                top.back() = candidate;
                std::push_heap(top.begin(), top.end(), grouped_better);
            }
        }
        const double elapsed = ms(began, clock::now());
        finish_work_of[w] = elapsed;
        work[w] += elapsed;
        if (details)
            me.profile.final_merge_ms = work[w];
    });
    return work;
}

// Sums the workers' counters, keeps their per-worker profiles when profiling, and adds the bucket
// read statistics.
template <class State>
bucket_scan_metrics collect_metrics(State& state,
                                    bool partitioned,
                                    bool packed,
                                    bool details,
                                    bool partition,
                                    bool inline_fetch,
                                    double token_join_ms) {
    bucket_scan_metrics total;
    total.profile_workers = details;
    total.token_join_ms = token_join_ms;
    for (const auto& w : state.workers) {
        total.buckets += w.metrics.buckets;
        total.partial_bytes += w.capacity_bytes();
        total.materialize_work_ms += w.metrics.materialize_work_ms;
        total.score_work_ms += w.metrics.score_work_ms;
        total.local_merge_work_ms += w.metrics.local_merge_work_ms;
        if (details) {
            auto p = w.profile;
            p.buckets = w.metrics.buckets;
            if (partitioned)
                p.partial_rows = packed ? w.bins16.entries() : w.csr.entries();
            else
                for (const auto& token : w.tokens)
                    p.partial_rows += token.run.size();
            p.materialize_ms = w.metrics.materialize_work_ms;
            p.score_ms = w.metrics.score_work_ms;
            p.local_merge_ms = w.metrics.local_merge_work_ms;
            total.workers.push_back(p);
        }
    }
    for (const auto& token : state.combined)
        total.partial_bytes += token.capacity_bytes();
    if (partition && !inline_fetch) {
        total.partition_io = state.partition_loader->stats();
        total.peak_bucket_bytes = total.partition_io.pool.peak_in_use_bytes;
    }
    if (inline_fetch) {
        total.partition_io.reads = state.inline_reads;
        total.partition_io.read_bytes = state.inline_read_bytes;
        total.inline_blocked_ms = state.inline_blocked_ms;
    }
    return total;
}

// Missing-token fill (ivf_settings::fill_missing). A candidate's scan score A sums only the query
// tokens it has a kept match for. The fill adds, for each query token it misses, that token's
// level: fill_level x the mean of the token's kept scan scores, exact from the sums and counts the
// scan workers keep. Ranking by A plus the missing tokens' levels equals ranking by the sum over
// the matched tokens of (maximum - level), so the reduce adds shift = round(-level) to each
// per-token maximum. The shifts are integers, so the integer selection stays exact. Each
// document's sum starts at 2^19, more than 32 x the largest |shift|, so sums stay positive.
// Levels and shifts are in the bins16 integer unit, so no scale enters. One fraction of a
// token's typical kept score serves every corpus.
constexpr double fill_level = 0.5;

template <class State>
void fill_missing_shifts(const exec::team& team, State& state) {
    std::array<uint64_t, 32> sum{}, count{};
    for (const auto& w : state.workers)
        for (size_t q = 0; q < 32; ++q)
            sum[q] += w.bins16.sums[q], count[q] += w.bins16.kept[q];
    std::array<float, 32> shift{};
    for (size_t q = 0; q < 32; ++q)
        if (count[q])
            shift[q] = float(std::nearbyint(-fill_level * double(sum[q]) / double(count[q])));
    (void)team;
    for (auto& w : state.workers) {
        w.partitioned_scratch.shifted = true;
        std::copy(shift.begin(), shift.end(), w.partitioned_scratch.shift);
        w.partitioned_scratch.shift_base = float(1 << 19);
    }
}

// The global top k from the workers' lists. partitioned: each document lies in one range, hence in
// one worker's sorted list, so merging the lists' heads gives exactly the sorted top k.
// merge: sort the union.
template <class State>
std::vector<grouped_candidate> merge_tops(const State& state, size_t k, bool partitioned) {
    std::vector<grouped_candidate> result;
    if (!partitioned)
        for (const auto& w : state.workers)
            result.insert(result.end(), w.top.begin(), w.top.end());
    if (partitioned) {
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
    } else {
        const auto count = std::min(k, result.size());
        std::partial_sort(result.begin(), result.begin() + count, result.end(), grouped_better);
        result.resize(count);
    }
    return result;
}
}  // namespace

std::vector<grouped_candidate> bucket_owned_candidates(const exec::team& team,
                                                       const ivf_tier& cache,
                                                       const bucket_scan_query& query,
                                                       bucket_scan_workspace& workspace,
                                                       const bucket_scan_report& report) {
    const auto& routes = query.routes;
    const query_object* queries = query.queries;
    const size_t dim = query.dim, docs = query.docs, k = query.k, batch = query.batch;
    const kernels::query_lut_context* prepared_luts = query.luts;
    grouped_scan_timing& timing = report.timing;
    direct_scan_diagnostics* diagnostics = report.diagnostics;
    bucket_scan_metrics* metrics = report.metrics;
    using clock = std::chrono::steady_clock;
    auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    if (routes.size() != 32 || (batch != 1 && batch != 2 && batch != 4) || docs > size_t(INT32_MAX))
        throw std::invalid_argument(
            "bucket-owned scan requires 32 query tokens, tiles 1/2/4, and int document IDs");
    const bool details = metrics && metrics->profile_workers;
    // The reduce (ivf_settings::reduce). partitioned: each worker keeps its matches by document
    // range and token, and the ranges are reduced in parallel. merge: per-token runs merged during
    // the scan, consolidated per token across the workers, then joined over the 32 tokens. dense:
    // corpus-sized arrays (reduce_dense). The scan epilogue is simd or scalar.
    const auto& config = cache.scan_config().scan;
    const bool partitioned = config.partitioned();
    const bool dense = config.reduce == "dense";
    const bool simd_epilogue = partitioned && config.scan_epilogue == "simd";
    const unsigned range_shift = config.range_shift;
    // Regroup of the partitioned reduction. bins16: the kernels write (range, token) bins as they
    // score (reduce/bins.hpp). csr: the kernels append runs to an arena, scattered into CSR after
    // the scan by build().
    const bool packed = partitioned && config.regroup == "bins16";
    const bool fill = config.fill_missing;
    if (fill && !packed)
        throw std::invalid_argument("--fill-missing needs the bins16 regroup");
    const dense_id_map* dense_ids = dense ? dense_id_table(config.dense_ids, docs) : nullptr;
    const auto pmu_started = pmu::begin();
    const auto started = clock::now();
    std::unique_ptr<kernels::query_lut_context> owned;
    if (!prepared_luts) {
        owned = std::make_unique<kernels::query_lut_context>(queries, 32, dim);
        prepared_luts = owned.get();
    }
    prepared_luts->validate(queries, 32, dim);
    const auto& luts = prepared_luts->tables();
    timing = {};
    timing.lut_ms = ms(started, clock::now());
    const auto plan = make_ivf_scan_plan(routes, false);
    const auto& groups = plan.groups;
    const auto& visits = plan.visits;
    if (team.size() > 32)
        throw std::invalid_argument("bucket-owned scan supports at most 32 workers");
    const int threads = int(team.size());
    auto& state = *workspace.state_;
    // The scan's query precision (ivf_settings::scan_query_bits). 1: each query token's 8-bit
    // sign-match tables; scores are integers. 4: 4-bit query tables. 16: FastScan tables of the
    // float query.
    const bool bits1 = config.scan_query_bits == 1, bits4 = config.scan_query_bits == 4;
    // The 1-bit and 4-bit queries share one sign-code scan
    // (kernels/scan/bucket_tile_signs_avx512.hpp) that feeds every reduce: bins16, csr,
    // merge and dense all receive the same kept matches, so the reduces differ only in how
    // they aggregate.
    const bool signs = bits1 || bits4;
    if (signs && partitioned && !simd_epilogue)
        throw std::invalid_argument("a 1-bit or 4-bit scan query needs the SIMD scan epilogue");
    std::vector<std::vector<uint8_t>> bits1_tables;
    if (bits1)
        for (size_t q = 0; q < 32; ++q)
            bits1_tables.push_back(kernels::bits1_tables(queries[q].rotated_query, dim));
    // The 4-bit query with one quantization step per query (scan_query_scale "query", the default)
    // scores as the 1-bit query does: exact integers in one unit, no factor. RaBitQ's per-token
    // step ("token") scales each token's scores and applies stored factors, which sign-only IVF
    // codes skip (DRAM-resident views hold their factors as 1).
    const auto* ivf_storage = cache.persisted_storage();
    const bool sign_only =
        ivf_storage && ivf_storage->info().factors == storage::factor_format::none;
    const bool integer4 = bits4 && config.scan_query_scale == "query";
    std::vector<kernels::bits4_tables> bits4_tables;
    if (integer4) {
        const float* rows[32];
        for (size_t q = 0; q < 32; ++q)
            rows[q] = queries[q].rotated_query;
        bits4_tables = kernels::make_bits4_query_tables(rows, 32, dim);
    } else if (bits4)
        for (size_t q = 0; q < 32; ++q)
            bits4_tables.push_back(kernels::make_bits4_tables(queries[q].rotated_query, dim));
    // bins16 stores scores in 16 bits: scale16 maps the query's score bound, the largest estimate
    // any code can reach, to 65535, so no kept score saturates (stored factors are at most 1).
    float scale16 = 1;
    if (fill && bits1)
        throw std::invalid_argument("--fill-missing needs the 4- or 16-bit scan query");
    if (packed && integer4) {
        // Exact integers with |score| <= 7 x dim < 65535 (make_bits4_tables checks dim): scale 1,
        // as for the 1-bit query.
    } else if (packed && bits4) {
        float bound = 0;
        for (const auto& t : bits4_tables)
            bound = std::max(bound, t.bound);
        if (bound > 0)
            scale16 = 65535.0f / bound;
    } else if (packed && !bits1) {
        float bound = 0;
        for (size_t q = 0; q < 32; ++q)
            bound =
                std::max(bound,
                         std::fma(luts[q]->delta(), float(luts[q]->max_sum()), luts[q]->sum_vl()) -
                             queries[q].cb1_sumq);
        if (bound > 0)
            scale16 = 65535.0f / bound;
    }
    // The largest score a bins16 entry can carry, exact when the scan's scores are integers in one
    // unit (scale 1): 7 x dim for the 4-bit query, ceil(dim / 2) for the 1-bit query (matches -
    // floor(dim / 2)); 65535 for scaled scores. The fused reduce keeps 32-bit states when it fits.
    const int32_t score_bound = integer4 ? int32_t(7 * dim)
                                : bits1  ? int32_t((dim + 1) / 2)
                                         : 65535;
    // Tokens routed to each query token (the probed leaves' sizes), for the bins' chunk sizes.
    std::array<int64_t, 32> routed{};
    if (packed)
        for (const auto& [cid, q] : visits)
            routed[q] += int64_t(cache.packed_cluster_token_count(cid));
    state.workers.resize(threads);
    for (auto& worker : state.workers) {
        worker.reset();
        if (packed) {
            // The missing-token fill needs per-token sums and counts of the kept scores.
            worker.bins16.counting = fill;
            worker.bins16.reset(docs, range_shift);
            worker.bins16.plan_chunks(routed.data(), threads);
            worker.bins16.scale = scale16;
            worker.partitioned_scratch.score_bound = score_bound;
            worker.partitioned_scratch.allow_state32 = config.reduce_state == "auto";
        } else if (partitioned)
            worker.csr.reset(docs, range_shift);
    }
    const auto* storage = cache.persisted_storage();
    const bool resident_view = cache.has_resident_view();
    const bool partition = storage && storage->has_partition_reader();
    // MARS_FETCH_BACKEND=inline, stream or cross: the scanning workers read their own buckets,
    // one io_uring ring each, instead of a separate loader thread pool, so reads never compete
    // with compute for cores.
    const bool inline_fetch = partition && io::reads_on_team(cache.scan_config().fetch.mode);
    if (inline_fetch && state.streaming)
        throw std::logic_error("inline IVF fetch cannot consume a loader stream");
    if (inline_fetch && cache.scan_config().partition.fetch_barrier)
        throw std::invalid_argument(
            "the IVF fetch barrier needs loader threads: MARS_FETCH_BACKEND=loader or pread");
    if (partition && !inline_fetch)
        state.ensure_partition_loader(cache);
    const bool measure = diagnostics && diagnostics->cluster_profile;
    if (diagnostics) {
        *diagnostics = {};
        diagnostics->cluster_profile = measure;
        if (measure)
            diagnostics->clusters.resize(groups.size());
    }
    std::mutex error_mutex;
    std::exception_ptr error;
    std::atomic<bool> failed{false};
    double fetch_barrier_ms = 0;
    if (partition && !inline_fetch) {
        std::vector<size_t> ids;
        for (const auto& g : groups)
            ids.push_back(g.cid);
        // Loaded buckets arrive in any order; group_of maps each bucket ID to its group.
        size_t top = 0;
        for (size_t cid : ids)
            top = std::max(top, cid + 1);
        if (state.group_of.size() < top)
            state.group_of.resize(top);
        for (size_t i = 0; i < groups.size(); ++i)
            state.group_of[groups[i].cid] = uint32_t(i);
        const auto fetch_begin = clock::now();
        if (state.streaming) {
            // Routing already submitted most buckets; add any it did not, then end the stream.
            state.streaming = false;
            state.partition_loader->add(ids);
            state.partition_loader->close();
        } else
            state.partition_loader->begin(ids);
        if (cache.scan_config().partition.fetch_barrier) {
            try {
                state.partition_loader->wait_loaded();
            } catch (...) {
                try {
                    state.partition_loader->finish(true);
                } catch (...) {
                }
                throw;
            }
            fetch_barrier_ms = ms(fetch_begin, clock::now());
        }
    }
    const auto prepared = clock::now();
    if (metrics && metrics->phase_mark)
        metrics->phase_mark(0);
    // Scans one bucket (group `selected`) on worker `tid`. Its payload comes from `given` (reads
    // on the team), from the loader's item, from the DRAM-resident IVF, or from a synchronous read
    // into the worker's fallback buffer.
    auto scan_bucket = [&](int tid,
                           size_t selected,
                           const storage::ivf_cluster_view* given,
                           storage::partition_prefetch::item* loaded_partition,
                           clock::time_point began) {
        auto& worker = state.workers[tid];
        const auto& g = groups[selected];
        auto* sample = measure ? &diagnostics->clusters[selected] : nullptr;
        const size_t n = cache.packed_cluster_token_count(g.cid);
        storage::ivf_cluster_view payload;
        if (given)
            payload = *given;
        else if (loaded_partition)
            payload = loaded_partition->view;
        else if (resident_view)
            payload = cache.resident_view(g.cid);
        else {
            cache.read_packed_cluster(g.cid, worker.fallback);
            payload = worker.fallback.view();
        }
        // IVF format v5 on SSD stores fp16 factors or none: widen them to fp32, or to ones.
        storage::expand_factors(payload, worker.factors, worker.ones);
        // Sign-only codes (no factors stored): the 4-bit scan skips the factor (1 for every code).
        const bool unit_factors =
            sign_only || payload.factors_stored == storage::factor_format::none;
        // IVF formats v4 and v5 on SSD delta-code the document IDs: decode them. The checks below
        // cover the decoded IDs.
        if (payload.has_delta_ids()) {
            storage::decode_delta_ids(payload, worker.delta_ids);
            payload.separate_doc_ids = worker.delta_ids.data();
        }
        const auto loaded = clock::now();
        size_t partition_documents = 0;
        uint32_t token_mask = 0;
        const auto* ids = payload.doc_ids();
        for (size_t i = 0; i < n; ++i) {
            if (!resident_view && (ids[i] < 0 || size_t(ids[i]) >= docs))
                throw std::runtime_error("bucket document ID out of range");
            if (!resident_view && i && ids[i] < ids[i - 1])
                throw std::runtime_error("bucket document IDs are not sorted");
            if (details && (!i || ids[i] != ids[i - 1]))
                ++partition_documents;
        }
        const shared_cluster_view view{payload};
        // Calls one(width, q) over the group's visits in tiles of 4, 2 or 1 query tokens.
        auto tiles = [&](auto&& one) {
            for (size_t q = g.begin; q < g.end;) {
                if (batch >= 4 && g.end - q >= 4) {
                    one(std::integral_constant<size_t, 4>{}, q);
                    q += 4;
                } else if (batch >= 2 && g.end - q >= 2) {
                    one(std::integral_constant<size_t, 2>{}, q);
                    q += 2;
                } else {
                    one(std::integral_constant<size_t, 1>{}, q);
                    ++q;
                }
            }
        };
        // One sign-code scan for both query precisions: the 1-bit and the default 4-bit query
        // differ only in the block scoring. RaBitQ's per-token 4-bit step adds its scales and, for
        // codes with stored factors, the factors.
        auto sign_tile = [&](auto width, size_t q, auto& out) {
            constexpr size_t W = decltype(width)::value;
            const auto* v = visits.data() + q;
            if (bits1)
                kernels::scan_bucket_tile_signs<1, W>(view, g.cid, v, bits1_tables, dim, n, out);
            else if (integer4)
                kernels::scan_bucket_tile_signs<4, W>(view, g.cid, v, bits4_tables, dim, n, out);
            else if (unit_factors)
                kernels::scan_bucket_tile_signs<4, W, true>(
                    view, g.cid, v, bits4_tables, dim, n, out);
            else
                kernels::scan_bucket_tile_signs<4, W, true, true>(
                    view, g.cid, v, bits4_tables, dim, n, out);
        };
        auto sign_partitioned = [&](auto width, size_t q) {
            constexpr size_t W = decltype(width)::value;
            const auto* v = visits.data() + q;
            auto& out = worker.csr;
            if (bits1)
                kernels::scan_bucket_tile_partitioned_signs<1, W>(
                    view, g.cid, v, bits1_tables, dim, n, out);
            else if (integer4)
                kernels::scan_bucket_tile_partitioned_signs<4, W>(
                    view, g.cid, v, bits4_tables, dim, n, out);
            else if (unit_factors)
                kernels::scan_bucket_tile_partitioned_signs<4, W, true>(
                    view, g.cid, v, bits4_tables, dim, n, out);
            else
                kernels::scan_bucket_tile_partitioned_signs<4, W, true, true>(
                    view, g.cid, v, bits4_tables, dim, n, out);
        };
        auto score = [&](auto width, size_t pos) {
            constexpr size_t Width = decltype(width)::value;
            kernels::scan_bucket_tile<Width>(view,
                                             g.cid,
                                             visits.data() + pos,
                                             luts,
                                             queries,
                                             dim,
                                             0,
                                             n,
                                             [&](int doc, size_t token, float value) {
                                                 worker.tokens[token].run.add(doc, value);
                                                 token_mask |= uint32_t(1) << token;
                                             });
        };
        auto scan_binned = [&](auto& bins) {
            const size_t before = bins.entries();
            auto tile = [&](auto width, size_t q) {
                constexpr size_t W = decltype(width)::value;
                if (signs)
                    sign_tile(width, q, bins);
                else
                    kernels::scan_bucket_tile_binned<W>(
                        view, g.cid, visits.data() + q, luts, queries, dim, n, bins);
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
                worker.profile.emitted_pairs += bins.entries() - before;
        };
        // Dispatch on the epilogue, regroup and query precision. With the simd epilogue, bins16
        // gets the kernels' bins and csr the partitioned kernels' arena; otherwise the kernels fill
        // per-token runs, moved below into the reduce's input.
        if (simd_epilogue && packed)
            scan_binned(worker.bins16);
        else if (simd_epilogue && signs) {
            const size_t before = worker.csr.entries();
            tiles([&](auto width, size_t q) { sign_partitioned(width, q); });
            if (details)
                worker.profile.emitted_pairs += worker.csr.entries() - before;
        } else if (simd_epilogue) {
            const size_t before = worker.csr.entries();
            for (size_t q = g.begin; q < g.end;) {
                if (batch >= 4 && g.end - q >= 4) {
                    kernels::scan_bucket_tile_partitioned<4>(
                        view, g.cid, visits.data() + q, luts, queries, dim, n, worker.csr);
                    q += 4;
                } else if (batch >= 2 && g.end - q >= 2) {
                    kernels::scan_bucket_tile_partitioned<2>(
                        view, g.cid, visits.data() + q, luts, queries, dim, n, worker.csr);
                    q += 2;
                } else {
                    kernels::scan_bucket_tile_partitioned<1>(
                        view, g.cid, visits.data() + q, luts, queries, dim, n, worker.csr);
                    ++q;
                }
            }
            if (details)
                worker.profile.emitted_pairs += worker.csr.entries() - before;
        } else if (signs && dense) {
            // dense: each tile token's kept lanes go straight into its list, one 16-lane group at
            // a time (dense_sink), with no per-token run and no copy below.
            dense_sink<decltype(worker.dense_runs)> sink{
                worker.dense_runs, dense_ids ? dense_ids->perm.data() : nullptr};
            tiles([&](auto width, size_t q) { sign_tile(width, q, sink); });
        } else if (signs) {
            // merge: the kept matches go to per-token runs.
            kernels::run_sink<decltype(worker.tokens)> sink{worker.tokens, token_mask};
            tiles([&](auto width, size_t q) { sign_tile(width, q, sink); });
        } else
            for (size_t q = g.begin; q < g.end;) {
                if (batch >= 4 && g.end - q >= 4) {
                    score(std::integral_constant<size_t, 4>{}, q);
                    q += 4;
                } else if (batch >= 2 && g.end - q >= 2) {
                    score(std::integral_constant<size_t, 2>{}, q);
                    q += 2;
                } else {
                    score(std::integral_constant<size_t, 1>{}, q);
                    ++q;
                }
            }
        // The partials hold copies of the scores and no pointer into the bucket, so the loader's
        // buffer goes back before the local merges.
        if (loaded_partition)
            loaded_partition->owner.reset();
        const auto scored = clock::now();
        const auto pmu_scored = pmu::begin();
        if (details) {
            worker.profile.bucket_bytes += (n + 31) / 32 * 32 * cache.code_bytes_per_vector() +
                                           n * (sizeof(float) + sizeof(int));
        }
        // Moves each touched token's run into the reduce's input. Only the paths that fill
        // per-token runs set token_mask.
        while (token_mask) {
            const auto q = unsigned(__builtin_ctz(token_mask));
            token_mask &= token_mask - 1;
            if (details)
                worker.profile.emitted_pairs += worker.tokens[q].run.size();
            if (packed)
                worker.bins16.append(q, worker.tokens[q].run);
            else if (partitioned)
                worker.csr.append(q, worker.tokens[q].run);
            else if (dense) {  // 16-bit query: append unsorted; the dense reduce needs no order
                auto& run = worker.tokens[q].run;
                auto& list = worker.dense_runs[q];
                const size_t was = list.n;
                list.reserve_tail(run.size());
                std::copy(run.ids.begin(), run.ids.end(), list.ids.begin() + was);
                std::copy(run.scores.begin(), run.scores.end(), list.scores.begin() + was);
                list.n += run.size();
                if (dense_ids)
                    for (size_t i = was; i < list.n; ++i)
                        list.ids[i] = dense_ids->perm[size_t(list.ids[i])];
                run.clear();
            } else
                worker.tokens[q].insert(true);
        }
        const auto merged = clock::now();
        pmu::end(pmu::append, pmu_scored);
        ++worker.metrics.buckets;
        if (details) {
            worker.profile.document_tokens += n;
            worker.profile.token_pairs += n * (g.end - g.begin);
            worker.profile.partition_documents += partition_documents;
        }
        worker.metrics.materialize_work_ms += ms(began, loaded);
        worker.metrics.score_work_ms += ms(loaded, scored);
        worker.metrics.local_merge_work_ms += ms(scored, merged);
        if (sample) {
            sample->part = tid;
            sample->ordinal = selected;
            sample->cid = g.cid;
            sample->tokens = sample->owned_tokens = n;
            sample->visits = g.end - g.begin;
            sample->start_ms = ms(prepared, began);
            sample->materialize_ms = ms(began, loaded);
            sample->compute_ms = ms(loaded, merged);
        }
    };
    auto record_error = [&] {
        failed.store(true, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lock(error_mutex);
        if (!error)
            error = std::current_exception();
    };
    // After the scan: builds a worker's reduce input (csr: CSR by document range; merge:
    // its finished per-token runs).
    auto consolidate = [&](int tid) {
        auto& worker = state.workers[tid];
        if (failed.load(std::memory_order_relaxed))
            return;
        try {
            const auto pmu_c = pmu::begin();
            auto t = clock::now();
            if (packed) {
                // nothing to regroup: the kernels wrote the bins
            } else if (partitioned)
                worker.csr.build();
            else
                for (auto& token : worker.tokens)
                    token.finish(true);
            const double elapsed = ms(t, clock::now());
            pmu::end(pmu::append, pmu_c);
            worker.metrics.local_merge_work_ms += elapsed;
            if (details)
                worker.profile.consolidate_ms = elapsed;
        } catch (...) {
            record_error();
        }
    };
    if (inline_fetch) {
        // Each worker reads its share of the buckets, assigned by load, on its own ring and scans
        // each one as its read completes.
        std::vector<io::fetch_extent> extents(groups.size());
        std::vector<storage::persisted_ivf::read_extent> sources(groups.size());
        for (size_t i = 0; i < groups.size(); ++i) {
            sources[i] = storage->cluster_extent(groups[i].cid, state.align(cache));
            extents[i] = {sources[i].offset, sources[i].bytes, sources[i].payload_offset};
        }
        io::fetch_timing io;
        const auto consume = [&](size_t i, const uint8_t* data, size_t tid) {
            if (failed.load(std::memory_order_relaxed))
                return;
            try {
                const auto began = clock::now();
                const auto view =
                    storage->partition_view(groups[i].cid,
                                            sources[i].offset,
                                            data ? data - sources[i].payload_offset : nullptr,
                                            sources[i].bytes);
                scan_bucket(int(tid), i, &view, nullptr, began);
            } catch (...) {
                record_error();
            }
        };
        try {
            if (!state.submitted.empty()) {  // queued earlier (cross-query pipeline)
                auto queued = std::move(state.submitted.front());
                state.submitted.pop_front();
                bool same = queued.buckets.size() == groups.size();
                for (size_t i = 0; same && i < groups.size(); ++i)
                    same = queued.buckets[i] == groups[i].cid;
                if (!same) {
                    queued.job.consume(team, [](size_t, const uint8_t*, size_t) {});
                    throw std::logic_error("submitted bucket reads belong to other routes");
                }
                queued.job.consume(team, consume, &io);
            } else {
                io::fetch_batch(team,
                                storage->partition_file(),
                                extents,
                                io::fetch_slot::ivf,
                                cache.scan_config().fetch,
                                true,
                                consume,
                                &io);
            }
        } catch (...) {
            record_error();
        }
        state.inline_reads = io.reads;
        state.inline_read_bytes = io.bytes;
        state.inline_blocked_ms = io.blocked_ms;
        // Consolidate each worker's partials, one block per worker.
        team.for_blocks(size_t(threads), [&](size_t w, size_t) { consolidate(int(w)); });
    } else {
        // Two team calls rather than one with a barrier: scan every bucket, then consolidate each
        // worker's partials.
        std::vector<clock::time_point> loop_done(threads);
        team.run([&](exec::region& r) {
            const int tid = int(r.worker());
            r.for_each(groups.size(), [&](size_t ordinal) {
                if (failed.load(std::memory_order_relaxed))
                    return;
                try {
                    const auto began = clock::now();
                    storage::partition_prefetch::item loaded_partition;
                    size_t selected = ordinal;
                    if (partition) {
                        loaded_partition = state.partition_loader->take();
                        // group_of is reused across queries: check the stored index first.
                        if (loaded_partition.cid >= state.group_of.size() ||
                            state.group_of[loaded_partition.cid] >= groups.size() ||
                            groups[state.group_of[loaded_partition.cid]].cid !=
                                loaded_partition.cid)
                            throw std::runtime_error(
                                "streamed bucket is not in this query's routes");
                        selected = state.group_of[loaded_partition.cid];
                    }
                    scan_bucket(
                        tid, selected, nullptr, partition ? &loaded_partition : nullptr, began);
                } catch (...) {
                    record_error();
                }
            });
            if (details)
                loop_done[tid] = clock::now();
        });
        team.for_blocks(size_t(threads), [&](size_t w, size_t) {
            if (details) {
                auto& profile = state.workers[w].profile;
                profile.scan_loop_ms = ms(prepared, loop_done[w]);
                profile.scan_barrier_ms = ms(loop_done[w], clock::now());
            }
            consolidate(int(w));
        });
    }
    if (partition && !inline_fetch) {
        try {
            state.partition_loader->finish(bool(error));
        } catch (...) {
            if (!error)
                error = std::current_exception();
        }
    }
    if (error)
        std::rethrow_exception(error);
    const auto scanned = clock::now();
    pmu::end(pmu::scan, pmu_started);
    const auto pmu_scanned = pmu::begin();
    if (metrics && metrics->phase_mark)
        metrics->phase_mark(1);
    // merge: consolidate each query token across the workers before the cross-token join.
    // This cuts the join's fan-in from 32 x workers streams to 32, and the 32 token jobs schedule
    // dynamically. The workers keep owning their input runs.
    if (!partitioned && !dense) {
        team.for_each(32, [&](size_t q, size_t) {
            try {
                auto& combined = state.combined[q];
                combined.reset();
                for (const auto& worker : state.workers) {
                    combined.run = worker.tokens[q].run;
                    combined.insert(true);
                }
                combined.finish(true);
            } catch (...) {
                std::lock_guard<std::mutex> lock(error_mutex);
                if (!error)
                    error = std::current_exception();
            }
        });
        if (error)
            std::rethrow_exception(error);
    }
    const double token_join_ms = partitioned || dense ? 0 : ms(scanned, clock::now());
    if (packed) {
        if (fill)
            fill_missing_shifts(team, state);
        else
            for (auto& w : state.workers)
                w.partitioned_scratch.shifted = false;
    }
    const std::vector<double> merge_work_of =
        dense ? reduce_dense(team, state, docs, k, threads, details, dense_ids)
              : reduce_ranges(team, state, config, docs, k, threads, partitioned, packed, details);
    double merge_work = 0;
    for (double w : merge_work_of)
        merge_work += w;
    bucket_scan_metrics total = collect_metrics(
        state, partitioned, packed, details, partition, inline_fetch, token_join_ms);
    const auto merging = clock::now();
    // dense ends as merge does: its heaps are concatenated and sorted.
    std::vector<grouped_candidate> result =
        state.selected_valid ? state.selected : merge_tops(state, k, partitioned);
    timing.merge_ms = ms(merging, clock::now()) + last_select_ms();
    timing.topk_work_ms = 0;
    for (double w : last_finish_work())
        timing.topk_work_ms += w;
    total.fetch_barrier_ms = fetch_barrier_ms;
    total.reduce_row_bytes = sizeof(int) + sizeof(float);
    timing.prepare_ms = ms(started, prepared) - fetch_barrier_ms;
    timing.scan_ms = ms(prepared, scanned);
    timing.reduce_ms = ms(scanned, clock::now());
    pmu::end(pmu::reduce, pmu_scanned);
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
