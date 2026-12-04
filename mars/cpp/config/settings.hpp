#pragma once
// The search library's settings, with their defaults and validation, in one place. mars_search
// builds them from a device profile (from_values: MARS_* KEY=VALUE pairs, e.g. a profile file)
// and its command-line flags; tests build them in code or from KEY=VALUE arguments. Each field
// names its MARS_* key; fields without one are set only by mars_search flags or in code. The
// environment is not read (the MARS_* environment variables and MARS_CONFIG were removed in
// 2026-11).
#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace mars {

// io_uring rings of the SSD reads (io/uring_reader.hpp, io/fetch_worker.hpp).
struct uring_settings {
    // The defaults of depth and max_depth (see slot_limit in io/fetch_worker.hpp).
    static constexpr size_t default_depth = 256, default_max_depth = 512;
    // Unset values keep the calling component's base options.
    std::optional<size_t>
        depth;  // MARS_URING_DEPTH: reads a stage keeps in flight at least (default 256)
    // MARS_URING_MAX_DEPTH: most reads a stage keeps in flight (default 512, at most 4096); the
    // rest are sent as its reads complete.
    std::optional<size_t> max_depth;
    // MARS_URING_POLL_BUDGET: with iopoll, most reads a worker keeps at the device across its
    // rings (default 48). A polled read releases its device tag only when its ring is polled, so a
    // worker that blocks in submission for want of a free tag would wait forever. The default
    // keeps two workers that share a poll queue within its tags.
    std::optional<size_t> poll_budget;
    std::optional<std::string> flags;  // MARS_URING_FLAGS (parsed by io::parse_uring_flags)
};

// Selection (stage 1): the IVF scan and the reduction to candidate documents.
struct ivf_settings {
    // MARS_IVF_REDUCE (mars_search --reduce): partitioned (the default, the partitioned reduction:
    // scan runs scattered by document range and reduced with direct-address maxima and sums) |
    // merge (WARP's sorted-list merge, the baseline: per-token sorted runs merged during the
    // scan, then a 32-way document join) | dense (corpus-wide arrays: per-token maxima and sums
    // per thread, stamped by generation).
    std::string reduce = "partitioned";
    // No settings key: the partitioned reduction's document range is 1 << range_shift documents
    // (mars_search --range-docs); the scan epilogue is simd | scalar (a test variant). The range is
    // 2^16, the most its 16-bit offsets address: fewer ranges, fewer bins to reset and walk per
    // query. Against 2^15 (identical ids): MS MARCO v2 hybrid +27% and all
    // SSD +7%, Wikipedia hybrid +10%, MS MARCO hybrid +4%, all SSD unchanged on the smaller two.
    unsigned range_shift = 16;
    std::string scan_epilogue = "simd";
    // MARS_IVF_REGROUP, the partitioned reduction's input: bins16 (ours: the scan kernels append
    // each entry, its score in 16 bits, to its (document range, query token) bin, see
    // search/stages/reduce/bins.hpp; then the fused reduce and the buffered top-k) | csr (the
    // baseline: an arena of runs, counted and scattered into CSR after the scan; a heap top-k).
    // The library default is the exact path, which the scan tests compare with a float
    // reference. mars_search's default is bins16 with a 4-bit query (apps/search_options.hpp).
    std::string regroup = "csr";
    // MARS_IVF_QUERY_BITS, the scan's query precision: 16 (16-bit FastScan tables of the float
    // query) | 4 (RaBitQ's symmetric 4-bit query: 8-bit tables, 16-bit sums;
    // kernels/fastscan/fastscan_bits4_avx512.hpp) | 1 (the query's signs: matches counted with
    // 8-bit tables; kernels/fastscan/fastscan_bits1_avx512.hpp).
    unsigned scan_query_bits = 16;
    // MARS_IVF_QUERY_SCALE, the 4-bit query's step: query (the default: one step for all the
    // query's tokens, so scores are exact integers and need no factor, as with the 1-bit query)
    // | token (RaBitQ's per-token step and the stored factors; scores scaled into bins16 units).
    std::string scan_query_scale = "query";
    // Missing-token fill (mars_search --fill-missing; bins16 regroup): the reduction ranks the
    // candidates by the scan score A plus, for each query token without a positive pair in the
    // candidate, that token's fill level, 0.5 x the mean of its kept scan scores (see
    // fill_missing_shifts in search/stages/ivf_scan/bucket_owned_scan.cpp). Off: by A alone.
    bool fill_missing = false;
    // MARS_IVF_REDUCE_WORKERS / mars_search --reduce-workers: partitioned reduction slots per
    // query. auto or 0 (default) = the query's whole team; N = at most N.
    size_t reduce_workers = 0;
    // MARS_IVF_REDUCE_PASSES / mars_search --reduce-passes (Section 7.3's merge study): the bins16
    // reduction in 1 fused pass per range or 2 (per-token maxima, then sums); same results.
    // MARS_IVF_DENSE_IDS / --dense-ids: the dense reduction's index: direct (the document ID) |
    // identity (through an identity table) | permuted (a random permutation, seed 1); same results.
    unsigned reduce_passes = 1;
    std::string dense_ids = "direct";
    // MARS_IVF_REDUCE_STATE / mars_search --reduce-state: the bins16 fused reduction's state per
    // document: auto = 32-bit when the scan's scores are exact and small enough (<= 1023, the
    // 4-bit query at dim <= 146) and the sums fit 16 bits, else 64-bit | 64 = always 64-bit (the
    // ablation); same results.
    std::string reduce_state = "auto";
    // No settings key: the per-bucket cost profile and the scan's diagnostics (tests and tools).
    bool cost_profile = false;
    bool stage1_diagnostics = false;

    bool partitioned() const { return reduce == "partitioned"; }
};

// The IVF partition loader (storage/partition_prefetch.hpp), which reads the IVF tier on SSD on
// its own threads in the pread fetch mode.
struct partition_settings {
    size_t io_workers = 4;  // MARS_IVF_PARTITION_IO_WORKERS (pread threads)
    // No settings key (tests set them): the largest coalesced read (a multiple of 4 KiB; 0: no
    // coalescing), the coalescing gap, a barrier that loads every bucket before the scan starts,
    // and the per-read timeline.
    size_t coalesce_bytes = 0, gap_bytes = 0;
    bool fetch_barrier = false, fetch_trace = false;
};

// Refinement (stage 2): the K_doc candidates scored with the flat tier's 1-bit records, which
// picks the shortlist for reranking.
struct refine_settings {
    // MARS_REFINE_BACKEND: lut (FastScan tables) | amx (integer query, AMX-INT8) | vnni (the same
    // integer query and scores on AVX-512 VNNI) | auto (amx if available, else lut).
    std::string backend = "lut";
    // MARS_REFINE_QUERY_BITS: 8 (the default: an int8 query, one AMX product per 64 dimensions
    // instead of two, or 8-bit FastScan tables, one lookup per code nibble instead of two) | 16
    // (an int16 query or 16-bit tables). 8 suffices because the refinement only picks the
    // shortlist, and the coarser query leaves recall unchanged.
    size_t query_bits = 8;
    // mars_search --refine-prefetch N: with resident flat records, prefetch (into L2) every cache
    // line of the record N candidates ahead of the one being scored; 0 = none.
    size_t prefetch = 0;
};

// Reranking (stage 3): the shortlist scored with the residual tier.
struct rerank_settings {
    // MARS_RERANK_KERNEL: blocked | pairwise (float query) | vnni | amx (integer query) | scalar
    // | auto (amx > vnni > blocked).
    std::string kernel = "blocked";
    // MARS_RERANK_QUERY_BITS: 16 (int16 query) | 8 (int8 query, AMX only: half the tile
    // products; changes scores). Kernel names and bits are resolved against the CPU once, by
    // kernels::plan_kernels.
    size_t query_bits = 16;
    // mars_search --rerank-prefetch N: with resident residual records, prefetch (into L2) the
    // record N shortlist documents ahead of the one being reranked; 0 = none.
    size_t prefetch = 0;
};

// How the SSD tiers are read (io/fetch.hpp).
struct disk_settings {
    // MARS_DISK_STREAM: consume records as their reads complete, overlapping reads with compute.
    bool stream = true;
    // MARS_FETCH_BACKEND, the fetch mode of every SSD tier (IVF, flat, residual): pread | inline
    // (default) | stream | cross. See io/fetch.hpp.
    std::string fetch_backend = "inline";
    // No settings key: in stream mode, records per chunk and chunks submitted ahead of the one
    // being consumed.
    size_t fetch_chunk = 16, fetch_ahead = 1;
    // MARS_DISK_COALESCE: merge reads whose pages touch into one read, in every fetch mode. It
    // pays off when the placement puts a query's documents together.
    bool coalesce_reads = false;
    // MARS_DISK_COALESCE_GAP: with coalescing, also merge reads at most this many bytes apart,
    // reading the gap (a multiple of 512; 0 = touching reads only).
    size_t coalesce_gap_bytes = 0;
    // MARS_DIRECT_ALIGN: the granularity of O_DIRECT tier reads, auto (0: the file's direct-I/O
    // alignment, e.g. 512 on drives with 512-byte sectors, else 4096) or a power of two in
    // 512 .. 4096. Reads cover the records rounded out to it.
    size_t direct_align = 0;
};

struct settings {
    uring_settings uring;
    ivf_settings ivf;
    partition_settings partition;
    refine_settings refine;
    rerank_settings rerank;
    disk_settings disk;

    // The defaults overridden by the given MARS_* values; unknown keys throw.
    static settings from_values(const std::map<std::string, std::string>& values);
    // A file of MARS_* KEY=VALUE lines (# starts a comment); unknown keys throw.
    static std::map<std::string, std::string> read_file(const std::string& path);
    // Every setting with its effective value, as one JSON object.
    std::string json() const;
    // The MARS_* keys a settings file may hold.
    static const std::vector<std::string>& keys();

private:
    static settings parse(const std::map<std::string, std::string>& values);
};
}  // namespace mars
