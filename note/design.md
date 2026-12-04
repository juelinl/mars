# Design notes

How MARS's search is organized in the code, and the measurements behind its defaults that the paper does not spell
out. The measurements come from the AWS i7i instances MARS was tuned on, unless a note says otherwise.

## The search pipeline

A query passes through six stages (`mars/cpp/search/stages/`), each reading one tier of the index. The paper's stages
(Figure 1) group them: IVF search (routing and the scan) and the merge make up token-level filtering, then come
document-level filtering and reranking. Each output row's `stages` object times them under the keys below.

| Paper stage | Output key | Directory | Reads | Does |
|---|---|---|---|---|
| query preparation | `query_prep` | `query_prep` | rotation | rotates and quantizes the 32 query tokens, builds their Gram matrix |
| IVF search: routing | `ivf_route` | `routing` | router | picks the IVF leaves each query token probes (`N_PROBE`) |
| IVF search: scan | `ivf_scan` | `ivf_scan` | IVF tier | scores the probed leaves' one-bit codes and appends the matches to the partitioned bins (per document range) |
| merge | `merge` | `reduce` | (in cache) | the partitioned document-score reduction: combines each range's matches into document scores, fills missing tokens, keeps `K_DOC` |
| document-level filtering | `doc_filter` | `doc_filter` | flat tier | scores the candidates' one-bit records with every query token, cuts the shortlist |
| reranking | `rerank` | `rerank` | residuals | scores the shortlist at eight bits, progressively from the high and low planes |

`mars/cpp/search/searcher.cpp` runs the stages for one query; `mars/cpp/apps/mars_search.cpp` runs many queries at
once: each lane is a closed loop of one query at a time with its own threads (`--lanes`, `--threads`), and every tier
is either resident (`ram`) or read from the drives (`ssd`) per `--tiers I,F,R`. The other directories hold the
scoring kernels (`kernels`), the worker pool (`exec`), io_uring reads and striped files (`io`), the index formats
(`storage`), index construction (`construction`), settings and device profiles (`config`), per-query traces
(`trace`), shared numerics (`core`, with RaBitQ-Library's code in `core/rabitq`) and tests (`tests`).

**Names in the code.** Where the code, its options and its output name something differently from the paper:

| In the code | In the paper |
|---|---|
| IVF tier; `bucket` in identifiers | IVF leaves (inverted lists) |
| coarse clusters, `router` | the centroid router |
| flat tier, flat records | document records |
| refinement (`kernels/refine`, `--refine-*`) | document-level filtering's one-bit scoring |
| residual tier | residuals, split into the high and low planes |
| `reduce` (directory), `--reduce partitioned`, `--regroup bins16` | merge: partitioned reduction, its per-range bins |
| `--reduce merge` (`sorted_merge`) | WARP's sorted-list merge |
| `--reduce dense` | arrays indexed by document ID, as in Chimera |
| `--nprobe`, `--k-doc`, `--c-shortlist`, `--c-low` | n_probe, K_doc, C_shortlist, C_low |
| lane | worker (one query at a time on its own threads) |
| the final index; the `docorder` variants | similarity order; document-ID order |

## Routing

**Probes per token.** A query token probes clamp(k, 32, 256) coarse clusters to find its k leaves. Against the
narrower clamp(k / 2, 32, 128), at equal recall, the wider rule gave 4-13% more throughput on HotpotQA at Recall@100
0.95-0.993, 0-10% more on MS MARCO (more at higher recall), and the same within 0.7% on LoTTE; more probes add a
little recall at a given setting for 1-3% more routing time.

**Coarse selection.** Selecting among all 4,096 coarse clusters with branches costs about 35 microseconds per token;
a sampled threshold with branchless AVX-512 compresses returns the same buckets without most of that cost. The
coarse GEMM uses compile-time loop bounds (32 tokens x 4,096 centroids: 1.56 ms with a runtime bound, 0.3 ms
without spills).

**Balancing the int8 router.** Buckets hold 6 to 627 leaves (mean 128) and are probed by 1 to 32 query tokens, so one
bucket can cost tens of times another; the leaf work is split into block ranges of about equal estimated cost.

## Token-level filtering

**Integer scores.** With the scan's query quantized to one bit, or to four bits with one quantization step for the whole
query, every scan score is an exact integer. The final top-k selection then uses per-worker score histograms instead of
sorts and a serial merge, and every reduction design (the partitioned bins, CSR, a sorted-list merge, dense arrays)
gives bit-identical results, since integer sums do not depend on their order. This is why Figure 5's reductions return
the same documents.

**Missing-token fill.** A candidate with no kept match for a query token gets 0.5 x the mean of that token's kept
scan scores. A fixed fraction of the token's typical kept score ranked best among the forms compared (quantiles, the
maximum, the count, least-squares fits), one constant served all three corpora, and 0.5 stayed within about 0.002
Recall@100 of the best fraction at every K_doc from half to twice the operating points (0.4 was 0.004 away; 1.0
collapsed recall). The mean, kept as a running sum and count per group, ranks like a 256-bin histogram's median within
0.001 recall at a few percent of the scan's time instead of 20-30%. The shifts are rounded to integers so the sums
stay exact.

**The partitioned reduction.** On LoTTE a 16-lane scan group spans on average 2.2 document ranges and keeps 11.4
entries. The fused AVX-512 kernel writes back every ready lane's state, unchanged ones included: masking out the
unchanged writes made it 4-6% slower. The scan plan orders a query's (bucket, token) visits with a stable 11-bit radix
sort (std::sort cost about 0.1 ms per query).

**Bin records and the reduction state.** The scan appends each kept entry to its document range's bin as a 4-byte
record (a 2-bit token area and a 30-bit position), in chunks handed out from one growable pool in 16 KiB blocks. A range
expected to receive at least 48 entries per worker (the running fraction of kept entries times the tokens routed to the
range, over workers x ranges) takes fixed 64-entry chunks; sparser ranges take chunks growing from 16 to 128 entries, so
sparse ranges waste little memory and dense ones avoid chunk switches. The reduction keeps one 32-bit word per document
of the range (a 16-bit sum, a 10-bit running maximum aligned with the entry score, and a 6-bit token stamp) whenever the
query's scores fit, i.e. the score bound is at most 1,023 (896 for a 128-dimensional four-bit query); otherwise, or with
`--reduce-state 64`, the 64-bit state. Both give the same sums. Against wider records and the 64-bit state, MS MARCO
v2's hybrid gained 17%, and the other Figure 9, Table 4 and Figure 1 cells moved by -1% to +4%, with identical results
everywhere.

## Refinement and the adaptive shortlist

**Refinement kernels.** For flat records stored as 8-token sign codes, the AMX kernel with document tokens as tile rows
is the fastest form: about 325 ns per HotpotQA document, against 480 ns for the 32-token FastScan AMX kernel and 585
ns with query rows, all with the same scores. Decoding the sign codes into AMX rows with one masked 64-byte load and
a byte permute took 96 ns per document against 165 ns with a mask move per row. An int8 refinement query (8-bit
FastScan tables) left recall unchanged on HotpotQA and LoTTE, since refinement only picks the shortlist, and halves
the products of the 16-bit query.

**Resident tiers.** Prefetching resident records two candidates ahead and placing the resident tiers on transparent
huge pages cut refinement's time per document by 24% and raised throughput 4-11% on HotpotQA and 1-4% on LoTTE
(every tier in DRAM, 96 lanes), with identical results.

**The adaptive shortlist.** The error of a document's one-bit score, against its eight-bit score, is modeled as
Gaussian with variance gamma^2 V, V the shared-winner sum of the query's Gram matrix (Section 6 of the paper); MARS
uses gamma = 0.23. `mars_search --rerank-calibrate` measures it, one query at a time: it regresses each query's 2 x
SHORTLIST best candidates' eight-bit scores on their one-bit scores (a plan row with a fixed shortlist of 300: the 600
best, as in the paper) on the first half of the queries and checks the normalized error on the second half. On
LoTTE's held-out set 1 at n_probe 32 and K_doc 1,800, every tier in DRAM, it gives 0.228, with a normalized error of
standard deviation 0.98 on the check half; 200 queries fix gamma to about +-1.5%:

    mars_search BUNDLE heldout/queries.bin --tiers ram,ram,ram --lanes 1 --plan cal.plan --k 100 --rerank-calibrate
    # cal.plan: n32-k1800-s300 32 1800 300

The threshold uses the
mean V of the k best documents instead of each candidate's own, which does as well at equal recall and needs V for a
few documents only: estimated from 8 of the k best (one from the middle of each of 8 rank blocks), it kept the
threshold within about 1.3% per query, the shortlist within about one document, and Recall@100 within 0.0001 of
using all k. Figure 7 compares this model with simpler ones.

## Reranking and progressive reranking

**Residual layouts.** The served residual files use 4 KiB pages in the grouped layout: documents go back to back in
the placement order and move to a fresh page only when they would otherwise touch one page more than they need, so
each document costs one read of its minimum page count. Repacking writes about 64 MiB spans at once (per-document
writes would be small read-modify-writes of partial pages); the repacked file is compared document by document with
its source before it replaces it.

**High and low planes.** Progressive reranking splits the eight-bit residual into two four-bit files: the high plane
scores a document as if every low four-bit value were at its midpoint, and the low plane, read only for documents whose
rank the high plane leaves undecided, rebuilds the exact eight-bit record (an AVX-512 interleave of the two planes),
which the eight-bit kernel then scores. The interval of each document's high-plane score comes from the shared-winner
model with the low values uniform (variance 21.25); on held-out queries its coverage matched the Gaussian quantiles. The
default decision rule compares each document with the documents ranked k, k + 1 and m (`--top-m`, 10) at confidence
0.99, which reached full eight-bit reranking's Recall@10 for 0.2-0.4% more SSD bytes than 0.95.

**When it is on.** `--progressive auto` reranks progressively whenever the bundle has planes, at every index
location: it was at least as fast as full eight-bit reranking in the hybrid placement, 5-8% faster with every tier on
SSD, and 1.3-3.5% faster with every tier in DRAM on i7i (AMX); `--progressive off` reranks at full eight bits. Two
further steps are on in the hybrid placement only: early low-plane reads, which overlap the low plane's reads
with the high plane's arrival (on LoTTE 41-44 documents per query read early for 33-34 needed, against 174 with the
running bounds alone; with every tier on SSD the drives are the bottleneck and early reads only add bytes), and an
int8 query for the high plane's pass, which needs AMX (on another CPU the pass uses the 16-bit query, with slightly
different bounds).

**Memory per query in flight.** High-plane records arrive in reused read buffers, so the codes of documents that may
still need their low plane are copied into a per-lane arena; documents already below k running lower bounds are not
kept.

## Reading from SSD

**Device profile.** The i7i drives have 4 KiB physical sectors (4 KiB reads at 512-byte offsets reach 485K IOPS,
aligned ones 659K), so the `i7i` profile reads whole 4 KiB pages and merges only touching reads (merging across gaps
lost), with registered files and buffers. The profile sets the bytes read, not the results (`--device generic`
takes the read granularity from the file system).

**Ring depth.** A stage keeps 256 to 512 reads in flight per worker. Against 64 / 128, with every tier on SSD: one
query on 8 threads ran 7-9% faster on six drives; on one drive p50 fell from 8.4 to 7.0 ms and p99 from 15.1 to 8.0
ms, and 96 lanes gained 17% throughput; six drives at full load lost 3-3.5%. Deeper rings gained nothing.

**IVF placement.** Packed IVF leaves cost about 35% of their read pages in rounding (HotpotQA); moving a leaf to the
next page whenever that makes it touch fewer pages, and delta-coding document IDs (2.23 instead of 4 bytes per entry),
cut the pages read. For normalized tokens quantized without a centroid residual, the one-bit estimator's factor is
nearly constant (0.2214, coefficient of variation 2.3%), so the one-bit tiers store none.

**Page-mates.** With the flat tier on SSD, a candidate's read covers whole pages, which also hold other documents'
records; `--page-mates on` refines those documents too, at no extra read. With the flat tier in DRAM it changes
nothing.

## Construction

**One pass.** `mars_build --onepass` reads the raw embeddings once (O_DIRECT, 32 MiB pieces on parallel threads; a
buffered single stream reaches well under half of a drive's bandwidth), rotates and encodes them, partitions the
tokens with two-level k-means, builds the document kNN graph, orders documents and leaves, and writes the striped
tiers. The float16 copy of the embeddings in the data store is exact: reading it widens each value to the float32 it
came from, so a build from it equals a build from the float32 file.

**The kNN graph and the order.** Documents are placed by a walk over a Chamfer kNN graph of their one-bit codes (k =
16). NN-descent over the documents' mean embeddings gives the walk's start (an exact brute force over the means took
579 of 638 seconds on MS MARCO); it cut the graph build from 75.5 to 51.6 s (LoTTE), 231.7 to 72.2 s (HotpotQA) and
625.4 to 128.4 s (MS MARCO) for 0.006-0.008 lower recall@16 against the exact Chamfer neighbours. In a replay of LoTTE
with every tier on SSD at Recall@100 0.95, k of 8, 32, 64 and 128 changed refinement's read requests by +1.0%, -0.9%,
-1.9% and -2.6% relative to 16, at 0.6, 1.7, 3.1 and 5.9 times the build time. The graph is built in parallel, so two
builds from scratch can order documents differently (the partition is deterministic); `--download` rebuilds the
paper's exact order.

**Ports of the reference scripts.** The document and leaf orders were first written in Python (numpy); the C++ ports
reproduce those scripts' orders byte for byte, which requires reimplementing numpy's PCG64 generator and pairwise
float summation exactly. The tests check fixed hashes of the orders.

## Executor

Idle workers spin for 500 microseconds before sleeping: with 50, they fell asleep between the successive stages of
one query, and the wake-ups added about 35% to its latency. The spin loops read the clock once every 64 pauses (every
pause cost 13% of the cycles with 8 threads per query). Narrowing a poorly scaling stage's worker count under
contention was measured and lost: the pool already hands free workers to whichever query has work.
