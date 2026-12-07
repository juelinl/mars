# Design notes

The measurements behind MARS's defaults that the paper does not spell out, grouped by stage. They were taken during
development on the paper's server (an AWS i7i.metal-24xl instance: a 48-core Intel Xeon Platinum 8559C with AVX-512
and AMX, 768 GiB of DRAM and six NVMe drives), unless a note says otherwise; they compare design alternatives and
are not the paper's results, which its evaluation reports.
[Architecture](architecture.md) describes how the stages are organized in the code, and [Concepts](concepts.md) what
each one does.

## Routing

**Probes per token.** A query token probes clamp(k, 32, 256) coarse clusters to find its k leaves. Against the
narrower clamp(k / 2, 32, 128), at equal recall, the wider rule gave 4-13% more throughput on HotpotQA at Recall@100
0.95-0.993, 0-10% more on MS MARCO (more at higher recall), and the same within 0.7% on LoTTE; more probes add a
little recall at a given setting for 1-3% more routing time.

**Coarse selection.** Selecting among all 4,096 coarse clusters with branches costs about 35 microseconds per token;
a sampled threshold with branchless AVX-512 compresses returns the same coarse clusters without most of that cost. The
coarse GEMM uses compile-time loop bounds (32 tokens x 4,096 centroids: 1.56 ms with a runtime bound, 0.3 ms
without spills).

**Balancing the int8 router.** Coarse clusters hold 6 to 627 leaves (mean 128) and are probed by 1 to 32 query
tokens, so one coarse cluster can cost tens of times another; the leaf work is split into block ranges of about equal estimated cost.

## Token-level filtering

**Integer scores.** The scan's query is quantized to four bits with one quantization step for the whole query
(RaBitQ's four-bit query, with a single step instead of one per token), so every scan score is an exact integer
and needs no per-token scale or factor. The final top-k selection then uses per-worker score histograms instead of
sorts and a serial merge, and the result does not depend on how the work was split, since integer sums do not depend
on their order. (The paper's Figure 5 compares this reduction with a sorted-list merge and dense arrays on the same
integer scores: all return the same documents.)

**Missing-token fill.** A candidate with no kept match for a query token gets 0.5 x the mean of that token's kept
scan scores. A fixed fraction of the token's typical kept score ranked best among the forms compared (quantiles, the
maximum, the count, least-squares fits), one constant served all three corpora, and 0.5 stayed within about 0.002
Recall@100 of the best fraction at every K_doc from half to twice the operating points (0.4 was 0.004 away; 1.0
collapsed recall). The mean, kept as a running sum and count per group, ranks like a 256-bin histogram's median within
0.001 recall at a few percent of the scan's time instead of 20-30%. The shifts are rounded to integers so the sums
stay exact.

**The partitioned reduction.** On LoTTE a 16-lane scan group spans on average 2.2 document ranges and keeps 11.4
entries. The fused AVX-512 kernel writes back every ready lane's state, unchanged ones included: masking out the
unchanged writes made it 4-6% slower. The scan plan orders a query's (leaf, token) visits with a stable 11-bit radix
sort (std::sort cost about 0.1 ms per query).

**Bin records and the reduction state.** The scan appends each kept entry to its document range's bin as a 4-byte
record (a 2-bit token area and a 30-bit position), in chunks handed out from one growable pool in 16 KiB blocks. A range
expected to receive at least 48 entries per worker (the running fraction of kept entries times the tokens routed to the
range, over workers x ranges) takes fixed 64-entry chunks; sparser ranges take chunks growing from 16 to 128 entries, so
sparse ranges waste little memory and dense ones avoid chunk switches. Chunks link backwards: each new chunk
records where the bin's previous chunk ended, so a bin is a single 32-bit record (its next slot) and the reduction
walks the bin from its tail; per-token maxima do not depend on the order. The reduction keeps one 32-bit word per document
of the range (a 16-bit sum, a 10-bit running maximum aligned with the entry score, and a 6-bit token stamp) whenever the
query's sums fit: the score bound is at most 1,023 (896 for a 128-dimensional four-bit query) and the sums' range,
[sum of min(0, shift), sum of max(0, bound + shift)] over the query tokens, spans fewer than 2^16 values. With the fill's
shifts that range is tokens x bound wide, so 64-token queries of 128 dimensions fit (57,344); otherwise the
64-bit state. Both give the same sums. Against wider records and the 64-bit state, MS MARCO
v2's hybrid placement gained 17%, and the paper's other measurements moved by -1% to +4%, with identical results
everywhere. The paper's MS MARCO v2 results (its Figure 9) were measured with this design, the 32-bit state and the
density-sized bin chunks.

## Refinement and the adaptive shortlist

**Refinement kernels.** For flat records stored as 8-token sign codes, the AMX kernel with document tokens as tile rows
is the fastest form: about 325 ns per HotpotQA document, against 480 ns for the 32-token FastScan AMX kernel and 585
ns with query rows, all with the same scores. Decoding the sign codes into AMX rows with one masked 64-byte load and
a byte permute took 96 ns per document against 165 ns with a mask move per row. The refinement query is int8 (8-bit
FastScan tables without VNNI): against a 16-bit query it left recall unchanged on HotpotQA and LoTTE, since
refinement only picks the shortlist, and halves the products. Without AMX, the VNNI kernel computes the AMX kernel's
integer sums and scores exactly, and on a Xeon Silver 4214R (VNNI, no AMX) it was 16-25% faster end to end than the
FastScan tables, which quantize the query differently. On AVX-512 without VNNI (Skylake-SP) the same kernel runs
each VNNI product as `vpmaddubsw` plus an int16 add (`refine/one_bit_avx512bw.cpp`; the sign bytes are 0 or 1, so
the int16 sums cannot saturate), with the same scores. The tables repacked every candidate's record into 32-token
blocks for each query, so the integer kernel was faster end to end with VNNI unused: on the Xeon Silver 4214R 27%,
13% and 1% at 16, 32 and 64 query tokens, on a Xeon Gold 6526Y 22%, 15% and 9%, at equal recall. So `--kernels auto`
refines with AMX, else VNNI, else AVX-512 BW, with the same scores on every CPU (`lut` keeps the tables on request),
and the adaptive shortlist's winners come from the same int8 query everywhere.

**Reranking on VNNI.** A 4-bit value 2^4 sign + code is at most 31, so for 16-token queries the VNNI rerank decodes
4-bit tokens to bytes as the AMX kernel does and multiplies them with `vpdpbusd` against the query's int8 high and
low bytes (q16 = 256 high + low): one broadcast per 4 dimensions feeds two products, where the int16 path broadcasts
per 2 dimensions, and the decode does a third of the work. The integer sums, so the scores, are unchanged; the rerank
stage took 12% less time on the Xeon Silver 4214R and 11% less on the Xeon Gold 6526Y (VNNI forced), throughput
+4.8% and +3.8%. With 32 and 64 query tokens the byte path was 3-4% faster on the Silver (one 512-bit FMA unit) but
2-3% slower on the Gold (two), so longer queries and 8-bit codes keep the int16 path. Two other changes left the time
unchanged or worse and were dropped: decoding 12-token blocks just before their tiles instead of the whole document
first (VNNI unchanged, the float kernel 5% slower), and a 24-token register tile for 16-token queries (12-15%
slower).

**Resident tiers.** Prefetching resident records two candidates ahead and placing the resident tiers on transparent
huge pages cut refinement's time per document by 24% and raised throughput 4-11% on HotpotQA and 1-4% on LoTTE
(every tier in DRAM, 96 lanes), with identical results.

**The adaptive shortlist.** The error of a document's one-bit score, against its eight-bit score, is modeled as
Gaussian with variance gamma^2 V, V the shared-winner sum of the query's Gram matrix (Section 6 of the paper); MARS
uses gamma = 0.23 when the index has no fitted value. `mars_tune` fits it (see [Tuning](tuning.md#gamma)), one query
at a time: it regresses each query's 2 x 300 best candidates' eight-bit scores on their one-bit scores (the 600 best, as
in the paper) on the first half of the queries and checks the normalized error on the second half. On LoTTE's held-out
set 1 at n_probe 32 and K_doc 1,800, every tier in DRAM, it gives 0.228, with a normalized error of standard deviation
0.98 on the check half; 200 queries fix gamma to about +-1.5%. A different gamma only renames C_shortlist (the
shortlists the rule can produce are the same), so the fit matters for reading C_shortlist as a probability, not for
the speed a tuned setting reaches.

The threshold uses the
mean V of the k best documents instead of each candidate's own, which does as well at equal recall and needs V for a
few documents only: estimated from 8 of the k best (one from the middle of each of 8 rank blocks), it kept the
threshold within about 1.3% per query, the shortlist within about one document, and Recall@100 within 0.0001 of
using all k. Figure 7 compares this model with simpler ones.

## Reranking and progressive reranking

**Residual layouts.** The residual planes use 4 KiB pages in the grouped layout: documents go back to back in the
placement order and move to a fresh page only when they would otherwise touch one page more than they need, so each
document costs one read of its minimum page count.

**High and low planes.** Progressive reranking splits the eight-bit residual into two four-bit files: the high plane
scores a document as if every low four-bit value were at its midpoint, and the low plane, read only for documents whose
rank the high plane leaves undecided, rebuilds the exact eight-bit record (an AVX-512 interleave of the two planes),
which the eight-bit kernel then scores. The interval of each document's high-plane score comes from the shared-winner
model with the low values uniform (variance 21.25); on held-out queries its coverage matched the Gaussian quantiles. The
default decision rule compares each document with the documents ranked k, k + 1 and m (m = 10, fixed) at confidence
0.99, which reached full eight-bit reranking's Recall@10 for 0.2-0.4% more SSD bytes than 0.95.

**Always on.** Reranking is progressive at every index location, and an index stores only the two planes (no
eight-bit file): it was at least as fast as full eight-bit reranking in the hybrid placement, 5-8% faster with every
tier on SSD, and 1.3-3.5% faster with every tier in DRAM (with AMX). Fitting gamma (`mars_tune`) reads both
planes of every candidate, which is exact eight-bit reranking. Two further steps are on in the hybrid placement only: early low-plane reads, which overlap the low plane's reads
with the high plane's arrival (on LoTTE 41-44 documents per query read early for 33-34 needed, against 174 with the
running bounds alone; with every tier on SSD the drives are the bottleneck and early reads only add bytes), and an
int8 query for the high plane's pass, which needs AMX (on another CPU the pass uses the 16-bit query, with slightly
different bounds).

**Memory per query in flight.** High-plane records arrive in reused read buffers, so the codes of documents that may
still need their low plane are copied into a per-lane arena; documents already below k running lower bounds are not
kept.

## Reading from SSD

**Device profile.** The drives of the instances MARS was tuned on have 4 KiB physical sectors, and reads that are
not aligned to them are slower, so their profile (`--device i7i`) reads whole 4 KiB pages
and merges only touching reads (merging across gaps lost), with registered files and buffers. The profile sets the bytes read, not the results (`--device generic`
takes the read granularity from the file system).

**Ring depth.** A stage keeps 256 to 512 reads in flight per worker. Against 64 / 128, with every tier on SSD: one
query on 8 threads ran 7-9% faster on six drives; on one drive p50 fell from 8.4 to 7.0 ms and p99 from 15.1 to 8.0
ms, and 96 lanes gained 17% throughput; six drives at full load lost 3-3.5%. Deeper rings gained nothing.

**IVF placement.** Packed IVF leaves cost about 35% of their read pages in rounding (HotpotQA); moving a leaf to the
next page whenever that makes it touch fewer pages cuts the pages read. For normalized tokens quantized without a centroid residual, the one-bit estimator's factor is
nearly constant (0.2214, coefficient of variation 2.3%), so the one-bit tiers store none.

**Page-mates.** With the flat tier on SSD, a candidate's read covers whole pages, which also hold other documents'
records; MARS refines those documents too (they compete for the shortlist, whose size is unchanged), at no extra
read, as in the paper's SSD runs. With the flat tier in DRAM there are no page-mates.

## Construction

**One pass.** `mars_build` reads the raw embeddings once (O_DIRECT, 32 MiB pieces on parallel threads; a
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
builds from scratch can order documents differently (the partition is deterministic); a build at an index's own
orders reproduces it exactly ([Building an index](building.md#configuration)).

**Ports of the reference scripts.** The document and leaf orders were first written in Python (numpy); the C++ ports
reproduce those scripts' orders byte for byte, which requires reimplementing numpy's PCG64 generator and pairwise
float summation exactly. The tests check fixed hashes of the orders.

## Executor

Idle workers spin for 500 microseconds before sleeping: with 50, they fell asleep between the successive stages of
one query, and the wake-ups added about 35% to its latency. The spin loops read the clock once every 64 pauses (every
pause cost 13% of the cycles with 8 threads per query). Narrowing a poorly scaling stage's worker count under
contention was measured and lost: the pool already hands free workers to whichever query has work.
