# Concepts

This page explains what MARS computes and how it organizes the work, in the terms the rest of the documentation and
the paper use. [Architecture](architecture.md) maps the same ideas onto the code.

## Multi-vector retrieval

A multi-vector (late-interaction) model such as ColBERT encodes a document as one embedding per token rather than one
embedding for the whole text. A query is encoded the same way; with ColBERTv2 every query has 32 token embeddings of
128 dimensions, and all embeddings are unit-normalized. The relevance of a document to a query is their **MaxSim**
score: for each query token, take its largest inner product with any of the document's tokens, and sum these maxima
over the query tokens.

MaxSim ranks documents more accurately than a single-vector score, but it is expensive. A corpus of a few million
passages holds hundreds of millions of token embeddings, and scoring every document exactly for every query is out of
the question. MARS answers a query with the exact top-k documents most of the time while reading only a small part of
the index, and it measures how often it succeeds as **Recall@k**: the fraction of the exact MaxSim top k that it
returns.

## Three stages

MARS narrows the corpus to its answer in three stages. Each stage reads a different representation of the tokens,
called a **tier**, and each tier is more precise and more expensive per document than the one before.

```mermaid
flowchart LR
    Q[query: 32 tokens] --> R[routing:<br/>n_probe IVF leaves per token]
    R --> S[token-level filtering:<br/>scan one-bit codes, merge into<br/>document scores, keep K_doc]
    S --> D[document-level filtering:<br/>one-bit MaxSim of each candidate,<br/>adaptive shortlist]
    D --> P[reranking:<br/>eight-bit residuals,<br/>high plane then low plane]
    P --> A[top k]
```

**Token-level filtering** reads the **IVF tier**. At build time the tokens of the whole corpus are clustered with
two-level k-means into IVF **leaves** of about 500 to 1,000 tokens each, and every token is stored in its leaf as a
**one-bit code**: the sign of each dimension after a random rotation, as in RaBitQ. For each query token, a small
**router** (the coarse clusters and an int8 copy of the leaf centroids) picks the **n_probe** nearest leaves. The scan
then scores every code in those leaves against the query token, keeps the matches, and merges them into one score per
document with a partitioned reduction: documents are split into ranges, and each range's matches are combined in
cache. A document that no probed leaf holds for some query token receives a fill value for that token (half the mean
of the token's kept scores) instead of zero. The **K_doc** documents with the highest merged scores become the
candidates. This stage touches the most data, so its scores are integers computed from a four-bit query, which makes
them cheap and independent of how the work is split among threads.

**Document-level filtering** reads the **flat tier**, which stores every document's one-bit token codes together, in
groups of eight tokens. For each candidate, MARS computes MaxSim between the query and the candidate's one-bit codes
over all of its tokens, which corrects the scan's view of the document (the scan only saw the tokens that happened to
fall in probed leaves). From these scores the **adaptive shortlist** decides which candidates go on to reranking.
Rather than keeping a fixed number, it keeps every candidate whose one-bit score could still, with probability
**C_shortlist**, place it in the top k once scored exactly. The probability comes from an error model of the one-bit
score whose scale, gamma, is fitted per index (see [Tuning](tuning.md#gamma)). An easy query, whose top k stands well
clear of the rest, reranks few documents; a hard one reranks more.

**Reranking** reads the **residual tier**, which stores every token at eight bits per dimension. The eight bits are
split into two files: the **high plane** holds the top four bits of each value and the **low plane** the bottom four.
**Progressive reranking** first scores each shortlisted document from its high plane alone, as if every low four-bit
value sat at the middle of its range. That score comes with an interval, and for most documents the interval already
shows whether the document belongs in the top k. Only documents whose rank the high plane leaves undecided read their
low plane, which restores the exact eight-bit score. The decision is made with confidence 0.99 against the documents
ranked k, k + 1 and 10, so the first ten results come out in exact eight-bit order and the rest of the top k in an
order the high plane determines.

The three numbers that trade recall for speed are therefore n_probe (how much of the IVF each query token scans),
K_doc (how many candidates reach document-level filtering) and C_shortlist (how many of them are reranked).
`mars_tune` chooses them for you; [Tuning](tuning.md#what-the-knobs-do) describes each in more detail.

## Tiers and placements

An index is a directory with one file per tier, and each tier can be served from DRAM or read from SSD at search
time. On the paper's 128-dimensional corpora (its Table 8), the IVF and flat tiers together take 40 to 48 bytes per
token, 21 to 25% of the index, and the two residual planes 141 to 159 bytes per token, about three quarters of it.
The router is small (0.13 GiB on LoTTE, HotpotQA and MS MARCO, 2 GiB on MS MARCO v2), and the stages keep it in DRAM.

`mars_search --tiers I,F,R` says where the IVF, flat and residual tiers live. Three combinations, called
**placements**, cover the useful range:

| Placement | `--tiers` | Peak DRAM on the paper's corpora (Recall@100 0.95) | What it costs |
|---|---|---|---|
| all DRAM | `ram,ram,ram` | 44 to 111 GiB | the whole index in memory; no SSD reads, the highest throughput |
| hybrid | `ram,ram,ssd` | 15 to 27 GiB | the residual planes on SSD; about one small read per shortlisted document, at 73 to 87% of the all-DRAM throughput |
| all SSD | `ssd,ssd,ssd` | 1.2 to 1.9 GiB | every tier on SSD; the drives' read rate bounds throughput, 18 to 27% of all DRAM on six drives |

The memory and throughput figures are the paper's (Table 4 and Section 7.2: LoTTE, HotpotQA and MS MARCO, 266 to 597
million tokens, on its 48-core server with six NVMe drives). They were measured with the paper's engine, whose
in-memory IVF also held a 4-byte factor per token that no stage used; the current engine drops it, so placements
with the IVF in DRAM need 1.0 to 2.2 GiB less on these corpora (4 bytes times the token count).

The default, `ram,ssd,ssd`, keeps only the IVF in memory. [Tuning](tuning.md#choose-a-placement) explains how to pick
a placement for a memory budget.

Reading from SSD is cheap in MARS because of how the build lays the index out. Documents are stored in **similarity
order**, a walk over a nearest-neighbour graph of the documents, so documents that tend to be retrieved together sit
on the same 4 KiB pages; the IVF leaves are ordered the same way, so leaves probed by one query are often adjacent and
their reads merge. Each record is placed so that it touches no more pages than its size requires. When the flat tier
is on SSD, the other documents on a candidate's pages (its **page-mates**) are scored too, since their records
arrive with the same read. Reads go through io_uring, with hundreds in flight per worker, and an index can be striped
over several drives so that all of them serve a query's reads in parallel.

## Lanes and threads

`mars_search` runs queries in **lanes**: each lane answers one query at a time on its own share of the threads
(`--threads` divided by `--lanes`). Many lanes of one thread each give the highest throughput, because no query waits
for another's threads; fewer lanes with more threads each give lower latency per query. The paper's throughput runs
use one lane per hardware thread when the tiers are in DRAM or hybrid, and one lane per physical core with every
tier on SSD.
