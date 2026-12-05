# Concepts

**Multi-vector retrieval.** A ColBERT-style model encodes each document as one embedding per token. A document's
score for a query is its MaxSim: for each query token, the largest inner product with any document token, summed over
the query tokens. MARS returns each query's top k documents by MaxSim while reading a small part of the index;
Recall@k is the fraction of the exact top k it returns.

**Three stages.** Each stage reads a more precise representation of the tokens than the one before:

1. **Token-level filtering** scans the one-bit codes of the IVF leaves nearest each query token and keeps the best
   K_doc documents.
2. **Document-level filtering** scores those documents with their one-bit codes and keeps a shortlist.
3. **Reranking** scores the shortlist with eight-bit codes and returns the top k.

**Three knobs.** n_probe (IVF leaves per query token), K_doc (candidates after the first stage) and C_shortlist (how
confident the shortlist must be) trade speed for recall. You rarely set them yourself: tuning (`index.tune`, or
`mars_tune`) picks the fastest values for each recall target, and a search at a target (`target_recall`, or
`mars_search --target`) uses them.

**Placements.** Each part of the index can live in DRAM or on SSD. On the paper's corpora (Recall@100 0.95):

| Placement | `--tiers` | DRAM used | Throughput |
|---|---|---|---|
| all DRAM | `ram,ram,ram` | 44 to 111 GiB | highest |
| hybrid (default) | `ram,ram,ssd` | 15 to 27 GiB | 73 to 87% of all DRAM |
| all SSD | `ssd,ssd,ssd` | 1.2 to 1.9 GiB | 18 to 27% of all DRAM, on six drives |

Choose the placement that fits your memory, then tune for it: the fastest settings differ between placements.

**Lanes.** An index opened with N lanes (`lanes=N` in Python, `--lanes N` on the command line) runs N queries of a
batch at once, each on its share of the threads. Many one-thread lanes give the highest throughput; fewer lanes with
more threads give lower latency per query.
