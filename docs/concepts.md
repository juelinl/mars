# Retrieval concepts

## Multi-vector retrieval and MaxSim

A late-interaction model represents each document and query with a sequence of token embeddings.
For each query token, MaxSim takes its largest inner product with any token in the document.
The sum of those maxima is the document's score. Exact retrieval computes this score for every
document in the corpus.

MARS approximates the exact ranking by filtering candidates with compact token codes and
reranking a shortlist with higher-precision codes.

| Stage | What it does | Search setting |
| --- | --- | --- |
| Token-level filtering | Routes each query token to nearby inverted-file (IVF) partitions, called leaves. Scans their one-bit token codes and collects candidate documents. | `n_probe` selects the number of leaves per query token. `k_doc` caps the document candidates. |
| Document-level filtering | Scores those candidates using their complete one-bit document codes and forms an adaptive shortlist. | `c_shortlist` sets the confidence threshold for keeping documents whose scores could reach the top `k`. |
| Reranking | Rescores shortlisted documents with eight-bit codes and returns the top `k`. | `k` sets the result count. |

## Index placement

The IVF, flat one-bit document codes, and higher-precision residuals can each be served from DRAM
or SSD. Choose a placement when opening an index. Routing metadata, the document table, and the
rotation data remain in memory in every placement.

| Placement | Python name | CLI `--tiers` | Query-time reads |
| --- | --- | --- | --- |
| All DRAM | `all_dram` | `ram,ram,ram` | All three tiers are in memory. |
| Hybrid (default) | `hybrid` | `ram,ram,ssd` | Both filtering tiers are in memory. Reranking reads residuals from SSD. |
| All SSD | `all_ssd` | `ssd,ssd,ssd` | All three tiers are read from SSD as needed. |

In the paper's LoTTE, HotpotQA, and MS MARCO passage experiments at Recall@100 of at least 0.95, peak DRAM
was 44–111 GiB for all DRAM, 15–27 GiB for hybrid, and 1.2–1.9 GiB for all SSD. Hybrid achieved
73–87% of all-DRAM throughput on those workloads. All SSD achieved 18–27% on six NVMe drives.
[Paper, Table 4](https://arxiv.org/html/2612.04573v1) · [Placement notes](../.agents/concepts.md#tiers-and-placements).

Use `mars.estimate_memory` to estimate the resident size of your own index. Allow additional
memory for opening the index and running queries. [Python API](python.md#module-functions).

## Several drives

MARS can read from multiple SSDs in parallel. This can improve throughput when SSD reads limit search.

| Drive setup | How to build the index |
| --- | --- |
| One drive or an existing RAID 0 volume | Set `out` to a directory on that filesystem and leave `shard_roots` empty. |
| Two or more drives with separate filesystems | Let MARS stripe the tier files. Pass one directory per drive in `shard_roots`, or repeat `--shard-root DIR` on the command line. |

For example, build across two NVMe drives and reopen the index from the same directory:

```python
index_dir = "/home/me/lotte"
shard_roots = ["/mnt/nvme0", "/mnt/nvme1"]

mars.build(emb_path, doclens_path, out=index_dir, shard_roots=shard_roots)
index = mars.Index(index_dir, placement="all_ssd")
```

MARS writes successive chunks of each tier file to the drives in turn. The default chunk size is
512 KiB. In this example, the shards live under `/mnt/nvme0/lotte` and `/mnt/nvme1/lotte`.
The manifest, index metadata, and `.stripes` files stay in `index_dir`.

- Keep the drives mounted at their original paths. Each `.stripes` file records the absolute paths of its shards.
- Give each index that uses the same shard roots a distinct directory name. MARS uses that name for the shard folder on each drive.
- To check a striped index, run `mars.verify_index(index_dir)`. It opens the shards, checks logical file sizes against the manifest, and verifies any recorded checksums.

[Striping details](../.agents/building.md#striping-over-several-drives).

## Recall and search settings

Recall@k is the fraction of the exact top `k` documents returned among the first `k` results,
averaged over queries. Tuning measures recall against exact MaxSim results on representative
queries and selects the fastest tested setting that meets each target with a margin.

MARS saves tuned settings by placement, `k`, and number of token embeddings per query. Tune with the hardware, worker count, and lane
count you will use for search. Compare measured recall on held-out queries with your target.
[Tuning walkthrough](getting-started.md#tune-and-measure-recall) · [Tuner details](../.agents/tuning.md).

## Worker threads and query lanes

A lane processes one query at a time. A batch can run multiple queries concurrently by splitting
the worker threads among lanes. More lanes generally favor batch throughput. Fewer lanes give
each query more worker threads and can reduce single-query latency.
