# Reference: the paper's measured values

One TSV per experiment: the values the paper reports, which each report (`script/py/<experiment>.py`) prints beside
the values of a run. The plans ([`../plans/`](../plans/README.md)) say what each experiment runs; these files say what
the paper measured. A row is a table cell or figure point, keyed by the same columns as its plan row (`dataset`,
`target`, `system`, `config`, `block`, `row`, `part`, `panel`, `arm`, `series`, `n`), and by `setting` (the plan row's
name) where the keys alone do not tell cells apart. `script/py/reference.py` reads both and joins them on these keys.
Values are as the paper prints them, or as in the data file a figure is drawn from; an empty cell is a value the paper
does not report.

## How the values were taken

Unless a file's notes below say otherwise:
- **Throughput** (`qps`, queries per second): the median over three rotated repeats, each process over every
  evaluation query.
- **Peak memory** (`gib`, GiB = 2^30 bytes): the largest peak PSS of the process tree over the repeats, the setting
  alone in a fresh process.
- **Recall** (`r10`, `r100`): Recall@10 and Recall@100 against exact MaxSim's top 100.
- **Times** (`*_ms`): milliseconds per query, the mean over a run's queries, then the mean over the repeats.

## Per file

| File | Values (units) | Notes |
|---|---|---|
| `table2.tsv` | `fp32_doc_gib`, `int8_token_gib` (GiB, 2^30 bytes); `documents`, `tokens` (as printed, millions); `eval_queries`, `heldout1`, `heldout2` (queries) | Tables 2 and 3, counted from the corpus files |
| `figure1.tsv` | `value`, in `unit`: ms per stage and total (a); QPS, MB per query and tier, GB/s (b) | (a) one query per core; (b) the all-DRAM throughput (mean over three repeats), the bytes per query and tier with every tier on SSD, and the drives' fio read rate |
| `table4.tsv` | `qps`, `gib` (GiB) | MARS's `qps` as printed (whole numbers); `gib`: each cell's own run |
| `chimera_cpu.tsv` | `qps`, `gib` (rows `dram`, `ssd`, `mem`) | Table 4's Chimera-CPU rows (`ssd` at 0.99: Table 6's first row) |
| `figure4.tsv` | `qps`, `r10`, `r100` | every plotted point; recall is the mean over the repeats |
| `table5.tsv` | `rel`, `qps` | `rel`: Success@5 (LoTTE), nDCG@10 (HotpotQA), MRR@10 (MS MARCO) of the first repeat's documents against the human labels |
| `figure5.tsv` | `query_ms`, `merge_ms`, `qps` | one query per core; `merge_ms`: the merge stage and the scan's per-token merge; `qps`: the mean over the repeats |
| `merge_profile.tsv` | `*_k` (thousands of misses per merge), `*_mcyc` (millions of cycles per merge), `merge_ms_*` (ms per query), `qps_*`, `dense_mb` (MB) | per merge, summed over every lane (`dense_one_mcyc`: one lane); times and throughput are means over the repeats; `dense_mb`: a query's dense arrays, two 8-byte values per document |
| `table6.tsv` | `qps` | the paper prints each row relative to the first |
| `table7.tsv` | `mb` (SSD MB read per query, the mean over the repeats), `qps` | |
| `figure6.tsv` | `qps` | |
| `figure7.tsv` | `cov_q1`-`cov_q4`, `cov_all` (%), `docs`, `base` (documents per query) | the figure's data: coverage at a nominal 99% on held-out set 2, by quartile of winner sharing and overall; work per query at the strictest matched-recall target, and its base (the fixed-length shortlist; the deployed shortlist) |
| `unseen.tsv` | `r100` | on held-out set 2; the runs are deterministic |
| `figure8.tsv` | `value`: QPS (`drives`), p99 latency in ms (`load`), mean ms per query (`cores`) | `load`: the median over the runs of each run's p99 from arrival; `n`: drives, % of capacity (100: the closed loop) or cores |
| `figure9.tsv` | `qps`, `gib` | PLAID: its best of three repeats, and its memory from a separate run under the sampler |
| `table8.tsv` | `router_gib`, `filter_gib`, `rerank_gib`, `total_gib` (GiB on disk); `build_s`, `planes_s` (wall seconds); `build_gib`, `planes_gib` (peak resident GiB) | one build per corpus |
