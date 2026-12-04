# Plans: the settings each experiment runs

One TSV per experiment, one row per table cell or figure point (or per process): what to run. The paper's measured
values for the same cells are in [`../reference/`](../reference/README.md), keyed by the same columns. Common columns:

| Column | Meaning |
|---|---|
| `dataset`, `target` | the cell: corpus and Recall@100 target |
| `system`, `config` | which `search.sh` runs it and how (MARS placement and options, e.g. `ssd+full8+percore`, or a baseline's index variant and concurrency) |
| `plan_row` | the setting the paper's run used, as a plan line (MARS names it `n<N_PROBE>-k<K_DOC>-c<C_SHORTLIST>`, or `-s<SHORTLIST>` for a fixed shortlist; format: the system's `search.sh` header) |
| `block`, `row`, `part`, `panel`, `arm`, `series` | the table's block or row, the figure's panel, arm or series |

Each cell's setting is the fastest setting of a per-cell search that reached the target in all three repeats (measured
settings only, no interpolation). The plans freeze those settings, so the experiments measure them rather than search
again. Throughput is the median over three rotated repeats and peak memory the largest peak PSS of the setting alone in
a fresh process, unless the reference says otherwise; each experiment's script (`script/sh/<experiment>.sh`) gives its
protocol. Tables 2, 3 and 8 run no plan: Tables 2 and 3 come from the corpus files, Table 8 from builds of the index
(`mars/build.json`).

## Per plan

- **figure1.tsv**: MS MARCO at Recall@100 >= 0.95. (a) LEMUR, MARS (AMX, partitioned reduction) and Chimera-CPU with
  hyperthreading off, one query per physical core, stage times averaged over the queries and then the repeats. (b) the
  all-DRAM throughput and the bytes per query and tier with every tier on SSD at the same setting, against the drives'
  bandwidth.
- **table4.tsv**: MARS in its three placements and the in-memory baselines, each at the concurrency it was measured at.
- **chimera_cpu.tsv**: Chimera-CPU (the document-ID-order FastScan index, RaBitQ-Library's AVX-512 kernels, dense
  arrays): `dram` Table 4's all-DRAM row (96 x 1, hyperthreading on, Figure 5's setting), `ssd` and `mem` Table 4's
  all-SSD throughput and memory.
- **figure4.tsv**: every plotted point: each system's Pareto front over its points at Recall >= 0.85, MARS thinned to
  the fastest point just passing each 0.01 of recall (each 0.005 from Recall@10 0.95); the union of both panels.
- **table5.tsv**: LEMUR at its fastest setting within 0.01 of exact MaxSim's relevance, WARP on its XTR index, and
  all-SSD MARS at its fastest setting matching or exceeding LEMUR's relevance.
- **figure5.tsv**: the scoring kernels x reductions, all tiers in DRAM, hyperthreading off, 48 one-thread lanes,
  `--profile`, no fill, full eight-bit reranking, at Figure 1a's settings.
- **merge_profile.tsv**: Section 7.3's merge profiling, one setting per corpus (Figure 1a's), under Figure 5's
  conditions with AMX.
- **table6.tsv**: the all-SSD chain from Chimera-CPU to MARS, 48 x 1; each row's settings frozen per target (rows 6 and
  7 share theirs).
- **table7.tsv**: the hybrid at Recall@100 0.99, fixed shortlist, adaptive shortlist and progressive reranking.
- **figure6.tsv**: the hybrid (96 x 1) at Table 7's settings over the first N drives (fixed shortlist and MARS), and
  MARS with every tier in DRAM.
- **figure7.tsv**: the error-model replays, each corpus's all-DRAM 0.95 setting over held-out sets 1 and 2.
- **unseen.tsv**: all-SSD MARS on held-out set 2 at the settings selected on set 1 (the fastest setting whose set-1
  Recall@100 exceeds the target by at least two standard errors).
- **figure8.tsv**: all-SSD MARS at Recall@100 0.99 over the first N drives; p99 latency at full, 80% and 50% load
  (Poisson arrivals); one query at a time on 1-32 cores, all DRAM.
- **figure9.tsv**: the larger corpora (Wikipedia, MS MARCO v2): MARS hybrid and all-SSD, Chimera-CPU all-SSD, and PLAID
  (in DRAM on Wikipedia, memory-mapped from SSD on MS MARCO v2). `script/sh/figure9.sh` runs every bar from the
  corpora's raw files (`dataset/README.md`, "The larger corpora").
