# Tuning

Serving MARS well comes down to two decisions: where the index lives, which follows from your memory budget, and
which search setting to run, which follows from the recall you need. The first is a choice you make once; the second
`mars_tune` makes for you, by measuring settings on queries with known answers.

## Choose a placement

Each of the three tiers can be in DRAM or on SSD ([Concepts](concepts.md#tiers-and-placements)). The residual tier is
about three quarters of the index, so where it lives decides most of the memory. On the paper's 128-dimensional
corpora the IVF and flat tiers together take 40 to 48 bytes per token, and the index as a whole 186 to 205 (the
paper's Table 8 divided by the token counts).

| Placement | `--tiers` | DRAM it needs | When to use it |
|---|---|---|---|
| all DRAM | `ram,ram,ram` | the whole index (186 to 205 bytes per token), plus working memory | the index fits in memory and the highest throughput matters |
| hybrid | `ram,ram,ssd` | the IVF and flat tiers (40 to 48 bytes per token), plus working memory | the default choice with NVMe drives: 25 to 33% of the all-DRAM memory, at 73 to 87% of its throughput |
| all SSD | `ssd,ssd,ssd` | the router and working memory only | memory is scarce, or the corpus is far larger than memory |

On the paper's corpora at Recall@100 0.95 the three placements took 44 to 111 GiB, 15 to 27 GiB and 1.2 to 1.9 GiB of
peak DRAM (LoTTE, HotpotQA and MS MARCO, 266 to 597 million tokens; the paper's Table 4). On MS MARCO v2 (7.93 billion
tokens), whose 1.1 TiB residual tier exceeds the paper's 768 GiB server, the hybrid placement answered 1,884 queries
per second with 340 GiB of DRAM and all SSD 718 with 13.9 GiB at the same recall (Figure 9 and Section 7.9). With every tier on SSD the drives' read rate sets the throughput, so more
drives (striped, see [Building an index](building.md#striping-over-several-drives)) buy more queries per second.

Working memory grows with the number of queries in flight (`--lanes`), and the numbers above include it for the
paper's lane counts (96 lanes in DRAM and hybrid, 48 all on SSD).

## Tune for recall targets

`mars_tune` finds, for each recall target, the fastest setting (n_probe, K_doc, C_shortlist) that reaches the target
on a set of training queries, measured in the placement and with the threads you will serve with. It writes the
result into the index, where `mars_search --target` finds it.

```bash
build/mars_tune index queries.bin gt.tsv --query-ids train.ids --tiers ram,ram,ssd --threads 96 --lanes 96
build/mars_search index queries.bin --query-ids heldout.ids --tiers ram,ram,ssd --threads 96 --lanes 96 \
    --target 0.95 > run.out
python3 tools/summarize.py gt.tsv run.out
```

**Training queries.** The ground truth (`gt.tsv`, [Input data](data.md)) gives each training query's exact MaxSim
top k or more. Use a thousand or more queries so that the measured recall generalizes, keep a disjoint set to check
the result on, and draw both at random from queries like the ones you will serve. This matters more than it may seem.
On a test index built from the first 300,000 documents of LoTTE, which come from one of its five topical domains,
queries from that domain reached Recall@100 0.97 at the same setting where the other domains' queries reached 0.90 to
0.92. LoTTE's query file lists the domains one after another, so tuning on its first thousand queries tuned on that
one domain, and the chosen settings fell short of their targets on everything else.

**Placement and execution.** Tune with the `--tiers`, `--threads`, `--lanes` and `--kernels` you will serve with:
the fastest setting depends on them, since a setting that is cheap in DRAM may be expensive when its reads go to SSD.
The tuning file keeps one entry per placement and k, so tuning another placement adds to the file instead of
replacing it.

| Option | Default | Meaning |
|---|---|---|
| `--targets LIST` | `0.90:0.99:0.01` | the recall targets: a comma list (`0.9,0.95`) or `FROM:TO:STEP` |
| `--margin M` | 0.005 | a setting qualifies for target T when its training recall is at least T + min(M, (1 - T) / 10) |
| `--repeats N` | 3 | close finalists are measured N more times, interleaved, and the highest median throughput wins |
| `--gamma G\|fit` | the index's, else `fit` | the adaptive shortlist's error scale: fit it, or use G |
| `--no-write` | | do not write `INDEX/tuning.json` |
| `--out FILE` | | also write the chosen settings as a `mars_search` plan, one row `tT N_PROBE K_DOC C_SHORTLIST` per target |
| `--k N` | 100 | Recall@k, and results per query |
| `--tiers`, `--threads`, `--lanes`, `--kernels`, `--device` | as `mars_search` | the placement and execution the speed is measured in |
| `--queries N`, `--first Q`, `--query-ids FILE` | all | which queries of the query file to train on |

**The margin.** A setting chosen on training queries reaches a little less recall on new ones, because the choice
favours settings whose training recall happened to come out high. `mars_tune` therefore asks for a little more than
the target on the training queries: at most 0.005, and at most a tenth of the misses the target allows, since the
training recall's noise shrinks as recall approaches 1. The required recall is 0.905 for a target of 0.90, 0.955 for
0.95, 0.973 for 0.97 and 0.991 for 0.99. A target is reported as unreachable when no setting on the search grid
reaches its requirement.

**The tuning file.** `mars_tune` writes `INDEX/tuning.json` ([File formats](formats.md#tuning-file)) atomically: the
fitted gamma, and for this placement and k the chosen setting per target with its training recall and throughput,
along with the threads, lanes and kernels it was measured with. `mars_search --target T` reads the entry for its own
`--tiers` and `--k` and runs the fastest setting tuned for a target of at least T.

## How mars_tune searches

A setting's recall depends only on the setting and the placement, and its cost grows with each of the three knobs, so
the fastest setting for a target balances them. `mars_tune` measures each setting's recall and throughput in the same
pass, remembers every measurement, and makes most decisions on a sample to keep tuning short: the training queries are
shuffled with a fixed seed, and their first quarter (at least 200 queries, and all of them when there are 400 or
fewer) is the sample.

1. **Coarse grid, on the sample.** For K_doc of 5, 10, 20, 40 and 80 times k and C_shortlist of 0.90, 0.95 and 0.99,
   n_probe doubles from 8 (up to 1,024 and the number of IVF leaves) until the highest required recall is reached,
   recall stops growing (less than 0.002 per doubling), or the setting runs more than 5% slower than the fastest one
   that already reaches the highest requirement, since nothing slower can win any target.
2. **Fine search, per target.** Starting from the fastest coarse pair (K_doc, C_shortlist) that reaches the target on
   the sample, and the runner-up if it is within 10%, a coordinate descent tries K_doc a quarter-power of two smaller
   and larger, and C_shortlist one step either way on the grid 0.80, 0.85, 0.90, 0.925, 0.95, 0.9625, 0.975, 0.9825,
   0.99. Each candidate runs at its smallest n_probe that reaches the requirement on the sample, searched on a grid of
   quarter-powers of two (steps of about 19%), and the descent moves when a candidate is more than 2% faster, for at
   most three steps. All targets share the n_probe probes of a pair.
3. **Exact finish.** The ends of the descents within 5% of the fastest have their smallest n_probe found to the
   integer on all training queries (a probe that the sample places more than three standard errors from the
   requirement is decided on the sample alone), so the chosen setting reaches the required recall on all the training
   queries. When a target's two best candidates are within 5% of each other, both are measured
   `--repeats` more times, interleaved so that drift affects them alike, and the higher median throughput wins.

`mars_tune` prints a `[TUNE]` line for every pass (the stage, the setting, `queries=sample`, `rest` or `all`, the
recall with its standard error, and the throughput), then a table and a `[RESULT]` line per target, and a summary
line with the number of settings and passes and the time taken.

<a id="gamma"></a>

## Gamma

The adaptive shortlist models the error of a document's one-bit score as Gaussian, with a standard deviation of gamma
times a quantity it computes per query and document; C_shortlist is a confidence under that model. A different gamma
only renames the confidence (the shortlists the rule can produce are the same), so tuning alone would work with the
built-in 0.23. Fitting gamma keeps C_shortlist meaningful as a probability, so that 0.95 misses a true top-k document
about 5% of the time, on a new embedding model or quantization.

Before its search, `mars_tune` fits gamma on up to 500 training queries, one at a time at n_probe 32 and K_doc 18 k (at least 600),
with every candidate reranked exactly. For each query it takes the 600 best candidates by one-bit score and regresses
their eight-bit scores on their one-bit scores, fitting on the first half of the queries and checking the normalized
error on the second half. A `[GAMMA]` line prints the fit and its check: the normalized error should have a standard
deviation near 1 and quantiles near the normal ones. The fit is stored in `tuning.json`; later tuning runs reuse it
(unless `--gamma fit` asks for a new fit), and `mars_search` uses it for every search of the index.

## What the knobs do

You rarely need to set these by hand, but knowing what each buys helps to read a tuning result.

**n_probe** (`--nprobe`) is the number of IVF leaves each query token scans. It is the main recall knob: more leaves
find more of each query token's true neighbours, at the cost of scanning and merging more entries, and with the IVF
tier on SSD, reading more pages.

**K_doc** (`--k-doc`) is the number of candidates that leave token-level filtering for document-level filtering.
More candidates recover relevant documents that the scan ranked low because few of their tokens fell into probed
leaves, at the cost of scoring more one-bit records, which is expensive when the flat tier is on SSD. A higher K_doc
lets a lower n_probe reach the same recall, which is why the tuned settings trade the two against each other.

**C_shortlist** (`--c-shortlist`) is the adaptive shortlist's confidence: each query reranks the candidates whose
one-bit score could, with probability C, still reach its top k. A higher C reranks more documents per query, which
raises recall at the cost of more residual reads; easy queries stay cheap at any C because their top k stands clear of
the rest.

## Example

This example was measured on a small test server, not the paper's: one 12-core (24-thread) socket of a Xeon Silver
4214R (Cascade Lake, with AVX-512 VNNI and no AMX). On a test index of the first 300,000 LoTTE documents (37 million
tokens), all tiers in DRAM on 24 threads in 24 lanes, `mars_tune` tuned the ten default targets on 1,000 randomly drawn training queries in 8.1 minutes, the gamma
fit included (432 settings in 536 passes). It fitted gamma = 0.248, with a check standard deviation of 1.01. The
chosen settings, and their recall on the 1,931 remaining queries:

| Target | n_probe | K_doc | C_shortlist | Training recall | Training qps | Held-out recall | Held-out qps |
|---|---|---|---|---|---|---|---|
| 0.90 | 33 | 1,000 | 0.90 | 0.9058 | 816 | 0.9053 | 823 |
| 0.91 | 41 | 1,000 | 0.90 | 0.9152 | 782 | 0.9141 | 785 |
| 0.92 | 48 | 1,000 | 0.925 | 0.9256 | 728 | 0.9250 | 731 |
| 0.93 | 49 | 1,189 | 0.925 | 0.9353 | 669 | 0.9346 | 672 |
| 0.94 | 60 | 1,189 | 0.95 | 0.9451 | 607 | 0.9450 | 612 |
| 0.95 | 42 | 2,000 | 0.95 | 0.9554 | 501 | 0.9544 | 503 |
| 0.96 | 78 | 1,682 | 0.95 | 0.9641 | 486 | 0.9640 | 488 |
| 0.97 | 108 | 2,000 | 0.95 | 0.9730 | 402 | 0.9734 | 414 |
| 0.98 | 132 | 2,378 | 0.975 | 0.9820 | 336 | 0.9824 | 336 |
| 0.99 | 208 | 3,364 | 0.99 | 0.9910 | 231 | 0.9911 | 231 |

Every setting reached its target on the held-out queries, each within 0.001 of its training recall, which is the
margin doing its job. The settings also show the trade the search makes: up to 0.94 it raises n_probe at a modest
K_doc, at 0.95 it switches to a larger K_doc with fewer probes, and the highest targets raise all three knobs.
