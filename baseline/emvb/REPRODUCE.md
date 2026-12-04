# Reproducing the EMVB baseline

Three scripts, run from the repository root. `script/config.sh` sets the paths (`ROOT`, `STORE`) and the thread count
(`NCPU`); `script/run.sh prepare --system plaid,emvb` runs steps 1 and 2 for every corpus (PLAID first: EMVB's index
is built from PLAID's), and the experiments run step 3. What the patches and the driver change and how the index is
built: [README.md](README.md).

## 1. `setup.sh`

```bash
baseline/emvb/setup.sh
```

Fetches upstream and its submodules at the pinned commits into `baseline/emvb/upstream/`, applies `patches/`,
creates the conda environment `$ROOT/envs/emvb` and builds `perf_emvb` and `mvr_emvb` into `$ROOT/build/emvb`
(logs `$ROOT/build/emvb.cmake.log`, `$ROOT/build/emvb.build.log`). Needs Linux x86-64 with AVX-512, GCC >= 12, zlib
headers (Ubuntu: `zlib1g-dev`), git and network access; `CONDA=` selects a conda, mamba or micromamba binary.

## 2. `index.sh`

```bash
baseline/plaid/index.sh lotte              # first: PLAID's index, whose eight-bit partition EMVB reuses
baseline/emvb/index.sh lotte               # from scratch, CPU only (after setup.sh)
baseline/emvb/index.sh lotte --download    # the paper's index from the data store (PLAID's not needed)
```

Both first fetch the corpus's inputs (`fetch_raw`) to `$DATA/<d>/raw/`, and both write
`$DATA/<d>/emvb/shared` and `.../pq128` (markers `.shared.done`, `.pq128.done`: a finished index is kept).

From scratch, `index.sh` needs `$DATA/<d>/plaid/8bit` (built or downloaded by PLAID's `index.sh`; over the
downloaded one, the inputs are the paper's) and runs, in the environment of step 1:

```bash
$ROOT/envs/emvb/bin/python -I py/emvb_build.py $DATA/<d>/raw/emb.f16.bin $DATA/<d>/raw/doclens.bin \
    $DATA/<d>/plaid/8bit $DATA/<d>/emvb --variants pq128 --parts 8 --threads $((NCPU / 8)) \
    > $DATA/<d>/emvb/emvb_build.out
```

Defaults that make the paper's parameters: `--sample 262144 --seed 0 --train-threads 16`. Progress and checks go to
`$DATA/<d>/emvb/build.log`: the `shared:` line must show `equals_plaid_ivf: True` and the paper's centroid count
(LoTTE 131,072, HotpotQA and MS MARCO 262,144). `--parts` and `--threads` only split the encoding. The paper's
HotpotQA index took 27 min on a 48-thread Xeon Silver 4214R server; on the paper's machine the build has not been
timed, and its memory has not been measured. Disk: 35-79 GiB per corpus (README).

`--download` unpacks `$STORE/<d>/emvb/shared.tar` and the paper's `pq128.tar` instead. The store keeps `pq128.tar`
as a skeleton (`pq128.skel.tar`: the tar without its PQ codes, 99.6% of it; `pq128.skel.json`: where the codes go and
the original tar's SHA-256). The codes are a deterministic function of the token embeddings, `shared.tar` and the
trained codebook in the skeleton: `py/restore_emvb.py` (numpy only) recomputes them with faiss's float32 encoding rule
and rebuilds the tar, accepted only if its SHA-256 equals the original's. With 32 workers this took 6-13 min per
corpus, about 1 GiB of memory per worker; the full tar (34-77 GB) is written to `$ROOT/tmp` while it runs.

## 3. `search.sh`

```bash
baseline/emvb/search.sh lotte W96 PLAN > OUT.out
DRY_RUN=1 baseline/emvb/search.sh lotte W96 PLAN     # print the command only
```

`CONFIG` is `W<workers>`: EMVB's own execution (one query at a time per single-threaded scorer) in `<workers>`
processes forked from one loaded `pq128` index, pinned to CPUs 0 .. `<workers>`-1 (48: one per core of the paper's
machine; 96: both hyperthreads), two warm-up queries per worker. `PLAN` has one setting per line,
`ID NPROBE THRESH N_DOC_TO_SCORE OUT_SECOND_STAGE THRESH_QUERY` (`#` starts a comment), for example
`n16_t0.3_d32000_o4000_q0.5 16 0.3 32000 4000 0.5`. The script runs every evaluation query of the corpus (`NQ=N`: the
first N), one pass per setting, k = 100:

```bash
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $ROOT/build/emvb/mvr_emvb --index $DATA/<d>/emvb/pq128 \
    --queries QUERIES --plan PLAN --first 0 --nq NQ --passes 1 --warmup 2 --workers W --cpus 0-<W-1>
```

Score the output against the exact ground truth (qps, latency, Recall@10 and @100 per setting):

```bash
python3 script/py/summarize.py $DATA/<d>/raw/gt.tsv OUT.out     # HotpotQA: raw/test/gt.tsv
```

The settings and configurations of each table cell are in `script/plans/`.
