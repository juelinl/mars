# Reproducing the PLAID baseline

Three scripts, run from the repository root. `script/config.sh` sets the paths (`ROOT`, `STORE`) and the thread count
(`NCPU`); `script/run.sh prepare --system plaid` runs steps 1 and 2 for every corpus, and the experiments run step 3.
What the adapter changes and how the indexes are built: [README.md](README.md).

## 1. `setup.sh`

```bash
baseline/plaid/setup.sh
```

Unpacks the measured conda environment to `$ROOT/envs/plaid` (`unpack_env` in `script/sh/common.sh`) and compiles
ColBERT's C++ extensions for this CPU into `$ROOT/build/torch_ext`. Needs Linux x86-64 and a host C++ compiler. Never
copy `torch_ext` from another machine: torch caches extensions by name only.

## 2. `index.sh`

```bash
baseline/plaid/index.sh lotte               # from scratch, CPU only (after setup.sh)
baseline/plaid/index.sh lotte --download    # the paper's indexes from the data store
```

Both first fetch the corpus's inputs (`fetch_raw`: `emb.f16.bin`, `doclens.bin`, queries and ground truth) to
`$DATA/<d>/raw/`, and both write `$DATA/<d>/plaid/4bit` and `.../8bit`. An index whose `metadata.json`
exists (written last) is kept.

From scratch, for each of 4 and 8 bits, `index.sh` runs (in the environment of step 1, with `PYTHONPATH=upstream`
and `TORCH_EXTENSIONS_DIR=$ROOT/build/torch_ext`):

```bash
python py/plaid_mvr.py index $DATA/<d>/raw/emb.f16.bin $DATA/<d>/raw/doclens.bin $DATA/<d>/plaid \
    <b>bit --nbits <b> --kmeans-niters 4 --threads $NCPU > $DATA/<d>/plaid/<b>bit.log
```

The log's last line is a JSON summary (`documents`, `tokens`, `nbits`, `seconds`, `peak_rss_gib`, `index_bytes`).
The index's `plan.json` must show the paper's `num_partitions` (LoTTE 131,072, HotpotQA and MS MARCO 262,144) and
`num_embeddings_est` equal to the token count. The parameters, and how this build differs from the paper's GPU build:
README, *Indexes*. The paper's build took 16-52 min per index on a GPU (README); this CPU build at full scale has not
been timed. Disk: 18-75 GiB per index.

**On a GPU instead.** The CPU build is slow at full scale (a corpus subset suggests a day or more per index); the
paper's indexes were built on one V100 in 16-52 min each. Upstream switches to the GPU by itself when torch sees a
device: k-means in faiss-gpu and the token assignment on the GPU. With upstream's GPU environment:

```bash
conda env create -f baseline/plaid/upstream/conda_env.yml -p $ROOT/envs/plaid-gpu
```
```bash
PLAID_ENV=$ROOT/envs/plaid-gpu CUDA_VISIBLE_DEVICES=0 baseline/plaid/index.sh lotte
```

The same parameters; the centroids differ numerically from a CPU build (float16 on the GPU), as the paper's did.
This route has not been run in this repository. An index built on another machine can also be copied into
`dataset/<d>/plaid/`.

`--download` copies `$STORE/<d>/plaid/{4bit,8bit}/` instead and restores their residuals. The store keeps each index
without its `<i>.residuals.pt` files (95% of it): they are a deterministic function of the token embeddings, the
centroids, the bucket cutoffs and the stored codes, and `py/restore_residuals.py` recomputes them on the CPU in PLAID's
environment (run `setup.sh` first), byte for byte. Each restored file is then checked against the original's SHA-256
(`$STORE/<d>/plaid/<bits>bit.residuals.sha256`), and `.restored` in the index marks it done. With 32 workers this took
2.5-6 min per index; each worker needs about 10 GiB of memory (`PLAID_RESTORE_WORKERS`, default `NCPU` but at most one
per 10 GiB available). Log: `$DATA/<d>/plaid/<bits>bit.restore.log`.

## 3. `search.sh`

```bash
baseline/plaid/search.sh lotte 8bit/T2-W48 PLAN > OUT.out
DRY_RUN=1 baseline/plaid/search.sh lotte 8bit/T2-W48 PLAN     # print the command only
```

`CONFIG` is `<4bit|8bit>/T<threads>-W<workers>`: the index, then `<workers>` processes forked from one loaded copy,
`<threads>` torch threads each. `PLAN` has one setting per line, `ID NCELLS CENTROID_SCORE_THRESHOLD NDOCS` (blank
lines and `#` lines skipped), for example `c8t0.3n8192 8 0.3 8192`. The script runs every evaluation query of the
corpus (`NQ=N`: the first N), one pass per setting, k = 100:

```bash
$ROOT/envs/plaid/bin/python py/plaid_mvr.py search $DATA/<d>/plaid/<bits> QUERIES --plan PLAN --first 0 \
    --queries NQ --passes 1 --workers W --threads T --share --out-prefix $ROOT/tmp/plaid-<d>-<bits>
```

Score the output against the exact ground truth (qps, latency, Recall@10 and @100 per setting):

```bash
python3 script/py/summarize.py $DATA/<d>/raw/gt.tsv OUT.out     # HotpotQA: raw/test/gt.tsv
```

The settings and configurations of each table cell are in `script/plans/`.
