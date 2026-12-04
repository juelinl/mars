# Reproducing LEMUR (`cq-glass-r64-l800`)

Three scripts, run in this order. `script/run.sh prepare --system lemur [--download]` runs the first two for every
corpus, and the experiments call the third. Paths and machine settings (`ROOT`, `STORE`, `NCPU`) come from
`script/config.sh`; `<d>` is `lotte`, `hotpot` or `msmarco`. What LEMUR trains, stores and searches:
[README.md](README.md).

## 1. `setup.sh`: environment and native code

```bash
baseline/lemur/setup.sh
```

- Unpacks the measured conda environment `lemur-glass` (`$STORE/envs/lemur-glass.tar.gz`, conda-pack, checked
  against its SHA-256) into `$ROOT/envs/lemur-glass`.
- Builds LEMUR's MaxSim extension from `upstream/` (upstream's flags `-O3 -march=native -fopenmp`) and pyglass
  `d2296ec` with `patches/pyglass-graph-load-int64.patch` (`-Ofast -march=native`, pybind11 < 3) for this CPU, with
  `/usr/bin/gcc` and `/usr/bin/g++`; build logs in `$ROOT/build/lemur/`. Needs git and access to GitHub.
- Ends with a Glass check on 20,000 random vectors: `lemur: glass recall@100 vs exact 0.971` on an AMD EPYC 9654.

The environment: Python 3.12.14, numpy 2.5.3, torch 2.14.0+cu126 (the CUDA 12.6 build, which `index.sh` trains with),
faiss-cpu 1.14.3, pybind11 2.13.6, scipy 1.18.1, tqdm 4.70.1, setuptools 84.0.0, and ColBERT's dependencies for
`py/colbert_encode.py` (transformers 4.46.3, ujson, bitarray, GitPython, python-dotenv, ninja). It was created with:

```bash
conda create -n lemur-glass -c conda-forge python=3.12 "numpy>=2.2.5" faiss-cpu pybind11 tqdm "setuptools>=68" wheel pip
conda activate lemur-glass
pip install "torch>=2.8.0"
pip install transformers==4.46.3 ujson bitarray GitPython python-dotenv ninja scipy
pip install "pybind11<3"
```

## 2. `index.sh`: the index

```bash
baseline/lemur/index.sh lotte                # from scratch: one NVIDIA GPU for training, then the CPU
baseline/lemur/index.sh lotte --download     # the paper's index from the store
```

Both first fetch the corpus's raw files and restore the float32 token embeddings `$DATA/<d>/raw/emb.bin`
(checked against the original's SHA-256): LEMUR trains on them and reranks with them. Both write
`$DATA/<d>/lemur/cq-glass-r64-l800`, which `search.sh` reads; an existing directory is kept (delete it to
rebuild).

### From scratch

Run `setup.sh` on the build machine first, with `NCPU` set to its hardware thread count. `index.sh` then runs, with
`R=$DATA/<d>/raw`, `L=$DATA/<d>/lemur` and the environment's Python:

```bash
# 1. the training set, a dataset input: $STORE/<d>/lemur/cq-glass-r64-l800/train-corpus-query.bin{,.ids,.json} -> $L/
# 2. the model and the document proxies, on the GPU (log: $L/train.log)
python py/lemur_mvr.py train $R/emb.bin $R/doclens.bin $L/cq-glass-r64-l800.build --device cuda --threads $NCPU \
    --learn-queries $L/train-corpus-query.bin --learn-first 0
# 3. the Glass graph, on the CPU (log: $L/glass.log)
python py/lemur_mvr.py ann $L/cq-glass-r64-l800.build --kind glass --R 64 --L 800 --quant SQ8U --threads $NCPU \
    --out glass-r64-l800
```

and renames `cq-glass-r64-l800.build` to `cq-glass-r64-l800` when both are done. A rerun skips a completed step.
Without a visible CUDA GPU it stops before training (`LEMUR_DEVICE=cpu` trains on the CPU instead; not measured).

| Parameter | Value | Source |
|---|---|---|
| training tokens | `train-corpus-query.bin`: all 4,000 encoded passages, 128,000 tokens (`--learn-first 0`) | LEMUR paper, Sec. 4.3 |
| n, tokens sampled for training | 100,000 | upstream `fit()` default = LEMUR paper |
| m', output documents | 8,192 sampled corpus documents | same |
| MLP | one hidden layer 128 -> 2048 (LayerNorm, GELU), so d' = 2048 | same |
| training | 100 epochs, Adam lr 3e-3, batch 512, gradient clip 0.5, MSE on standardized targets | same |
| n', tokens per least-squares proxy | 16,384 | same |
| seed | 0 | `lemur_mvr.py` |
| proxies computed in chunks of | 262,144 documents (the same result as one upstream call; README) | `lemur_mvr.py` |
| ANN | Glass HNSW, inner product, R = 64, L = 800, construction on SQ8U (8-bit uniform) codes | LEMUR paper's ANN setup |

Measured for the paper's indexes. Training: one NVIDIA A16 GPU (15,356 MiB), 16 CPU cores. Glass: 32 threads of an
AMD EPYC 9654. Other hardware: not measured.

| | LoTTE | HotpotQA | MS MARCO |
|---|---|---|---|
| documents / tokens | 2,428,854 / 266,205,513 | 5,233,329 / 283,106,718 | 8,841,823 / 596,847,412 |
| training: MLP / proxies (`meta.json`) | 372 / 1,267 s | 359 / 1,610 s | 373 / 3,342 s |
| training wall time | 27 min 27 s | 33 min 00 s | 1 h 02 min |
| training: host max RSS (counts the memory-mapped corpus) / GPU peak allocated | 147.6 / 9.6 GiB | 178.4 / 9.4 GiB | 233.3 / 9.5 GiB |
| `W.npy` | 19,897,172,096 B | 42,871,431,296 B | 72,432,214,144 B |
| Glass: graph build (`build_s`) / wall time | 1,004 s / 17 min | 2,096 s / 36 min | 3,724 s / 63 min |
| Glass: peak memory | 24.3 GiB | 54.3 GiB | 88.0 GiB |
| `glass-r64-l800.glass` | 641,612,148 B | 1,382,307,680 B | 2,335,386,008 B |

CUDA training is not bit-reproducible: on 6,000 documents, even the chunked and the one-call proxies differ by up to
5.6e-6 on CUDA (0 on the CPU). A rebuilt `W.npy` and graph therefore differ from the paper's files; compare recall at
the paper's settings, not checksums.

### `--download`

Fetches `$STORE/<d>/lemur/cq-glass-r64-l800/` (20.7 / 44.4 / 74.9 GB): the files above, the training set, and
`MANIFEST.txt` (size and SHA-256 of every file, how they were made). To check a copy:

```bash
cd $DATA/<d>/lemur/cq-glass-r64-l800 && awk 'NF == 3 && length($2) == 64 {print $2 "  " $3}' MANIFEST.txt | sha256sum -c
```

### The training set (`train-corpus-query.bin`)

The LEMUR paper trains on corpus passages encoded with the query encoder. `py/colbert_encode.py` made the stored file
of each corpus, on one NVIDIA A16 GPU in about 3 s:

```bash
PYTHONPATH=baseline/plaid/upstream $ROOT/envs/lemur-glass/bin/python baseline/lemur/py/colbert_encode.py \
    train-set COLLECTION train-corpus-query.bin --passages 4000 --seed 0
```

- It samples 4,000 line numbers of the text collection uniformly without replacement
  (`numpy.random.default_rng(0)`, sorted; written to `.ids` as int64), encodes each line's passage with the ColBERTv2
  query encoder (checkpoint `colbert-ir/colbertv2.0`, `queryFromText`, 32 tokens including `[MASK]` padding) and
  writes `train-corpus-query.bin` in the `queries.bin` format (int32 4000, 32, 128, then float32; 65,536,012 B) and
  `.json` (collection, seed, GPU, norms).
- ColBERT: `baseline/plaid/upstream` (stanford-futuredata/ColBERT `cc4f3dc`), the same source that encoded the
  corpora. It downloads the checkpoint from Hugging Face and compiles small C++ extensions on first use.
- COLLECTION, one line per document in document order (line i = document i):
  LoTTE `pooled/dev/collection.tsv` of https://huggingface.co/datasets/colbertv2/lotte_passages (2,428,854 lines);
  HotpotQA the BEIR corpus as `id<TAB>text` lines, without titles (5,233,329 lines); MS MARCO the v1 passage
  `collection.tsv` (8,841,823 lines).
- Id check: `colbert_encode.py check-docs COLLECTION emb.bin doclens.bin --ids 0,1,2,M/2,M-1 --random 8 --seed 1`
  re-encodes these documents with the document encoder; on all three corpora every token count equals `doclens.bin`
  and every token's cosine with `emb.bin` is at least 0.99999. `check-queries QUERIES.tsv queries.bin --n 16`
  (cosine >= 0.99998) checks that the encoder is the one that made the query files.

The sample (`.ids`) is determined by the seed and the collection's line count; regenerated vectors were not checked
to be bit-identical to the stored ones.

## 3. `search.sh`: one search process

```bash
printf 'k2500e2500 2500 2500\n' > plan       # NAME K' EF: the paper's LoTTE setting for Recall@100 0.90
DRY_RUN=1 baseline/lemur/search.sh lotte B256-T96 plan   # print the command
baseline/lemur/search.sh lotte B256-T96 plan > out
python3 script/py/summarize.py $DATA/lotte/raw/gt.tsv out   # qps and recall per setting
```

`CONFIG` is `B<batch>-T<threads>`, `W<workers>` or `F<threads>` (`search.sh`); every Table 4 setting with its configuration is in `script/plans/table4.tsv`. The
command it runs:

```bash
env PATH=$ROOT/envs/lemur-glass/bin:$PATH $ROOT/envs/lemur-glass/bin/python baseline/lemur/py/lemur_mvr.py search \
    $R/emb.bin $R/doclens.bin $DATA/<d>/lemur/cq-glass-r64-l800 QUERIES --plan PLAN --ann glass-r64-l800 --first 0 --queries NQ \
    --passes 1 --k 100 --threads <threads> --batch <batch> --workers 1 --resident \
    --out-prefix $ROOT/tmp/lemur-<d>-<config>
```

with `QUERIES` the evaluation queries (`raw/queries.bin`; HotpotQA `raw/test/queries.bin`, the BEIR test split) and
`NQ` all of them (the environment variable `NQ` takes the first N only). `--workers W --threads 1 --batch 1` instead runs W
single-thread workers forked from the loaded index, which wait at a start barrier so all of them begin timing together;
`--batch NQ` passes all queries in one call. The float32 token store is read into memory:
peak memory in Table 4 is 134 / 151 / 312 GiB, so the machine needs that much RAM.

| Symptom | Cause, fix |
|---|---|
| MS MARCO: R@10 = 0 at very high qps | pyglass without the patch loads the 2.3 GB graph as zeros: rerun `setup.sh` |
| pyglass does not compile | pybind11 3.x: `setup.sh` builds with `pybind11<3` |
| search fails to load | `W.npy` missing: the searcher is rebuilt from it at every load |
| per-query `ms` far above 1 / qps | every query's `ms` is its batch's wall time; throughput is the `[RUN]` line's qps |
| a plan row behaves oddly | rows need `NAME K' EF` with EF >= K' (without EF it is 0) |
