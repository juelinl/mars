# Reproducing WARP (WARP-XTR, Table 5)

Three scripts, run from the repository root in this order. `script/run.sh prepare --system warp [--download]` runs the
first two for every corpus, and the experiments call the third. Paths and machine settings (`ROOT`, `DATA`, `STORE`,
`NCPU`) come from `script/config.sh`; `<d>` is `lotte`, `hotpot` or `msmarco`. What WARP is, why it runs on XTR and
what the adapter changes: [README.md](README.md).

## 1. `setup.sh`: search environment and native code

```bash
baseline/warp/setup.sh
```

- Unpacks the measured conda environment `warp` (`$STORE/envs/warp.tar.gz`, conda-pack, checked against its SHA-256)
  into `$ROOT/envs/warp`.
- Compiles WARP's C++ search extensions (those of `IndexScorerWARP` and `ParallelIndexScorerWARP`:
  centroid selection, centroid decompression, candidate merging) with upstream's flags (`-O3 -march=native -fopenmp
  ...`) for this CPU into `$ROOT/build/torch_ext_warp`, with the host `c++` and the environment's `ninja`; log in
  `$ROOT/build/torch_ext_warp.log`. Torch caches extensions by name only: never copy that directory from another
  machine, and build it before any multi-worker search (the workers would otherwise compile it concurrently).

## 2. `index.sh`: XTR inputs and the index

```bash
baseline/warp/index.sh lotte --download                                 # the paper's index from the store
XTR_COLLECTION=collection.tsv CUDA_VISIBLE_DEVICES=0 baseline/warp/index.sh lotte   # from scratch: one NVIDIA GPU
```

Both modes first fetch the corpus's small raw files (`fetch_raw DATASET queries`: the labels `raw/qrels.tsv`, HotpotQA
`raw/test/qrels.tsv`, which Table 5 scores WARP against) and the XTR evaluation inputs:

| Store path | Local path | What |
|---|---|---|
| `$STORE/<d>-xtr/raw/queries.bin` (HotpotQA: `raw/test/queries.bin`) | `$DATA/<d>/xtr/queries.bin` | XTR query embeddings, int32 Q, 32, 128, then float32 (LoTTE 2,931, HotpotQA 7,405, MS MARCO 6,980 queries) |
| `$STORE/<d>-xtr/raw/gt.tsv` (HotpotQA: `raw/test/gt.tsv`) | `$DATA/<d>/xtr/gt.tsv` | exact float32 MaxSim top-100 over the XTR embeddings: `query document rank score` |
| `$STORE/<d>-xtr/warp/4bit/` (`--download` only) | `$DATA/<d>/warp/xtr-4bit/` | the paper's index: the files search uses (README), 67.6 / 54.1 / 100.6 GB |

Both write `$DATA/<d>/warp/xtr-4bit`, which `search.sh` reads; an index whose `warp_mvr.json` exists (written last)
is kept. The store's `<d>-xtr/raw/` also holds the query texts and label sources (`qrels/`; HotpotQA
`test/queries-test.tsv`, `test/queries-test.qids`, `test/qrels-test.tsv`), but not the XTR token embeddings
(262-390 GB each), which a from-scratch build makes.

### From scratch

One machine with one NVIDIA GPU (`CUDA_VISIBLE_DEVICES`, default 0), conda, mamba or micromamba (`CONDA=...`, else
micromamba 2.0.5 is downloaded), and for the corpus: the text collection, disk for twice the float32 XTR embeddings
while the shards are merged and then for the embeddings plus the index (0.4-0.8 TB; table below), and memory for the
indexer (below). `index.sh` runs:

```bash
X=$DATA/<d>/xtr
# 1. XTR embeddings (environment $ROOT/envs/xtr), unless $X/emb.bin exists; HotpotQA adds --no-id-check
for i in 0 1 2 3 4 5 6 7; do
  python py/xtr_encode.py docs $XTR_COLLECTION $X/shards/part --shard $i --shards 8    # log $X/shards/encode.$i.log
done
python py/xtr_encode.py merge $X $X/shards/part 8                                       # -> $X/emb.bin, $X/doclens.bin
python py/xtr_encode.py check $XTR_COLLECTION $X --docs 64                              # 68 documents WARP's way
# 2. WARP's index (environment $ROOT/envs/warp-gpu, PYTHONPATH=upstream, TORCH_EXTENSIONS_DIR=$ROOT/build/torch_ext_warp_gpu)
python py/warp_mvr.py index $X/emb.bin $X/doclens.bin $DATA/<d>/warp xtr-4bit --nbits 4   # log $DATA/<d>/warp/xtr-4bit.log
```

A rerun skips finished shards; the shards are deleted after the check passes.

- **Collections** (`XTR_COLLECTION`), one `id<TAB>text` line per document in document order (line i = document i),
  the files the ColBERTv2 embeddings were encoded from: LoTTE `pooled/dev/collection.tsv` of
  https://huggingface.co/datasets/colbertv2/lotte_passages (2,428,854 lines); HotpotQA the BEIR corpus as
  `corpus.tsv` (5,233,329 lines; its id column is not the line number, hence `--no-id-check`; its documents are in
  line order, as checked against the ColBERTv2 embeddings); MS MARCO the v1 passage `collection.tsv` (8,841,823
  lines). The check's last line must read `token counts equal, min cosine 1.000000` (it fails below 0.9999).
- **Indexer**: upstream's defaults with checkpoint `google/xtr-base-en`, `doc_maxlen` 512, `query_maxlen` 32,
  `nbits` 4: 262,144 centroids (2^floor(log2(16 sqrt(N)))), spherical faiss k-means on the GPU (4 iterations) over a
  document sample, float32 sample and residuals, then `convert_index` with the lean repacking (README). With a GPU
  visible, upstream compiles CUDA extensions: it needs a CUDA 11.x toolkit (`CUDA_HOME`, or `nvcc` on `PATH`) and a
  host compiler nvcc accepts (`CC`, `CXX`). The paper's builds used CUDA 11.8 with gcc 9.4 (the environment's
  conda `gxx` did not link there); `index.sh` adds the environment's `include/` to `CPATH` (Python.h includes
  `crypt.h`, missing on Ubuntu 24.04). If the conversion stops after saving `residuals.compacted.pt`,
  `python py/warp_mvr.py repack $DATA/<d>/warp/xtr-4bit` finishes it (then write `warp_mvr.json` as `index` does).

Measured for the paper's indexes, on a GPU cluster: encoding on NVIDIA L40S GPUs, 8 shards per corpus as
separate one-GPU jobs; the index on one L40S with 16 cores and a 240 GB memory limit (peak RSS from `time -v`, which counts the
pages of the memory-mapped embeddings):

| | LoTTE | HotpotQA | MS MARCO |
|---|---|---|---|
| documents / XTR tokens | 2,428,854 / 511,312,126 | 5,233,329 / 409,022,059 | 8,841,823 / 760,812,649 |
| `emb.bin` | 261.8 GB | 209.4 GB | 389.5 GB |
| encoding, per shard (shards 0 and 7) | 13-16 min | 9-12 min | 17-18 min |
| index: wall time | 1 h 19 min to the repacking (*) | 1 h 07 min | 1 h 50 min |
| index: peak RSS | 238 GiB (*) | 198 GiB | 296 GiB |
| index directory / read by search | 96 / 67.6 GB | 78 / 54.1 GB | 143 / 100.6 GB |

(*) LoTTE's build ran upstream's repacking, which was killed at the memory limit; `warp_mvr.py repack` finished it
(peak 34 GB), and `index` has repacked that way since (HotpotQA, MS MARCO: 80 s and 139 s). Other GPUs and CPUs:
not measured. GPU k-means is not bit-reproducible, so a rebuilt index differs from the paper's file by file: compare
recall and relevance at the paper's settings, not checksums.

### The XTR queries and ground truth

The stored `queries.bin` and `gt.tsv` were made after the embeddings, on one L40S:

```bash
python py/xtr_encode.py queries QUESTIONS.tsv $DATA/<d>/xtr/queries.bin                       # environment xtr
python py/exact_maxsim.py $X/emb.bin $X/doclens.bin $X/queries.bin /dev/null $X/gt --queries Q --k 100   # environment xtr-gt
cut -f1-4 $X/gt.exact.tsv > $X/gt.tsv
```

- `QUESTIONS.tsv`: `qid<TAB>text`, one line per query in the order of the corpus's `raw/queries.bin` (the ColBERTv2
  queries, so query indexes and labels line up): LoTTE pooled dev `questions.search.tsv` (the order of
  `qas.search.jsonl`), HotpotQA the BEIR test queries (`raw/test/queries-test.tsv` in the store), MS MARCO
  `queries.dev.small.tsv` (`raw/qrels/queries.dev.small.orig.tsv`). The encoding job did not record its input file
  names: these are the files in the required order, and the query counts match (2,931 / 7,405 / 6,980).
- `exact_maxsim.py` scores every document in float32 on the GPU (cuBLAS, TF32 off; LoTTE took 676 s). Environment
  `xtr-gt`: `conda create -c conda-forge python=3.12 numpy pip`, then `pip install "cupy-cuda12x[ctk]==14.2.0"`
  (numpy 2.5.3; `[ctk]` brings the CUDA headers cupy compiles its kernels with).

## 3. `search.sh`: one search process

```bash
printf 'n32-t100k-b256\n' > plan                    # NAME, or NAME NPROBE T_PRIME BOUND: Table 5's LoTTE setting
DRY_RUN=1 baseline/warp/search.sh lotte W96-T1 plan   # print the command
baseline/warp/search.sh lotte W96-T1 plan > out
python3 script/py/relevance.py score $DATA/lotte/raw/qrels.tsv out   # Success@5 (LoTTE), nDCG@10, MRR@10 per setting
python3 script/py/summarize.py $DATA/lotte/xtr/gt.tsv out            # qps, latency, recall against exact XTR MaxSim
```

`CONFIG` is `W<workers>-T<threads>`: Table 5 uses `W96-T1` (96 one-thread workers forked from one loaded index);
The paper also ran `W48-T1`, `W8-T8` and `W4-T16` on ColBERTv2. `PLAN` has one setting per line, `NAME NPROBE T_PRIME
BOUND` or the name alone in the form `n<NPROBE>-t<T_PRIME>-b<BOUND>` (`t100k` = 100,000, `tdef` = 0, upstream's
default `t'`): `nprobe` centroids per query token, `t'` embeddings for the missing-similarity estimate, and the bound
on the centroids sorted per token, which must reach `t'` embeddings. The command, with every evaluation query
(`NQ=N`: the first N), one pass, k = 100:

```bash
env PATH=$ROOT/envs/warp/bin:$PATH PYTHONPATH=baseline/warp/upstream TORCH_EXTENSIONS_DIR=$ROOT/build/torch_ext_warp \
    CUDA_VISIBLE_DEVICES= $ROOT/envs/warp/bin/python baseline/warp/py/warp_mvr.py search $DATA/<d>/warp/xtr-4bit \
    $DATA/<d>/xtr/queries.bin --plan PLAN --first 0 --queries NQ --passes 1 --k 100 --workers W --threads T \
    --out-prefix $ROOT/tmp/warp-<d>-<config>
```

This is the command of the paper's runs (system `warp-xtr`) with the artifact's paths: the same
harness (as of the paper's runs; since then `index` writes to `INDEX_ROOT/NAME` and a plan row may be a
name alone, neither of which changes a search), the same environment, index files and query files. With one thread per worker
the index is loaded once (68 / 54 / 101 GB) and shared by the workers; with more threads each worker loads a copy.
There is no held-out XTR query set (`QSET` is refused).

## Environments

| Environment | Used by | Created as |
|---|---|---|
| `warp` (`$STORE/envs/warp.tar.gz`, unpacked by `setup.sh`) | search | a clone of PLAID's environment (`baseline/plaid/README.md`: upstream ColBERT's `conda_env_cpu.yml`, faiss-cpu 1.7.4 from conda-forge), then `pip install` of WARP's pip packages (`env/requirements-warp.txt`, upstream's `conda_env_cpu.yml` pip list): Python 3.8.20, conda-forge pytorch 1.13.1 (CPU), faiss 1.7.4, numpy 1.24.4, transformers 4.46.3, ninja 1.11.1.4 |
| `warp-gpu` (`index.sh`, `$ROOT/envs/warp-gpu`) | the indexer | `create -c pytorch -c nvidia -c conda-forge python=3.8 "pytorch=1.13.1=*cuda11.7*" pytorch-cuda=11.7 faiss-gpu=1.7.4 gxx=9.4.0 pip`, then `pip install --no-deps -r env/requirements-warp.txt` |
| `xtr` (`index.sh`, `$ROOT/envs/xtr`) | XTR encoding | `create -c conda-forge python=3.11 numpy=2.4.6 packaging pip`, then `pip install --no-deps --extra-index-url https://download.pytorch.org/whl/cu121 -r env/requirements-xtr.txt` (torch 2.4.1+cu121, transformers 4.46.3, sentencepiece 0.2.2) |
| `xtr-gt` (by hand) | the XTR ground truth | above |

The paper's `warp-gpu` was created with the same packages in two steps (create, then `install` of the CUDA 11.7
pytorch build); `index.sh` asks for that build at once. XTR encoding downloads `google/xtr-base-en` from Hugging Face
on first use (into `HF_HOME`). `warp_mvr.py` sets `HF_HUB_OFFLINE=1` and never loads the checkpoint, but upstream's
indexer receives its name; the paper's builds ran with the model in the Hugging Face cache, and a build without it
was not tried.

| Symptom | Cause, fix |
|---|---|
| a search worker fails to import the extensions, or workers hang compiling | `setup.sh` not run on this machine: run it (torch compiles the extensions once, by name) |
| `assert !(cumsum < t_prime && idx >= bound)` | a plan row whose bound does not reach `t'` embeddings: raise the bound |
| per-setting qps far below the workers' busy time | an older harness without the start barrier; this one has it |
| index build stops in nvcc or `crypt.h` | CUDA 11.x toolkit and a gcc nvcc accepts (`CUDA_HOME`, `CC`, `CXX`), see *From scratch* |
