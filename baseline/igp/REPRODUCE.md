# Reproducing the IGP baseline

Three scripts, run from the repository root. `script/config.sh` sets `ROOT` (inputs, indexes, environments, builds),
`STORE` (the data store) and `NCPU`. [README.md](README.md) describes the patches, the index and the search.

## 1. Setup

```bash
baseline/igp/setup.sh
```

Fetches upstream at `68735eb` into `baseline/igp/upstream/` and applies `patches/01-integration.diff`,
`02-search-state.diff`, `03-probe-m.diff`; unpacks the measured search environment (`$STORE/envs/igp.tar.gz`, checked
against its SHA-256) into `$ROOT/envs/igp`; builds upstream's IGP module (`-DUSE_CUDA=OFF`, `-march=native`) into
`$ROOT/build/igp`. Run it on the machine that runs the searches. `index.sh` needs the patched upstream code too.

## 2. Index

```bash
baseline/igp/index.sh lotte                 # from scratch; likewise hotpot, msmarco
```
```bash
baseline/igp/index.sh lotte --download      # the paper's index from $STORE/lotte/igp/
```

Either writes `$DATA/<d>/igp/IGP-n_centroid_<C>-n_bit_8`, the directory `search.sh` reads, and does nothing if
it exists. `--download` also fetches the corpus's queries, ground truth, document lengths and float16 token
embeddings: the store keeps the index without `residual_code_l.npy` (94-96% of it), and `py/restore_igp.py` (numpy only)
recomputes it from the embeddings and the index's small files. It first rebuilds the residual cutoffs from upstream's
fixed-seed k-means sample and stops unless they reproduce the stored `weight_l.npy`; the restored file must then match
the SHA-256 in the index's `MANIFEST.txt`. With 32 workers this took 3-9 min per index, peak RSS 25-37 GiB
(`IGP_RESTORE_WORKERS`, default `min(NCPU, 32)`). With `--bits 4`, either
writes the four-bit index `IGP-n_centroid_<C>-n_bit_4` instead (`py/build_index.py --n-bit 4`, step 3's first build
for MS MARCO), which `search.sh DATASET 4bit/T<threads>` reads; only Figure 4 uses it.

**From scratch** needs one NVIDIA GPU with a CUDA 12 driver (`CUDA_VISIBLE_DEVICES` names it, default 0; torch and faiss
must see exactly one), conda, mamba or micromamba (`CONDA=...`; without one, micromamba 2.0.5 is downloaded into
`$ROOT/build`), and disk for the float32 embeddings and the index (table below). `index.sh`:

1. `fetch_raw <d> fp32`: queries, ground truth, `doclens.bin`, the float16 embeddings, and from them the float32
   `emb.bin`, checked against the original's SHA-256.
2. On first use, creates the build environment `$ROOT/envs/igp-build` (log: `$ROOT/envs/igp-build.log`):

   ```bash
   conda create -y -p $ROOT/envs/igp-build --override-channels -c conda-forge python=3.11.15 cxx-compiler=1.11.0 \
       gxx=14.3.0 cmake=4.3.4 ninja=1.13.2 make=4.4.1 pybind11=3.0.3 spdlog=1.17.0 tbb=2023.0.0 \
       tbb-devel=2023.0.0 openblas=0.3.33 eigen=5.0.1 zlib=1.3.2 numpy=2.4.6 pandas=3.0.3 scipy=1.17.1 \
       tqdm=4.68.3 pip
   $ROOT/envs/igp-build/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.6.0
   $ROOT/envs/igp-build/bin/python -m pip install faiss-gpu-cu12==1.14.1.post1
   ```

   and builds the IGP module in it (`setup.sh`'s cmake commands, `-DUSE_CUDA=OFF`) into `$ROOT/build/igp-build`.
3. Runs the build with `OMP_NUM_THREADS=32 IGP_DATA_MODE=binary IGP_BINARY_MAX_TOKENS_PER_CHUNK=262144`, as the
   paper's builds ran, in `W=$DATA/<d>/igp/work`, where `W/in/<d>/raw/{data.bin,doclens.bin}` link to the raw
   files (`python` = `$ROOT/envs/igp-build/bin/python`, `M=$ROOT/build/igp-build`, paths relative to `baseline/igp`).
   LoTTE and HotpotQA:

   ```bash
   python py/build_index.py --dataset lotte --n-bit 8 --data-root W/in --local-data-root W --module-dir M
   ```

   MS MARCO (four-bit index, then its eight-bit residuals; README.md, Index):

   ```bash
   python py/build_index.py --dataset msmarco --n-bit 4 --data-root W/in --local-data-root W --module-dir M
   SQ="--dataset msmarco --src W/Index/msmarco/IGP-n_centroid_390887-n_bit_4 --work W/sq"
   SQ="$SQ --data-root W/in --upstream upstream"
   python py/build_sq_from_vq.py codes $SQ --check-chunks 5
   python py/build_sq_from_vq.py sq $SQ --out W/sq8 --n-bit 8 --workers 40 --module-dir M
   ```

   `index.sh` logs the `codes` check (the paper's: no mismatch). `sq` uses min(`NCPU`, 40) processes; the result does
   not depend on their number.
4. Moves the index into place and deletes `W` (for MS MARCO with the four-bit index). Logs stay in
   `$DATA/<d>/igp/` (`build-n_bit_8.log`, or `build-n_bit_4.log`, `codes.log`, `sq.log`). An interrupted run
   resumes: a finished four-bit index and `codes` step are kept.

**The paper's builds** ran these steps with the same parameters (their environments: README.md, Index), on one V100
16 GB with 32 cores of two Xeon Gold 6140 and a 120 GB memory limit unless noted. Peak RSS is from `time -v` and
counts memory-mapped embedding pages; GPU memory was sampled every 10 s.

| Corpus | Tokens | C | `emb.bin` | Build | Wall clock | Peak RSS | GPU memory | Index |
|---|---|---|---|---|---|---|---|---|
| LoTTE | 266,205,513 | 261,052 | 136.3 GB | `--n-bit 8` | 2 h 40 min | 119 GiB | 5.3 GB | 35.3 GB |
| HotpotQA | 283,106,718 | 269,212 | 145.0 GB | `--n-bit 8` | 2 h 27 min | 158 GiB | 4.5 GB | 37.5 GB |
| MS MARCO | 596,847,412 | 390,887 | 305.6 GB | `--n-bit 4` | 4 h 23 min | 119 GiB | 5.8 GB | 40.8 GB (deleted) |
| | | | | `codes` (one A100 80 GB) | 8.5 min | 30 GiB | not measured | |
| | | | | `sq` (40 cores, AMD EPYC 9654) | 19 min | 31 GiB | - | 79.0 GB |

The build is mostly single-threaded (1.1 cores busy on average). On the paper's i7i machine: not measured.

**Checking a rebuild.** The files of the paper's indexes (bytes, SHA-256):

| Corpus | File | Bytes | SHA-256 |
|---|---|---|---|
| LoTTE | `centroid_l.npy` | 133,658,752 | `4baccff7484b16969ccc035dc07043b6256d70aa512677013729440331a77129` |
| | `vq_code_l.npy` | 1,064,822,180 | `4294fb031008e5a4089966555b563551da5aa5d03f4a953af4684a546b22be72` |
| | `weight_l.npy` | 1,152 | `a977b9d1da3c941312885b76e4a84214e680765a3a4e4ce72cf2168037bef1be` |
| | `residual_code_l.npy` | 34,074,305,792 | `2b73707e74ee7fc261d1df253cb84295027b13e422531560815d577bc7a66c21` |
| | `constructor_insert_item.json` | 11,171,368 | `ac9267b8e8dcf82a1bd284f8f3e4f6647a6d5f8c8138b992bfea861a8557d97e` |
| HotpotQA | `centroid_l.npy` | 137,836,672 | `fc7af6354a35e2acec6727026725da147a6f15ee2140466d60ee877c1d89986f` |
| | `vq_code_l.npy` | 1,132,427,000 | `069ef00839bf4c37733228509b892a031cc435f92d809b99de68eda51c5e10a4` |
| | `weight_l.npy` | 1,152 | `9c3318764822851638ab2f58df56275099fee824c2b3b234a820ec5e9bfeb300` |
| | `residual_code_l.npy` | 36,237,660,032 | `75ef517ff5313c15f720f378a53ff6fe13fa510816f9eb9531fc345d163a1016` |
| | `constructor_insert_item.json` | 21,488,243 | `51cca69b3ff034cd089698741bb4ef9d7aeec82c3b92653d2ce9ac613ffc8550` |
| MS MARCO | `centroid_l.npy` | 200,134,272 | `2f957e29ac6bd43aead87a56c67f553f332dfea834b732c5a51bdbd54479acc8` |
| | `vq_code_l.npy` | 2,387,389,776 | `ee4077e224868cda91fdbbc5ef47cd7af1e508c3229cb64e13872ce4b4f446c2` |
| | `weight_l.npy` | 1,152 | `752358a6ec542bfd2739e39195f1c5f80a54ef3f9ffcfa8c7fab52296f589bf1` |
| | `residual_code_l.npy` | 76,396,468,864 | `fc4254a631a1ed6a91d33bc1a13bacae1ebeb7918b8bd7536c369ddd08f75c95` |
| | `constructor_insert_item.json` | 36,603,800 | `5b759408ffac91d2b044b202ce817ad1bc4dab7e2a19817c555eac8260a83320` |

```bash
(cd $DATA/lotte/igp/IGP-n_centroid_261052-n_bit_8 && sha256sum *.npy *.json)
```

Builds on V100s reproduced `centroid_l.npy` and `vq_code_l.npy` exactly (README.md, Index). The k-means runs on the
GPU with faiss, so another GPU type may give other centroids; that was not checked.

## 3. Search

```bash
printf 'p32k4000 32 4000\n' > plan.txt      # NAME NPROBE PROBE_TOPK, one setting per line
baseline/igp/search.sh lotte 8bit/T48 plan.txt > igp.out
python3 script/py/summarize.py $DATA/lotte/raw/gt.tsv igp.out   # qps, p50, p95, R@10, R@100 per setting
```

`CONFIG` is `8bit/T<threads>`: the paper's runs use `8bit/T48` on all three corpora, with the settings in
`script/plans/table4.tsv` (`script/run.sh table4` runs them). The evaluation queries are all of `raw/queries.bin`
(HotpotQA: `raw/test/queries.bin`, scored against `raw/test/gt.tsv`); `NQ=N` runs the first N. `DRY_RUN=1` prints
the command instead:

```
env IGP_PROBE_M=64 $ROOT/envs/igp/bin/python baseline/igp/py/igp_mvr.py search \
    $DATA/lotte/igp/IGP-n_centroid_261052-n_bit_8 \
    $DATA/lotte/raw/doclens.bin $DATA/lotte/raw/queries.bin \
    --plan plan.txt --first 0 --queries 2931 --passes 1 --threads 48 --module-dir $ROOT/build/igp
```

The process reads the index into memory, builds `<threads>` HNSW graphs over the centroids in an untimed call
(`[LOAD]` reports both times), then runs each setting once over all queries (README.md, Search). Peak memory of the
paper's runs at 48 threads: LoTTE 117 GiB, HotpotQA 123 GiB (309 GiB at its 0.98 setting), MS MARCO 175 GiB
(`gib` in `script/reference/table4.tsv`).
