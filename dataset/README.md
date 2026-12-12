# dataset/: corpora and indexes

The corpora's token embeddings and every system's index live here, one folder per corpus. Nothing in it is tracked by
git except this file. `script/run.sh prepare` fills it: each system's `index.sh` fetches the corpus from the data store
(`script/s3.conf`, a public bucket on the Open Storage Network) and builds its index from scratch, or with `--download`
fetches the index the paper measured. To keep the data elsewhere, set `DATA` (default: this folder).

```
dataset/<corpus>/                     lotte, hotpot, msmarco
  raw/queries.bin, gt.tsv             evaluation queries and their exact float32 MaxSim top-100
                                      (HotpotQA: raw/test/, the BEIR test split; raw/ holds its training queries)
  raw/heldout/, raw/heldout2/         two held-out query sets (queries.bin, gt.tsv), disjoint from the evaluation
                                      queries and from each other (Tables 7 and 8)
  raw/qrels.tsv                       human relevance labels of the evaluation queries, `query document relevance`
                                      (HotpotQA: raw/test/qrels.tsv; script/py/relevance.py says how each was made)
  raw/doclens.bin                     document lengths in tokens
  raw/emb.f16.bin (+ .json)           the token embeddings as stored: a lossless float16 copy, with SHA-256 checksums
  raw/emb.bin                         the float32 original, rebuilt from it when LEMUR or GEM needs it
  mars/final, mars/planes             MARS's index and its high- and low-plane variant: manifests, the placement orders
                                      (final/orders/, which the variants reuse) and links; the tiers' files are
                                      striped over the drives in DRIVES (script/config.sh), or with DRIVES empty are
                                      plain files here. Two builds from scratch share the partition but can order
                                      documents differently (the kNN graph that places them is built in parallel)
  mars/backup/                        with --download: the paper's partition and orders, which rebuild its index
                                      exactly, and its manifest (the checksums the rebuilt files must have)
  mars/fastscan                       mars/index.sh --variant fastscan (Figure 5): the index with
                                      RaBitQ-Library's FastScan layout for the flat records
  mars/docorder                       mars/index.sh --variant docorder (Table 6): the index without similarity
                                      placement, documents and IVF leaves in document-ID order
  mars/docorder-fastscan              mars/index.sh --variant docorder-fastscan (Table 4's Chimera-CPU rows, Table 6,
                                      Figure 1a): both, Chimera-CPU's index
  mars/final-d<N>, mars/planes-d<N>   mars/index.sh --drives N (Figure 6, Figure 8's drive panel): the final index and its planes striped
                                      over the first N drives only (N = 1: unstriped, on the first drive)
  plaid/4bit, plaid/8bit              PLAID's indexes
  emvb/shared, emvb/pq128             EMVB's index (PLAID's partition, product-quantized residuals, m = 128)
  igp/IGP-n_centroid_<C>-n_bit_8      IGP's index
  igp/IGP-n_centroid_<C>-n_bit_4      IGP's four-bit index (index.sh --bits 4), for Figure 4 only
  lemur/cq-glass-r64-l800             LEMUR's model, document proxies and Glass graph, with its training set
  gem/k262144-c<C>-r<R>-m24-efc80     GEM's codebooks, cluster memberships and graph
  xtr/queries.bin, gt.tsv             WARP's evaluation queries encoded with XTR, and their exact MaxSim top-100 over
                                      the corpus's XTR embeddings (HotpotQA: the BEIR test split)
  warp/xtr-4bit                       WARP's index over the corpus's XTR embeddings (Table 5's WARP-XTR column)
```

## The larger corpora (Figure 9)

`wiki` (Wikipedia: PLAID's 21.0 M-passage DPR split, 2.56 B tokens, 8,757 Natural Questions dev queries) and `msmarco2`
(MS MARCO v2 passages: 138 M passages, 7.93 B tokens, 8,184 dev and dev2 queries) are in the data store too, encoded
with the same ColBERTv2 checkpoint as the other corpora. Each `index.sh` downloads them into `dataset/<corpus>/raw/` as
for the other corpora; their embeddings take 0.6 and 1.9 TB in float16, so `DATA` needs that much free space:

```
raw/emb.npy          N x 128 float16 .npy array (beyond 2^31 tokens, so no int32 header), documents in id order
raw/emb.npy.json     the encoding: passage and token counts, document length statistics, checkpoint
raw/doclens.bin      int32 M, then M int32 document lengths
raw/queries.bin      the evaluation queries (format below)
raw/gt.tsv           each query's exact float32 MaxSim top-100 over the whole corpus
```

Files already in `raw/` are not downloaded, so embeddings encoded locally in this layout are used instead.

Then `mars/index.sh` builds MARS's index with the partition of these corpora (`mars/build.json`, `datasets`: Wikipedia
4,096 coarse clusters and 2.1 M leaves from a 128 M-token sample; MS MARCO v2 8,192 and 8.4 M from 512 M; on the paper's
machine 1,714 and 6,972 s at 143 and 483 GiB peak, Table 8), and `baseline/plaid/index.sh` with `PLAID_BITS=8` PLAID's
eight-bit index (MS MARCO v2 also `PLAID_COALESCE=1`: the single-chunk copy it memory-maps). `script/sh/figure9.sh`
lists the commands. Sizes on the drives: MARS's index 444 GiB and 1.4 TiB (Table 8), its planes' residuals another 336
GiB and 1.1 TiB, Chimera-CPU's index variant about as much as MARS's index; PLAID's eight-bit index about 330 GiB and
990 GiB (twice on MS MARCO v2 with its single-chunk copy).

## Formats

All binary files are little endian.

| File | Layout |
|---|---|
| `emb.bin` | `int32 N`, `int32 D` (128), then `N x D` float32: every token of every document, documents in order |
| `emb.f16.bin` | the same header, then `N x D` float16 (each value exactly the float32 one); `.json` holds both files' SHA-256 |
| `emb.npy` | MARS also reads an `N x D` float32 or float16 `.npy` array in place of either (no `int32 N` header, so beyond 2^31 tokens); the three give the same index |
| `doclens.bin` | `int32 M`, then `M` int32 document lengths (summing to `N`) |
| `queries.bin` | `int32 Q`, `int32 L` (32), `int32 D` (128), then `Q x L x D` float32 |
| `gt.tsv` | `query  document  rank`, the exact float32 MaxSim top-100 of each query |

## Sizes per corpus (GB)

| | LoTTE | HotpotQA | MS MARCO |
|---|---|---|---|
| documents / tokens | 2.43 M / 266 M | 5.23 M / 283 M | 8.84 M / 597 M |
| `emb.f16.bin` / `emb.bin` | 68 / 136 | 72 / 145 | 153 / 306 |
| MARS index (on the drives) | 69 | 74 | 157 |
| MARS index variant, each (`fastscan`, `docorder`, `docorder-fastscan`; built when an experiment needs it) | 49 | ~52 | ~109 |
| PLAID 4-bit / 8-bit | 19 / 36 | 20 / 38 | 42 / 80 |
| EMVB (shared + pq128) | 38 | 40 | 85 |
| IGP (four-bit, Figure 4 only) | 35 (17) | 38 (18) | 79 (38) |
| LEMUR | 21 | 44 | 75 |
| GEM (it and LEMUR also read `emb.bin`) | 2 | 3 | 5 |
| WARP (its XTR index) | 68 | 54 | 101 |
| MARS drive-count copies (Figures 6 and 8; 1-5 drives, each final + planes) | 5 x 108 | 5 x 115 | 5 x 228 |

~: estimated from LoTTE's size by token count.
