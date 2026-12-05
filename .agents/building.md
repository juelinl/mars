# Building an index

`mars_build` turns a corpus's token embeddings into a MARS index: a directory holding the router, the three tiers and
a manifest that describes them. This page covers its inputs, what it does, the few parameters worth knowing, and how
to spread an index over several drives.

```
mars_build DATA DOCLENS OUT [--threads N] [--config FILE] [--shard-root DIR ...] [--print-config]
```

| Argument | Meaning |
|---|---|
| `DATA` | the token embeddings: `emb.f16.bin`, `emb.bin` or `emb.npy` ([Input data](data.md)) |
| `DOCLENS` | `doclens.bin`, each document's token count, documents in id order |
| `OUT` | the index directory to create; `mars_build` refuses to overwrite a directory that already holds an index |
| `--threads N` | build threads (default: all the CPUs the process may use) |
| `--config FILE` | a JSON object whose keys override the built-in configuration |
| `--shard-root DIR` | one per drive, given two or more times: stripe the tier files over these drives |
| `--print-config` | print the configuration the build would use for this corpus, and exit |

## What the build does

The build reads the embeddings once, in large O_DIRECT reads on parallel threads, and does everything else from what
it keeps in memory or spills to disk:

1. **Encode.** Each token is rotated with a fixed random rotation (seed 42) and encoded twice: as a one-bit code (the
   sign of each rotated dimension) for the IVF and flat tiers, and as an eight-bit code for reranking (the residual tier), split
   into its high and low four-bit planes.
2. **Partition.** A two-level k-means, trained on a sample of the tokens, splits the token space into coarse clusters
   (parents) and, within them, IVF leaves; every token is then assigned to its nearest leaf. The k-means uses the
   fastest kernel the CPU has: AMX bf16, else AVX-512 bf16, else fp32.
3. **Order.** A nearest-neighbour graph over the documents' one-bit codes (k = 16, by Chamfer similarity) is walked to
   produce the **similarity order** in which documents are stored, and the IVF leaves are ordered the same way, so
   that what one query reads lies close together on disk.
4. **Write.** The router, the IVF tier, the flat tier and the two residual planes are written in that order, each
   laid out so that no record touches more 4 KiB pages than its size needs, and the manifest records every file with
   its size and CRC32C hash.

`mars_build` prints one line per stage with its time and memory, for example `[mars_build] hkm_assign: 51.7 s, rss
1.29 GiB, peak 22.5 GiB` (from a build of the first 300,000 LoTTE documents on a small test server), and a final
line with the total. The manifest keeps the same record, together with the
command line and the full configuration, so an index always says how it was built.

The computed document order is not deterministic: the nearest-neighbour graph is built by threads that race, so two
builds from the same inputs can place documents differently and their files differ, although their search results
are the same in quality. To rebuild an index byte for byte, pass its own orders back to the build (below).

## Configuration

The build uses the configuration of the paper by default, and nothing needs setting for a typical corpus. The size of
the IVF partition follows the corpus:

| Key | Default | What it means |
|---|---|---|
| `partition.leaves` | the nearest power of two to tokens / 1,000, and at least one leaf per ~512 tokens up to 524,288 | IVF leaves. More leaves hold fewer tokens each, so a probe scans less, but a query needs more probes for the same recall |
| `partition.parents` | max(min(4,096, leaves / 128), leaves / 1,024) | coarse clusters; the router searches these first |
| `partition.sample` | 61 x leaves | tokens sampled to train the k-means |
| `partition.backend` | `auto` | the k-means kernel: `amx-bf16`, `avx512-bf16` or `fp32` |
| `doc_order`, `ivf_order` | computed | build at given placement orders (below) |
| `stripe_unit` | 524,288 | bytes per stripe unit over the shard roots |
| `threads` | all CPUs | as `--threads` |

The rule reproduces the paper's partitions: 524,288 leaves and 4,096 parents for LoTTE, HotpotQA and MS MARCO (266 to
597 million tokens), 2,097,152 leaves for Wikipedia (2.56 billion tokens) and 8,388,608 leaves with 8,192 parents for
MS MARCO v2 (7.93 billion tokens). `--print-config` shows the values a corpus gets before you commit to a build:

```bash
build/mars_build emb.f16.bin doclens.bin index --print-config
```

```json
{"data": "/data/corpus/emb.f16.bin",
 "doclens": "/data/corpus/doclens.bin",
 "rotation": {"seed": 42},
 "partition": {"sample": 4000000, "holdout": 100000, "parents": 512, "leaves": 65536, "coarse_points": 256,
               "coarse_iters": 20, "leaf_iters": 20, "probes": 8, "seed": 1, "backend": "fp32", "coarse_rescore": 8},
 "stripe_unit": 524288, "hash": true, "threads": 0}
```

To change anything, put the keys in a JSON file and pass it with `--config`; keys you leave out keep their defaults,
and unknown keys are an error. For example, `{"partition": {"leaves": 1048576}}` builds twice as many leaves as the
rule gives a corpus of half a billion tokens. `cpp/construction/build_config.hpp` documents every key.

**Rebuilding at given orders.** Every index stores the two orders it was laid out in, as `orders/doc.<name>.u32` and
`orders/ivf.<name>.u32`. A configuration with `"doc_order"` and `"ivf_order"` pointing at them (paths relative to the
configuration file are allowed) skips the graph and the walk and reproduces that index's files exactly, which is how
changes to the build are verified. Across machines this needs the same k-means kernel: `partition.backend` `auto` is
`amx-bf16` on a CPU with AMX and `fp32` elsewhere, and the two can give different files, so a rebuild on another kind
of CPU names the backend the index was built with. Identity orders lay an index out in document-id order instead, which is useful for
measuring what the similarity order is worth.

## Time and memory

The paper's Table 8 gives the build time and peak DRAM on its 48-core server with AMX, starting from precomputed
ColBERTv2 embeddings: 179, 197 and 380 seconds at a peak of 16, 19 and 36 GiB for LoTTE, HotpotQA and MS MARCO,
1,714 seconds (29 minutes) at 143 GiB for Wikipedia (2.56 billion tokens), and 6,972 seconds (just under two hours)
at 483 GiB for MS MARCO v2 (7.93 billion tokens). Peak DRAM stays about a third of the index size, because the build
streams the embeddings and keeps the intermediate residuals on SSD. On a CPU without AMX or AVX-512 bf16 the k-means
runs in fp32 and the build is slower. The output takes 186 to 205 bytes per token on these 128-dimensional corpora
(Table 8 divided by the token counts), about three quarters of it the residual planes.

## Striping over several drives

With two or more `--shard-root` options, one folder per drive, each tier file is striped over the drives in 512 KiB
units, and MARS reads all of them in parallel at search time. The tier files then live under
`DIR/<name of OUT>/...` on each drive, and the index directory holds a small text file `<tier file>.stripes` in place
of each tier file that lists its shards ([File formats](formats.md#index-bundle)). Each shard root should be on its own
file system on its own drive. Without shard roots, the tier files are plain files in the index directory, which is the
right choice for one drive or a RAID volume.

```bash
build/mars_build emb.f16.bin doclens.bin /data/index \
    --shard-root /mnt/nvme0/mars --shard-root /mnt/nvme1/mars --shard-root /mnt/nvme2/mars --shard-root /mnt/nvme3/mars
```

## Checking an index

`mars_bundle info INDEX` prints the index's shape, its files with their sizes and hashes, and the layout each tier
serves, and `mars_bundle verify INDEX` recomputes every file's CRC32C
and compares it with the manifest, reading striped files through their shards (`--require-hashes` also fails on files
without a recorded hash). Opening an index for search checks each file's existence, size and header, but not its
hash, so run `verify` after copying an index to another machine.
