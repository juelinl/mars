# Input data

MARS indexes a corpus of multi-vector (ColBERT-style late-interaction) token embeddings and searches it with query
embeddings. Encode documents and queries with the same model (the paper: the ColBERTv2 checkpoint, 128 dimensions,
unit-normalized rows, 32 tokens per query). MARS takes 16, 32 or 64 tokens per query, and builds with its defaults up to
128 dimensions (more with a given document order). All binary files are little endian.

| File | Layout |
|---|---|
| `emb.bin` | `int32 N`, `int32 D`, then `N x D` float32: every token of every document, documents in id order |
| `emb.f16.bin` | the same header, then `N x D` float16; MARS widens each value to float32 |
| `emb.npy` | an `N x D` float32 or float16 `.npy` array in place of either (no `int32 N` header, so it also holds more than 2^31 tokens) |
| `doclens.bin` | `int32 M`, then `M` int32 document lengths in tokens (summing to `N`); document `i` owns the next `doclens[i]` rows |
| `queries.bin` | `int32 Q`, `int32 L`, `int32 D`, then `Q x L x D` float32; L must be 16, 32 or 64 tokens per query (ColBERTv2: 32), and D must be the corpus's dimension (ColBERTv2: 128) |
| `gt.tsv` | ground truth for `tools/summarize.py`: `query  document  rank` per line, each query's exact MaxSim top 100 |

Document ids are positions in `doclens.bin` (0 to M - 1), and query ids positions in `queries.bin`. The three
embedding files give the same index when they hold the same values.

**Ground truth.** Recall in `tools/summarize.py` is measured against the exact float32 MaxSim top 100 of each query
over the whole corpus (the sum over query tokens of each token's best inner product with the document's tokens).

**Sizes, for orientation.** The paper's corpora, with the size of their float16 embeddings:

| | tokens | documents | `emb.f16.bin` |
|---|---|---|---|
| LoTTE (pooled) | 266 M | 2.43 M | 68 GB |
| HotpotQA | 283 M | 5.23 M | 72 GB |
| MS MARCO passages | 597 M | 8.84 M | 153 GB |
| Wikipedia (DPR split) | 2.56 B | 21.0 M | 654 GB |
| MS MARCO v2 passages | 7.93 B | 138 M | 2.03 TB |

The paper's Table 8 gives the size of each corpus's MARS index: 49, 54 and 110 GiB for LoTTE, HotpotQA and MS MARCO,
444 GiB for Wikipedia and 1.4 TiB for MS MARCO v2, which is 186 to 205 bytes per token. The two residual planes take
about three quarters of each index, the IVF and flat tiers 21 to 25%, and the router less than 0.3%.
