# MARS documentation

The pages in reading order. The first four are for anyone who wants to use MARS; the rest are reference and
background.

1. [Getting started](getting-started.md): the requirements, building MARS, and a first index from build to tuned
   search.
2. [Concepts](concepts.md): multi-vector retrieval and MaxSim, MARS's three stages and tiers, and the placements.
3. [Building an index](building.md): `mars_build`, its configuration, time and memory, and striping over drives.
4. [Searching](searching.md): `mars_search`'s options, measuring throughput and latency, and the output.
5. [Tuning](tuning.md): choosing a placement for a memory budget, and `mars_tune` for recall targets.
6. [Command reference](cli.md): every option of the four programs on one page.
7. [Input data](data.md): the embedding, document-length, query and ground-truth files.
8. [File formats](formats.md): the index bundle, the tuning file, plans and the search output.
9. [Architecture](architecture.md): the code's modules, a query's path through them, kernels and I/O, for
   contributors.
10. [Design notes](design.md): the measurements behind the defaults.
11. [FAQ and troubleshooting](faq.md).
