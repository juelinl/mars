# note/

- [`cli.md`](cli.md): using MARS from the command line: the programs, their inputs (embeddings, queries, bundles,
  plans), building an index, searching in each placement, the tuning knobs, and the output.
- [`design.md`](design.md): how MARS's search is organized in the code (the stages, what each reads and does, where
  it lives), and the measurements behind defaults the paper does not spell out: routing probes, integer selection
  scores, the missing-token fill level, kernels, the adaptive shortlist's calibration, progressive reranking, reading
  from SSD, construction, and the worker pool.
- [`formats.md`](formats.md): the index bundle (manifest, tiers, layouts, striped files, residual and IVF headers),
  the build configuration and placement orders, plan files, `mars_search`'s output and its summaries, and the
  error-model dumps of Figure 7.

The corpora's raw formats are in [`dataset/README.md`](../dataset/README.md); how each experiment runs, in
[`script/README.md`](../script/README.md); what each experiment's settings are, in
[`script/plans/README.md`](../script/plans/README.md); what the paper measured, in
[`script/reference/README.md`](../script/reference/README.md).
