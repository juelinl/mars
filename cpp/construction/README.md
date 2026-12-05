# construction

`mars_build`'s pipeline (`onepass_build.hpp`), from raw token embeddings to a placed, optionally striped index in one
process. The build is a sequence of stages (`build_stages.hpp`), each a function from the previous stage's artifact
to its own, with only `build_output.hpp` writing the bundle and `build_spill.hpp` holding the two spills the raw pass
streams to the drives. The stages: rotation and one-bit quantization, the hierarchical k-means partition into IVF leaves (`hkm.hpp`,
`hkm_pass.hpp`), the document kNN graph and the placement orders that put similar documents and co-probed leaves on
the same pages (`knn_graph.hpp`, `placement_order.hpp`), and the tier files. `build_config.hpp` holds the paper's
configuration, which a JSON file may override.

Depends on: core, exec, io, storage, kernels, search, trace, config.
