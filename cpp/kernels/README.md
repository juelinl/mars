# kernels

Pure compute, no I/O or scheduling: one directory per operation, one file per instruction set
(`<op>_<isa>.{hpp,cpp}`; files needing AMX or AVX-512 VNNI are compiled with those flags only). `routing/`: the int8
router's leaf scores; `scan/` and `fastscan/`: the IVF scan's sign-code kernels; `reduce/`: the fused per-document
reduction; `refine/`: one-bit MaxSim for document-level filtering (FastScan tables, VNNI, AMX); `rerank/`: MaxSim on
the residuals (blocked AVX-512, VNNI, AMX); `gemm/` and `chamfer/`: nearest-centroid search and document Chamfer
scores for index construction. `registry.hpp` lists every implementation with its scalar reference (tests compare the
others against it), and `plan.hpp` resolves the serving kernels once per run against this CPU.

Depends on: core.
