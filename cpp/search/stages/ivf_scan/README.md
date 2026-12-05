# search/stages/ivf_scan

Token-level filtering, first half: the leaf-owned scan. Workers take whole leaves, score each leaf's one-bit
codes against every query token routed to it (`kernels/scan`), and append the kept (document, score) entries to the
reduction's bins. `scan_plan.hpp` groups routing's visits by leaf so each leaf is read once per query.
