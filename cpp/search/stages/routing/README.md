# search/stages/routing

Finds each query token's n_probe IVF leaves with the int8 router: a coarse layer of fp32 centroids, then the
leaves of the nearest coarse clusters stored as int8 residuals (`ivf_router.hpp`; `ivf_router_builder.hpp` writes the
router tier at build time).
