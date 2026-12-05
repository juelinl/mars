# search/stages/query_prep

Rotates a query's tokens like the index and builds, once per query, what the later stages read: the RaBitQ query
objects for routing and the IVF scan, the refinement tables for document-level filtering, and the integer query
layouts for reranking.
