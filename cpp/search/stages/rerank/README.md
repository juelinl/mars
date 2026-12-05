# search/stages/rerank

Reranking: scores the shortlist from the residual tier and returns the top k. Progressive reranking
(`progressive.hpp`) reads every shortlisted document's high plane (4 bits) and the low plane only where the
covariance bound cannot decide its place (confidence C_low). `residual_store.hpp` and `residual_format.hpp` read and
write the residual files.
