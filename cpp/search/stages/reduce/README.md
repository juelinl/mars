# search/stages/reduce

Token-level filtering, second half: the per-document reduction. The scan's entries sit in (document range, query
token) bins (`bins.hpp`); each range is reduced into per-document sums of per-token maxima, with the missing-token
fill, and the best K_doc documents become the candidates.
