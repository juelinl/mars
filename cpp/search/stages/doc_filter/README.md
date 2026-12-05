# search/stages/doc_filter

Document-level filtering: scores every candidate from its flat one-bit record (`flat_store.hpp`, the flat tier in DRAM
or on SSD) and selects the shortlist for reranking, the adaptive shortlist by default (`adaptive_shortlist.hpp`,
confidence C_shortlist, error scale gamma).
