# Learnings — owi-eval-diagnostic

## 2026-05-21 Wave 0 + T5 + H11 test

### H11 DEFINITIVELY RULED OUT (tested locally)
`pt.Experiment` correctly includes topics with no retrieved results (AP=0) in the mean.
Test: 3 topics in qrels, results only for 2 topics → MAP = 0.6667 (= 2/3), NOT 1.0 (= 2/2).
`ir_measures.iter_calc` returns AP=0 for topics with no results; PyTerrier's aggregator includes them.
**This was the highest-prior hypothesis. It is false.**

### OWI qrels are GRADED (not binary)
Grades: -2 spam, 0 irrelevant, 1 related, 2 highly relevant, 3 perfectly relevant.
`ir_measures.AP` uses `rel=1` by default → grades 1, 2, 3 all count as relevant.
~16 relevant per topic (graded ≥ 1), ~47 total judgments per topic.
Colleagues might use grade ≥ 2 (fewer relevant docs) → lower MAP. But unlikely to explain 10×.

### retrieve_bm25_shards() does NOT truncate to top-1000
`run_experiments_optimised.py:252-264` — the sharded BM25 retrieval returns ALL results from all 30 shards
(up to 30,000 per query). `_retrieve_shards_parallel()` (which does truncate) is defined but NEVER CALLED.
This is a real code anomaly but does NOT inflate MAP — relevant docs are in top-47 (pool depth) regardless.

### No published OWI BM25 baseline found
Hendriksen 2024, Granitzer 2024, Dinzinger 2023 — none provide BM25 MAP numbers for owi/dev.
`ir-datasets-owi` v0.1.2 uses a DIFFERENT collection (ows-curlie-2025, 63K subsampled docs).

### Pool bias is the most likely explanation (already acknowledged in FINAL_RESULTS.md)
"OWI qrels are pooled. With only ~47 documents judged per topic out of 20.7M, unjudged documents
are treated as non-relevant. Systems whose top-1000 overlaps with the pool naturally score higher."
This is the standard TREC pooling assumption. BM25-family systems overlap heavily with the pool.

### All OWI experiments ran on cluster (Apr 24-25, 2026)
No local cache at ./data/retrieval_cache/owi/. No local index at ./data/owi_bm25_index/.
Wave 1+2 probes that need OWI data or cached runs MUST run on the csedu cluster.

### Cache key names (from run_experiments_optimised.py)
- bm25_default: bm25_base.pkl
- bm25_tuned: bm25_tuned_k09_b04.pkl
- bm25_rm3: bm25_tuned_rm3_d10_t15_l05.pkl
- splade: splade_base.pkl
- hybrid: fused at eval time from splade + bm25_rm3
