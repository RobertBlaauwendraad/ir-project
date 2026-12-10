# Issues — owi-eval-diagnostic

## 2026-05-21

### BLOCKER: Wave 1+2 probes require csedu cluster access
OWI data at /vol/csedu-nobackup/course/I00041_informationretrieval/shared/owi is cluster-only.
No local copy. ir_datasets_owi.register() hardcodes the cluster path.
Affected probes: T6 (qrels-stats), T7 (query-text), T10 (per-query-intersection),
T11 (per-topic-ap), T12 (topic-id-types), T13 (query-field-content),
T14 (shuffled-qrels), T15 (random-queries), T19 (bpref), T20 (MAP@k variants).

### CODE ANOMALY: retrieve_bm25_shards() does not truncate
run_experiments_optimised.py:252-264 returns up to 30,000 results/query (30 shards × 1000).
_retrieve_shards_parallel() (lines 131-156) truncates but is never called.
Impact: likely minimal (relevant docs in top-47 regardless), but worth probing on cluster.

### Agent layer severely rate-limited
Multiple background agents failed (5 retries on bg_22a6f005 across different models).
Oracle agent timed out repeatedly. Forced to do T3, T4, T5 directly.
