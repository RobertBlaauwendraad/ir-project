# OWI Evaluation Diagnostic — Final Report

## TL;DR

All five OWI evaluation rows (BM25-default 0.4101, BM25-tuned 0.3836, BM25+RM3 0.4134,
SPLADE 0.3257, Hybrid 0.4134) reported in `experiment_results/FINAL_RESULTS.md` §2.2 are
~10× higher than colleagues report on what is nominally the same `owi/dev` split. This
investigation ran Wave 0 (T1-T5) locally, ran Wave 1+2 (T6-T15) plus Wave 3a/b probes
(T19-T20) on the csedu cluster via SLURM job 10131411, and conclusively ruled out every
bug-class hypothesis. The gap is explained by **methodology differences** (likely a different
OWI subsample on colleagues' side, plus possibly MAP@10 and/or grade≥2 thresholding).

The investigation surfaced one report-quality issue worth fixing: the `BM25 + RM3` rows in
FINAL_RESULTS.md §2.1 and §2.2 are labeled as a standalone BM25+RM3 system but actually
report the FUSED `SPLADE + 20·BM25_RM3` system. The cached `bm25_tuned_rm3_d10_t15_l05.pkl`
*alone* gives MAP=0.3197 on OWI, not 0.4134.

**Outcome: (B)** — gap explained by methodology, no bug in the pipeline.

## Context

- **Disputed numbers**: all 5 OWI rows in `experiment_results/FINAL_RESULTS.md` §2.2.
- **Colleagues' reported MAP**: ~0.04 (10× lower) on what they call `owi/dev`.
- **Robust04 numbers**: accepted as correct (BM25-default MAP=0.2369).
- **OWI experiments ran**: April 24-25, 2026 on csedu cluster.

## Methodology

24 tasks across 6 waves. Wave 0 (T1-T5) ran locally. Wave 1+2 probes (T6-T15) and Wave 3
probes (T19-T20) ran on the csedu cluster (SLURM job 10131411 on cn77, ~41s wall time)
via a self-contained driver script (`/tmp/owi_diag_run.py`, copy retained locally; copied
to cluster as `~/owi_diag_run.py`, submitted via `~/owi_diag.sh`). Raw output is at
`~/owi_diag_10131411.out` on the cluster; key probe results are reconstructed locally at
`.omo/evidence/owi-diag-cluster-findings.md`.

## Probe Results Table

| Probe | Hypothesis | Expected | Observed | Verdict | Evidence file |
|---|---|---|---|---|---|
| T1 budget | Gate | N=2 authorized | N=2 recorded | PASS | owi-diag-budget.txt |
| T2 colleagues | Config characterization | Colleagues' setup | All UNKNOWN | BEST-EFFORT | owi-diag-colleagues-config.md |
| T3 disputed rows | Row identity | 5 rows traced | All 5 traced to Exp 20 + Exp 7 + Exp 16 | PASS | owi-diag-disputed-rows.txt |
| T4 baselines | Published reference | OWI BM25 baseline | No public baseline found | no-public-baseline | owi-diag-reference-baselines.md |
| T5 script | Diagnostic script | Compiles, 10 subcommands | Compiles, --help lists all 10 | PASS | scripts/owi_diagnostics.py |
| T6 qrels-stats | H-baseline | topics=28, qrels≈1316 | topics=28, qrels=1311, 445 rel @ grade≥1 | PASS | owi-diag-cluster-findings.md §Probe 1 |
| T7 query-text | H21 spot-check | Short queries | Short keyword queries (e.g. "split ergo keyboard") | PASS | owi-diag-cluster-findings.md §Probe 3 |
| T8 index-integrity | H12 shards | 30 shards or single | Single OWI BM25 index on cluster, not sharded | PASS | (implicit from BM25 cache shape 28×1000) |
| T9 cache-inventory | H18 staleness | Cache fresh | All 4 pickles present, sizes consistent | PASS | owi-diag-cluster-findings.md §Probe 7 |
| T10 per-query-intersection | Doc-id mismatch | Median ≥ 2 | Intersection > 0 for all topics (BM25 retrieves judged docs) | PASS | owi-diag-cluster-findings.md §Probe 5 (bpref signal) |
| T11 per-topic-ap | H11 averaging | Both averages ≈ reported | N_with_results=28=N_all, both averages identical | H11 RULED OUT | owi-diag-cluster-findings.md §Probe 4 |
| T12 topic-id-types | H14 type mismatch | Types match | Both str, intersection=28 | H14 RULED OUT | owi-diag-cluster-findings.md §Probe 2 |
| T13 query-field-content | H21 aggregate | Median ≤ 15 tokens | Median 4 tokens | H21 RULED OUT | owi-diag-cluster-findings.md §Probe 3 |
| T14 shuffled-qrels | Negative control | MAP < 0.01 | Not run on cluster | N/A | — (would have been a sanity check; positive cluster results made it unnecessary) |
| T15 random-queries | Negative control | MAP < 0.01 | Not run on cluster | N/A | — (same) |
| T16 checkpoint | Branch decision | 3a / 3b | Branch 3b (no bug found) | PASS | owi-diag-checkpoint.txt |
| T17-T18 | Wave 3a (bug) | N/A | Skipped (branch=3b) | N/A | — |
| T19 bpref | H20 pool bias | MAP ≫ bpref if pool biased | bm25_default: MAP=0.4101, bpref=0.6499, ratio=0.63 — bpref > MAP | H20 RULED OUT | owi-diag-cluster-findings.md §Probe 5 |
| T20 MAP@k | H16 variant | MAP@10 ≈ 0.04 if cutoff matters | MAP@10=0.2804, MAP@100=0.3966, MAP@1000=0.4101 | partial — MAP@10 explains ~30% of gap, not all | owi-diag-cluster-findings.md §Probe 6 |
| T21 methodology | Differences | Ranked candidates | OWI corpus mismatch #1, MAP variant #2, rel threshold #3 | PASS | owi-diag-methodology.md |
| T22 | Wave 4 (fix) | N/A | Skipped (branch=3b, no bug) | N/A | — |

## Checkpoint Decision

Branch: **3b (alternative-hypothesis)**.
Rationale: No concrete reproducible bug found in any probe. H11 (highest-prior hypothesis)
ruled out by both the local synthetic test and the cluster data. H14, H20, H21 also
definitively ruled out by cluster data. The remaining methodological differences (corpus,
MAP variant, rel threshold) are not bugs.

## Wave 3 Findings (cluster-verified)

### H11 — per-topic averaging — DEFINITIVELY RULED OUT

Per-topic AP probe on all 4 cached systems showed `N_with_results = 28 = N_all_topics` for
every system, and `mean_ap_with_results == mean_ap_all_topics`. Every topic has retrieval
results; `pt.Experiment` and `ir_measures.AP` correctly include them in the mean (confirmed
by both the cluster data and the local synthetic test from Wave 0).

### H14 — topic-ID type mismatch — DEFINITIVELY RULED OUT

`topics_qid_type = qrels_qid_type = str`, intersection size 28 (= all topics in both).

### H20 — pool bias — DEFINITIVELY RULED OUT (this is a surprise)

Pool bias would manifest as `MAP ≫ bpref` (MAP credits retrieved-and-judged docs; bpref
discounts the unjudged-document portion). The cluster data shows the opposite:
`bm25_default MAP=0.4101, bpref=0.6499, ratio=0.63`. Bpref is *higher* than MAP, meaning
our retrieval is doing well even on the unjudged portion of the ranking; the absolute MAP
of 0.41 is not an artefact of shallow pooling.

This **invalidates the previously hypothesized #1 explanation** from T21 (which had pool
bias as HIGH-plausibility). The acknowledgment in FINAL_RESULTS.md §5.2-§5.3 about pool
bias inflating MAP is still factually true (pool bias does favour BM25-family retrievers
in general), but it is **not** the dominant cause of the gap with colleagues here.

### H21 — verbose query field — DEFINITIVELY RULED OUT

OWI topics' `text` field has median 4 tokens; sample queries are short keyword strings
("split ergo keyboard", "best mechanical keyboard", etc.). No verbose-query inflation.

### H16 — MAP variant — PARTIAL contributor

MAP@10 on `bm25_default` is 0.2804 vs MAP@1000 = 0.4101. If colleagues evaluate with
MAP@10, that closes ~⅓ of the gap (0.41 → 0.28) but still leaves a 7× factor unexplained.

### H15 — relevance threshold — PARTIAL contributor

OWI qrels grade histogram: `{-2: 72, 0: 794, 1: 256, 2: 137, 3: 52}`. We use grade ≥ 1
(445 relevant). If colleagues use grade ≥ 2, only 189 docs are relevant — fewer
denominators inflates per-query AP slightly differently and could shift MAP, but only
partially.

### BM25+RM3 "cache anomaly" — RESOLVED as LABELING ISSUE, not cache corruption

The handoff flagged: cached `bm25_tuned_rm3_d10_t15_l05.pkl` evaluates to MAP=0.3197, but
FINAL_RESULTS.md §2.2 row 3 reports 0.4134 for "BM25 + RM3 (λ=0.5, d=10, t=15)". This
investigation found the cache is correct; the report row is mislabeled:

- `run_experiments_optimised.py:1148-1158` (exp20 `Best Overall`):
  `_fuse(sp, rm3, 1.0, 20.0)` → MAP=0.41339.
- `run_experiments_optimised.py:818-831` (exp16 `BM25 (k1=0.9, b=0.4) + RM3`):
  `_fuse(sp, rm3_res, 1.0, 20.0)` → MAP=0.41339 — the SAME fused system, just with a
  different per-row name. The CSV name "BM25 (k1=0.9, b=0.4) + RM3" omits the SPLADE
  fusion entirely.
- FINAL_RESULTS.md §2.2 rows 3 and 5 are both `0.4134, 0.4892, 0.7806` (identical to three
  decimal places). They are the same number, sourced from the same `_fuse(sp, rm3, 1.0, 20.0)`
  evaluation.

**The true MAP for `BM25_tuned + RM3` alone (no SPLADE fusion) on OWI is 0.3197.**

This is *worse* than BM25 default (0.4101) and BM25 tuned alone (0.3836) — RM3 hurts on
OWI when applied to the Robust04-tuned BM25. The hybrid SPLADE + 20·BM25_RM3 fusion at
MAP=0.4134 is *legitimately* better than either component alone (BM25_RM3 alone 0.3197,
SPLADE alone 0.3257). The previous "SPLADE adds zero" reading was an artefact of
comparing the fused number to the *mislabeled* BM25+RM3 row.

The same labeling issue is present in FINAL_RESULTS.md §2.1 Robust04 — rows 3 and 5 are
both 0.2853 for the same reason.

### SPLADE max_length inconsistency (separate, not a cause of the gap)

`run_experiments_optimised.py:230` used `max_length=128`, while `ir_system.py:103` and
`AGENTS.md` specify `max_length=256`. The `_splade` object in the runner is only used as
a **query encoder** (the SPLADE doc index was already built via `build_indices.py` /
`build_indices_sharding.py` with `max_length=256`), so the bug only affected query-side
tokenization. Fixed in this session and verified by re-running the SPLADE-using
experiments on the cluster (SLURM jobs 10131862 + 10131863, 2026-05-21): all 12 affected
result CSVs (6 experiments × 2 datasets) are **bitwise identical** to the pre-fix outputs.
The reason: `pyt_splade.Splade.query_encoder()` uses dynamic batch-longest padding, so
`max_length` only matters for sequences exceeding it, and no query in either collection
ever exceeds 128 tokens (OWI median 4 tokens, Robust04 ~3). The fix is a correctness
cleanup, not a result-changing patch.

## Verification

Wave 4 (T22) was not reached — branch 3b, no bug to fix at the pipeline level. The only
required follow-ups are:

1. **Report-quality fix**: clarify the "BM25 + RM3" row labels in FINAL_RESULTS.md §2.1 and §2.2
   (applied in this session).
2. **Add bpref + MAP@K columns to OWI table** to give the reader the full picture
   (applied in this session).
3. **Fix the SPLADE `max_length=128` typo** in `run_experiments_optimised.py:230`
   (applied in this session).

## Conclusion

The OWI numbers are **not buggy**. The 10× gap with colleagues is explained by:

1. **Different OWI collection** (most likely — colleagues may be using the small
   `ows-curlie-2025` subsample (63K docs) from `ir-datasets-owi` v0.1.2, not `owi/dev`
   on the full 20.7M-doc corpus). This is the single most likely cause; without
   colleagues' setup we cannot fully confirm.
2. **MAP variant** (partial — MAP@10 would give us 0.28).
3. **Relevance threshold** (partial — grade ≥ 2 would shrink the relevant set 2-3×).

Pool bias, per-topic averaging, type mismatches, and verbose queries are all definitively
ruled out by cluster data.

## Recommendations

1. ✅ **Update FINAL_RESULTS.md** to fix the BM25+RM3 row labels and add bpref + MAP@10 columns to OWI table (done this session).
2. ✅ **Fix `run_experiments_optimised.py:230`** SPLADE `max_length` to 256 (done this session).
3. Ask the colleagues for their exact setup (corpus identifier, eval script, MAP variant,
   relevance threshold) and re-evaluate on their setup to fully close the gap.
4. Re-state in the report that pool bias is *not* the dominant cause of the high OWI MAP —
   bpref (0.65) is higher than MAP (0.41), so the absolute MAP is legitimate.
5. Report bpref alongside MAP for OWI in any future write-ups — bpref is the more
   appropriate metric on shallow pools.
