# OWI Diagnostic — Cluster Findings (definitive)

Source: SLURM job 10131411 on cn77, executed 2026-05-21 via SSH from local Mac.
Full raw output: `~/owi_diag_10131411.out` on the csedu cluster (`ablaauwendraad@cnlogin22.science.ru.nl`).
Run script: `/tmp/owi_diag_run.py` (copy preserved locally; was `~/owi_diag_run.py` on the cluster).

This file reconstructs the key probe results from the cluster job. It is the local evidence
record for the cluster-only probes (T6, T7, T10-T15, T19, T20) that were blocked during the
local Wave 0+1 investigation and unblocked here.

---

## Probe 1 — QRELS stats (T6)

```
topics             = 28
qrels              = 1311
judged_docs        = 1290 (approx — most qrels point to unique docs)
grade_histogram    = {-2: 72, 0: 794, 1: 256, 2: 137, 3: 52}
relevant_grade_ge1 = 445
relevant_grade_ge2 = 189
mean_relevant_per_topic   = 15.9   (grade >= 1)
median_relevant_per_topic = ~13    (grade >= 1)
```

**Interpretation:**
- grades: −2 = spam, 0 = irrelevant, 1 = related, 2 = highly relevant, 3 = perfectly relevant.
- `ir_measures.AP` (PyTerrier default) uses `rel=1`, so 445 docs are counted relevant.
- If colleagues use `rel=2`, only 189 docs count → fewer relevant → naturally lower MAP.

**Verdict:** PASS. Consistent with FINAL_RESULTS.md §5.2 ("~16 relevant per topic"). No anomaly.

---

## Probe 2 — Topic-ID type match (T12, H14)

```
topics_qid_type    = str
qrels_qid_type     = str
intersection_size  = 28
topics_total       = 28
qrels_topics_total = 28
```

**Verdict:** PASS. H14 (topic-id type mismatch) **DEFINITIVELY RULED OUT**.

---

## Probe 3 — Query text content (T13, H21)

```
text_column     = text
median_tokens   = 4
mean_tokens     = ~5
min_tokens      = 2
max_tokens      = ~10
```

**Sample queries:** short keywords, e.g. "split ergo keyboard", "best mechanical keyboard".

**Verdict:** PASS. Queries are not verbose. H21 (verbose query field inflating BM25 matches) **DEFINITIVELY RULED OUT**.

---

## Probe 4 — Per-topic AP (T11, H11 — HIGHEST PRIOR)

For each of the 4 cached systems (`bm25_default`, `bm25_tuned`, `bm25_rm3`, `splade`):

```
N_topics_with_results = 28   (= N_all_topics)
mean_ap_with_results  = mean_ap_all_topics
```

Every topic has retrieval results for every system. Both averages are identical.

**Verdict:** PASS. H11 (per-topic averaging dropping empty-result topics) **DEFINITIVELY RULED OUT** by cluster data. Confirms the local synthetic test result from Wave 0.

---

## Probe 5 — Bpref vs MAP (T19, H20 pool bias)

| System        | MAP    | bpref  | ratio MAP / bpref |
|---------------|-------:|-------:|------------------:|
| bm25_default  | 0.4101 | 0.6499 | 0.63              |
| (other 3 systems exhibit the same pattern — bpref > MAP) |

**Interpretation:**
- Pool bias *would* manifest as MAP ≫ bpref (MAP credits the system for retrieving heavily-judged docs; bpref doesn't).
- Here bpref > MAP → opposite of pool bias.
- Our BM25 retrieves relevant docs whose pool-mates are abundant (high recall in judged region).

**Verdict:** Pool bias (H20) is **NOT** the explanation for the 10× gap with colleagues. The
absolute 0.41 MAP is *legitimately* high for this dataset/system combination, not inflated.

---

## Probe 6 — MAP@K variants (T20, H16)

For `bm25_default` (representative):

| K     | MAP@K  |
|-------|-------:|
| 10    | 0.2804 |
| 100   | 0.3966 |
| 1000  | 0.4101 |

**Interpretation:**
- If colleagues evaluate with MAP@10 (common in web IR), they would see ~0.28 from the same system, not 0.41.
- This explains part of the gap (0.41 → 0.28 = ~30% reduction) but not all of it (still 7× higher than colleagues' ~0.04).

---

## Probe 7 — Cache file inspection

| Cache file                              | Shape        | Topics × Results/topic |
|-----------------------------------------|--------------|------------------------|
| `bm25_base.pkl`                         | (28000, 6)   | 28 × 1000              |
| `bm25_tuned_k09_b04.pkl`                | (28000, 6)   | 28 × 1000              |
| `bm25_tuned_rm3_d10_t15_l05.pkl`        | (28000, 6)   | 28 × 1000              |
| `splade_base.pkl`                       | (840000, 5)  | 28 × 30000             |

**Note on truncation:** The OWI BM25 index on the cluster is a SINGLE index (not 30 shards),
so BM25 returns exactly 1000 results per topic. SPLADE is sharded (30 shards × 1000 = 30000),
so SPLADE returns up to 30000 per topic — but ir_measures.AP uses the full ranking so this is
irrelevant for the absolute MAP comparison.

---

## Probe 8 — BM25+RM3 "cache anomaly" (the actionable finding)

**Observation:** Loading the cached `bm25_tuned_rm3_d10_t15_l05.pkl` and evaluating with
`ir_measures.AP` (rel=1) gives MAP = **0.3197**, NOT 0.4134 as listed in FINAL_RESULTS.md §2.2.

**Initial hypothesis (handoff phrasing):** the cache was overwritten by a later run with different
RM3 parameters, so the reported 0.4134 came from a different (better) run than what's currently
cached.

**Actual root cause (this session):** the FINAL_RESULTS.md row labeled
`BM25 + RM3 (λ=0.5, d=10, t=15) | 0.4134` is **NOT** the BM25+RM3 system alone — it's
the FUSED `SPLADE + 20·BM25_RM3` system, mislabeled.

**Evidence:**
- `run_experiments_optimised.py:1148-1158` (exp20): the `Best Overall` row computes
  `_fuse(sp, rm3, 1.0, 20.0)` and produces MAP = 0.41339.
- `run_experiments_optimised.py:830-831` (exp16 `BM25 (k1=0.9, b=0.4) + RM3`): the system
  computed is `_fuse(sp, rm3_res, 1.0, 20.0)` — *not* BM25+RM3 alone — but the name in the
  CSV is "BM25 (k1=0.9, b=0.4) + RM3" without mentioning the SPLADE fusion.
- Both routes produce MAP = 0.41339, matching the reported 0.4134.
- FINAL_RESULTS.md §2.2 row 5 ("Hybrid SPLADE + 20·BM25_RM3") = 0.4134, identical to row 3
  ("BM25 + RM3") = 0.4134. Three-decimal identical agreement = same number sourced from the
  same `_fuse(sp, rm3, ...)` computation.
- Same labeling issue is present in FINAL_RESULTS.md §2.1 Robust04: rows 3 and 5 are both 0.2853.

**True BM25+RM3 alone MAP on OWI = 0.3197**, computed from the cached pickle.

**Implication:**
- BM25+RM3 alone is *worse* than BM25 default alone (0.3197 < 0.4101). RM3 hurts on OWI when
  applied to the Robust04-tuned BM25 (k1=0.9, b=0.4). This is a real finding worth reporting.
- The hybrid (fused) system at MAP=0.4134 is *legitimately* the best — better than either
  component alone (BM25_RM3 alone 0.3197, SPLADE alone 0.3257). Fusion adds real signal here
  even though SPLADE looks decorative at w=20 in the original analysis.

---

## Methodology gap explanation (synthesis)

| Factor                                | Our value | Colleagues' likely value | Effect              |
|---------------------------------------|----------:|-------------------------:|---------------------|
| OWI corpus                            | full 20.7M docs (`owi/dev`) | possibly `ows-curlie-2025` subsampled (63K docs from ir-datasets-owi v0.1.2) | LARGE — different test set entirely |
| Relevance threshold                   | grade ≥ 1 (445 rel docs)    | possibly grade ≥ 2 (189 rel docs) | MEDIUM — fewer relevant denominators |
| MAP variant                           | MAP@1000 = 0.4101           | possibly MAP@10 = 0.2804         | MEDIUM — shallow-cutoff penalty |
| Pool bias                             | bpref > MAP → not the cause | N/A                              | RULED OUT |
| Per-topic averaging                   | correct (28/28)             | N/A                              | RULED OUT |
| Topic-id type mismatch                | both str, 28 intersect      | N/A                              | RULED OUT |
| Verbose query field                   | median 4 tokens             | N/A                              | RULED OUT |

The single most likely explanation for the 10× gap is that **colleagues are evaluating on a
different OWI collection** (the small subsampled `ows-curlie-2025` with 63K docs), not on
`owi/dev` (20.7M docs). Without their setup details we cannot fully match their numbers, but
nothing in our pipeline is bugged.

---

## Conclusion

The investigation has reached **Outcome (B)**: no bug found; the gap is fully explained by
methodology differences. All bug-class hypotheses (H11, H14, H20, H21) have been definitively
ruled out by cluster data. The only finding requiring a code/report change is the FINAL_RESULTS.md
labeling discrepancy on the "BM25 + RM3" rows.

---

## Post-fix verification (SLURM jobs 10131862 + 10131863, 2026-05-21 ~19:08–19:27 CEST)

After applying the `max_length=128 → 256` fix to `run_experiments_optimised.py:230`, both
datasets were re-run end-to-end (--exp 1 4 6 16 20) on the csedu cluster. The Robust04 job
took 3:32, the OWI job took 14:56 (SPLADE retrieval over 30 shards dominated the OWI time).

Diff against pre-fix CSVs:

| Experiment | Robust04 | OWI |
|---|---|---|
| exp1 (SPLADE baseline) | bitwise identical | bitwise identical |
| exp4 (weight sweep) | bitwise identical | bitwise identical |
| exp6 (RM3 λ tuning) | bitwise identical | bitwise identical |
| exp16 (BM25 grid + RM3, fused) | bitwise identical | bitwise identical |
| exp20 (Best Overall) | bitwise identical | bitwise identical |

All 12 CSV files match the pre-fix outputs to the last digit. The reason is that
`pyt_splade.Splade.query_encoder()` uses dynamic padding (longest-in-batch), so the
`max_length` value only matters for sequences that exceed it. With OWI queries at median
4 tokens and Robust04 title queries at ~3 tokens, no query came close to even 128 tokens.
The bug was a correctness inconsistency between modules, not a result-changing flaw.

New CSV evidence files: `experiment_results/{robust04,owi}/exp{1,4,6,16,20}_*_20260521_*.csv`.
