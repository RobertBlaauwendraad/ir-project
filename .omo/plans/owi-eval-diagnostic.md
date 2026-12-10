# OWI Evaluation Diagnostic — Investigate the 10× Inflation Across All OWI Results

## TL;DR

> **Quick Summary**: Diagnose why **all five OWI evaluation results** in this project (BM25-default 0.4101, BM25-tuned 0.3836, BM25+RM3 0.4134, SPLADE 0.3257, Hybrid 0.4134) are ~10× higher than colleagues report on the same `owi/dev` split. Robust04 results look correct, so the bug is **OWI-specific**. The uniform inflation across five different retrieval systems strongly suggests **one shared underlying mechanism** (a single bug class in the eval pipeline, qrels handling, or shared index) — not five separate bugs. Run read-only diagnostic probes against the existing indices + caches, with mandatory negative controls and a confirmation-bias tripwire. Terminate in exactly one of three outcomes: **(A) bug found and fixed**, **(B) gap explained by methodology**, **(C) gap unexplained but rigorously probed**.
>
> **Deliverables**:
> - `scripts/owi_diagnostics.py` — single read-only Python script with `--probe X` subcommands (no other new scripts)
> - Per-probe evidence at `.omo/evidence/owi-diag-{probe-slug}.{txt|csv|json}`
> - `.omo/OWI_DIAGNOSTIC_REPORT.md` — single structured final report with probe→hypothesis→expected→observed→conclusion table and exactly one terminal outcome line (`Outcome: (A)` / `Outcome: (B)` / `Outcome: (C)`)
> - If outcome (A): one focused fix commit + verification rerun
>
> **Estimated Effort**: Medium (≤ 6h of agent work + up to 2 cluster jobs if authorized in Wave 0).
> **Parallel Execution**: YES — 6 waves + checkpoint + final review.
> **Critical Path**: T1 (budget gate) → T3 (confirm disputed row) → T5 (build script) → T6-T13 (Wave 1 probes in parallel) → T14-T15 (Wave 2 controls in parallel) → T16 (checkpoint) → T17-T18 OR T19-T21 (branch) → T22 (optional rerun) → T23-T24 (report) → F1-F4 (review) → user okay.

---

## Context

### Original Request

User reported that **all** OWI evaluation results in this project look suspiciously high, ~10× higher than colleagues report on the same `owi/dev` split (20.7M docs, 28 topics, ~47 qrels/topic). Robust04 numbers look correct, so the issue is OWI-specific.

| System | This project's MAP | Implied colleagues' MAP |
|---|---:|---:|
| BM25 default (k1=1.2, b=0.75) | 0.4101 | ~0.04 |
| BM25 alt (k1=0.9, b=0.4) | 0.3836 | ~0.04 |
| BM25 + RM3 (λ=0.5, d=10, t=15) | 0.4134 | ~0.04 |
| SPLADE baseline | 0.3257 | ~0.03 |
| Hybrid SPLADE + 20·BM25_RM3 | 0.4134 | ~0.04 |

The uniform inflation across five very different retrieval systems is the key signal: it strongly suggests **one shared underlying mechanism** (a single bug in the shared eval pipeline, shared qrels handling, or shared index state), not five separate bugs.

### Interview Summary

**Key discussions**:
- **The disputed scope is all five OWI rows in the project's results table**, not just BM25-default. Initial interpretation (BM25-only) was a mischaracterization corrected by the user mid-planning.
- Robust04 numbers (e.g., BM25-default MAP=0.2369) are accepted as correct. The bug must be OWI-specific (a shared bug in a code path that BOTH datasets exercise would affect Robust04 too).
- Colleagues evaluate on the same `owi/dev` split (apples-to-apples in principle, but their *exact* config is not yet confirmed).
- Test infrastructure: AGENTS.md confirms "no pytest suite, no CI, no pre-commit." Verification is entirely agent-executed via script + threshold comparison.
- **One-shared-bug framing is the working hypothesis**: a single mechanism affecting the OWI-specific eval pipeline / qrels / index should produce the observed uniform-across-systems inflation. This sharpens the bug-class priors: H11 (per-topic averaging), H12 (incomplete OWI shard set), H14 (topic-id type mismatch — OWI uses different `qid` schema than Robust04), H18 (OWI cache poisoning), H22 (empty-result topic handling specific to OWI's small topic count).

**Research findings (three preliminary explore agents)**:
- **OWI dataset loading** (`bg_503abe85`): VERIFIED correct. Fields, doc-ids, qrels all match. Query field `text` extracted correctly. Doc fields concatenated correctly. No qrels filtering that would inflate.
- **Eval pipeline** (`bg_64403f25`): VERIFIED correct. `pt.Experiment` with `MAP, nDCG@10, R@100` via `ir_measures` v0.4.3. `filter_by_topics=True` (default) only restricts qrels to topics in topics frame; does NOT drop unjudged-as-irrelevant.
- **Hybrid fusion** (`bg_76b7885c`): VERIFIED correct. Identical Hybrid==BM25+RM3 metrics on both Robust04 and OWI are explained by SPLADE score-magnitude dominance (5–30 vs BM25_RM3×20 ≈ 100–500), confirmed by Experiment 4 showing SPLADE adds +0.025 MAP only when BM25 lacks RM3.

**Code inconsistency found (DEFERRED — out of this plan)**:
- SPLADE `max_length=128` in `run_experiments_optimised.py:230` vs `max_length=256` in `ir_system.py:103` and `AGENTS.md`.
- **Cannot affect BM25-only disputed number.** Tracked as a separate small ticket outside this plan.

**Pool bias caveat (acknowledged in `FINAL_RESULTS.md:137`)**:
> "OWI qrels are pooled. With only ~47 documents judged per topic out of 20.7M, unjudged documents are treated as non-relevant. Systems whose top-1000 overlaps with the pool naturally score higher; this is the standard TREC pooling assumption but it inflates absolute MAP for any reasonable BM25-family retriever on OWI vs. an unpooled estimate."

### Metis Review

> **Note on Metis's reframing**: Metis initially narrowed scope to "BM25-default only" based on my (Prometheus's) mischaracterization of the disputed number. The user subsequently corrected: the dispute covers all five OWI rows. Metis's enumerated bug-class hypotheses remain valid and are now even more relevant — a shared bug class in the eval/index path is the natural explanation for uniform multi-system inflation.

Added 12+ new bug-class hypotheses (all applicable to shared OWI eval pipeline) NOT enumerated by the preliminary explores:
- **H11**: Per-topic averaging silently drops empty-result topics (highest prior for silent 10× inflation)
- **H12**: Incomplete shard set — e.g., 25 of 30 SLURM array jobs succeeded; runner iterates `os.listdir` silently
- **H13**: Doc-ID collisions across shards (same doc-id in multiple shards inflates merged ranking)
- **H14**: Topic-ID type mismatch (str vs int) causes silent inner-join to partial frame
- **H15**: Qrels grade threshold difference (≥1 vs ≥2 vs binary)
- **H16**: MAP variant mismatch (MAP@1000 vs MAP@100 vs MAP@10)
- **H17**: Retrieval depth difference (top-1000 vs top-100)
- **H18**: Cache poisoning from intermediate buggy build
- **H19**: `~/.ir_datasets/` local cache stale vs project-custom loader
- **H20**: Bpref vs MAP gap (quantitative pool-bias test)
- **H21**: Verbose query field difference (`text` is a paragraph; colleagues may use a different field)
- **H22**: Empty retrieval results for some topics handled inconsistently

**Demanded** (incorporated below): confirmation-bias tripwire, post-Wave-2 checkpoint with auto-pivot to alternative-hypothesis branch, three-outcome exit criteria with (C) as first-class, read-only diagnostic script, exclusion of SPLADE max_length fix from this plan, single output artifact.

---

## Work Objectives

### Core Objective

Diagnose the uniform ~10× inflation across **all five OWI evaluation rows** in this project (BM25-default, BM25-tuned, BM25+RM3, SPLADE, Hybrid) relative to colleagues' reports on the same `owi/dev` split. Working hypothesis: one shared bug in the OWI-specific eval pipeline / qrels / index state explains the uniformity. Terminate in exactly one of:
- **(A) bug found and fixed** — rerunning a representative experiment (Exp 1 BM25-default by default; expanded if fix is per-system) produces materially different MAP closer to colleagues' magnitude; ideally other systems shift proportionally
- **(B) gap explained by methodology** — bpref/metric variant/qrels grade/query field difference accounts for the gap consistently across the five systems
- **(C) gap unexplained but rigorously probed** — all probes pass, cross-comparison unavailable or inconclusive, recommend halting and documenting caveats

### Concrete Deliverables
- `scripts/owi_diagnostics.py` — one read-only Python script with `--probe X` subcommands (one per Wave 1+2 probe).
- One evidence file per probe at `.omo/evidence/owi-diag-{probe-slug}.{txt|csv|json}`.
- `.omo/OWI_DIAGNOSTIC_REPORT.md` — single final report with a structured probe table and exactly one terminal `Outcome: (A|B|C)` line.
- (Conditional) one focused fix commit + verification rerun, only if outcome (A) is reached.

### Definition of Done
- [ ] `scripts/owi_diagnostics.py` exists and supports all `--probe X` subcommands enumerated in Wave 1+2.
- [ ] Every Wave 1+2 probe has a corresponding evidence file in `.omo/evidence/`.
- [ ] Both Wave 2 negative controls produce MAP < 0.01 (per their evidence files).
- [ ] Post-Wave-2 checkpoint decision recorded in the report.
- [ ] Wave 3 branch executed to completion.
- [ ] `.omo/OWI_DIAGNOSTIC_REPORT.md` exists and contains exactly one line matching `^Outcome: \((A|B|C)\)`.
- [ ] All F1–F4 review tasks return APPROVE.
- [ ] During Waves 0–2, no edits were made to `run_experiments_optimised.py`, `run_experiments.py`, `ir_system.py`, `build_indices.py`, `build_indices_sharding.py`, or `ir_datasets_owi.py`. Verified by `git diff` showing no changes to these files (except possibly inside Wave 4 if outcome is A).

### Must Have
- Single diagnostic script `scripts/owi_diagnostics.py` — no proliferation of one-off scripts.
- Each probe documents: hypothesis under test, executable command, concrete numeric/textual threshold, evidence-file path.
- Both negative controls run **unconditionally** even if Wave 1 surfaces an apparent finding.
- Post-Wave-2 checkpoint that explicitly considers branching to alternative-hypothesis mode (default if no concrete reproducible bug surfaced).
- Three-outcome exit criteria — (A), (B), (C) all first-class outcomes.
- Final report uses structured table format (one row per probe).
- Cluster jobs (if any) gated by explicit Wave 0 authorization (default budget: N=2 Exp 1 reruns on `owi/dev`).

### Must NOT Have (Guardrails)

> These are non-negotiable. Violation invalidates the investigation.

- **No deep-dive into SPLADE or hybrid fusion code paths.** The preliminary explore agents already verified those (dataset loading correct; hybrid fusion correct code with documented score-magnitude behavior). SPLADE and Hybrid rows ARE in scope as part of "verify the shared bug applies to all five systems," but no new SPLADE-specific or fusion-specific code investigation.
- **No production code edits during Waves 0–2.** Probes are read-only.
- **No SLURM array rebuilds.** 30-shard array jobs (`build_indices_bm25_sharding.sh`, `build_indices_splade_sharding.sh`) are forbidden.
- **No full 20-experiment reruns.** Only the experiment(s) needed to verify a fix may be re-evaluated, and only inside Wave 4 with explicit budget approval. Default: rerun Exp 1 (BM25 default) since shared bugs affect it first; expand if the fix logic requires more.
- **No SPLADE `max_length=128→256` "fix"** in this plan. Tracked as a separate ticket. Rationale: even if it matters for the SPLADE 0.3257 number, it cannot explain uniform inflation across the BM25-family rows (which don't use SPLADE encoding). Resolve the shared mechanism first.
- **No new metric implementations** inside `run_experiments_optimised.py`. Use `ir_measures` directly for bpref / variant MAP.
- **No re-tuning of BM25 hyperparameters.** The disputed numbers use the configurations as reported in the project's results table.
- **No `--clear-cache` on the full project cache** without explicit user approval (which is part of Wave 0). Targeted OWI-prefix cache invalidation IS allowed inside Wave 4 if a fix is applied.
- **No new tests / CI / linting infrastructure.** Out of scope per AGENTS.md.
- **No refactoring** of `run_experiments_optimised.py`, `ir_system.py`, `build_indices.py`, `ir_datasets_owi.py` during this investigation.
- **No mid-flight edits to `FINAL_RESULTS.md`, `AGENTS.md`, or the academic report.** Single output artifact is `.omo/OWI_DIAGNOSTIC_REPORT.md`.
- **No running colleagues' code on the user's cluster account.** Only their *config parameters* may be replicated.
- **No coercion of outcome (A).** Confirmation-bias tripwire enforced — (C) is acceptable.
- **No pattern-matching small inconsistencies as "the cause."** Only a probe whose reproduction yields materially different OWI MAP (ideally moving the BM25-default row from 0.4101 toward 0.04) counts as a resolution.

---

## Verification Strategy (MANDATORY)

> **ZERO HUMAN INTERVENTION** — All verification is agent-executed. No "user manually confirms" acceptance criteria.

### Test Decision
- **Infrastructure exists**: NO (AGENTS.md: "no pytest suite, no CI, no pre-commit").
- **Automated tests**: NONE — one-off diagnostic investigation; no production code logic being added that warrants unit tests.
- **Framework**: N/A.
- **Method**: Agent QA via probe-script execution + numeric/textual threshold comparison. Each probe specifies its threshold explicitly.

### QA Policy
- Probes: `python scripts/owi_diagnostics.py --probe {slug}` produces stdout + writes to `.omo/evidence/owi-diag-{slug}.{ext}`. Threshold comparison via `grep`/awk on the evidence file.
- Cluster jobs (Wave 4 only): `sbatch ...` with `--wait` or explicit polling; output validated by parsing the resulting metrics CSV.
- Each task's "QA Scenarios" specifies happy path + at least one failure/edge case.

---

## Execution Strategy

### Parallel Execution Waves

```
Wave 0 (Authorization & lock-in — partially SEQUENTIAL; blocks everything):
├── T1: Authorize cluster budget (gate; SEQUENTIAL HEAD; surfaces as user decision)
├── T2: Characterize colleagues' setup (information-gathering; may degrade to "best-effort skip")
├── T3: Confirm disputed row identity (verify 0.4101 source row + exact metric variant)
└── T4: Reference baseline check (search Hendriksen 2024, project docs for any published OWI BM25 baseline)

Wave 1 prep (After T3 — SEQUENTIAL bottleneck):
└── T5: Build complete diagnostic script scripts/owi_diagnostics.py with all 10 subcommands

Wave 1 (After T5 — MAX PARALLEL, 8 read-only sanity probes):
├── T6: qrels-stats probe (H baseline)
├── T7: query-text inspection probe (H21 spot-check)
├── T8: index-integrity probe (H12)
├── T9: cache-inventory probe (H18)
├── T10: per-query top-100 ∩ qrels intersection probe
├── T11: per-topic-AP-distribution probe (H11 — HIGHEST PRIOR for 10× inflation)
├── T12: topic-id-type-match probe (H14)
└── T13: query-field-content aggregate probe (H21 aggregate)

Wave 2 (After Wave 1 — PARALLEL, unconditional negative controls):
├── T14: shuffled-qrels control (expect MAP < 0.01)
└── T15: random-queries control (expect MAP < 0.01)

Checkpoint (After Wave 2 — SEQUENTIAL):
└── T16: Branch decision — bug-confirmation (3a) OR alternative-hypothesis (3b); default = 3b

Wave 3a (Bug-confirmation; ONLY if T16 identified concrete reproducible bug):
├── T17: Reproduce bug with minimal failing case (single deterministic script)
└── T18: Document bug class + proposed fix (diff format) in report

Wave 3b (Alternative-hypothesis; DEFAULT if T16 finds no bug; PARALLEL):
├── T19: bpref computation on cached BM25 run (H20 quantitative pool-bias test)
├── T20: MAP@k variant comparison (H16; MAP@10, @100, @1000 vs default)
└── T21: Methodological-differences enumeration vs colleagues (synthesis)

Wave 4 (Verification rerun; ONLY if 3a branch AND T1 authorized N≥1 sbatch):
└── T22: Apply minimal fix from T18, --clear-cache (OWI prefix only), rerun Exp 1, compare MAP

Wave 5 (Synthesis):
├── T23: Write .omo/OWI_DIAGNOSTIC_REPORT.md with structured probe table
└── T24: Final outcome statement line (exactly one of "Outcome: (A)", "Outcome: (B)", "Outcome: (C)")

Wave FINAL (After ALL — 4 parallel reviewers, then user okay):
├── F1: Plan compliance audit (oracle)
├── F2: Code quality review (unspecified-high) — applies only if Wave 4 modified code
├── F3: Real manual QA (unspecified-high) — re-execute probes, verify thresholds match report
└── F4: Scope fidelity check (deep)
→ Present consolidated results → Get explicit user okay

Critical Path: T1 → T3 → T5 → T6-T13 (parallel) → T14-T15 (parallel) → T16 → branch → T22 OR T19-T21 → T23 → T24 → F1-F4 → user okay
Max Concurrent: 8 (Wave 1 probes T6-T13)
```

### Dependency Matrix

| Task | Blocked by | Blocks | Wave |
|---|---|---|---|
| T1 | — | T2, T3, T4, T22 | 0 |
| T2 | T1 | T16, T21 | 0 |
| T3 | T1 | T5 | 0 |
| T4 | T1 | T16 | 0 |
| T5 | T3 | T6–T15 | 1-prep |
| T6 | T5 | T16 | 1 |
| T7 | T5 | T16 | 1 |
| T8 | T5 | T16 | 1 |
| T9 | T5 | T16 | 1 |
| T10 | T5 | T16 | 1 |
| T11 | T5 | T16 | 1 |
| T12 | T5 | T16 | 1 |
| T13 | T5 | T16 | 1 |
| T14 | T6–T13 (gate) | T16 | 2 |
| T15 | T6–T13 (gate) | T16 | 2 |
| T16 | T14, T15 | T17 OR T19–T21 | checkpoint |
| T17 | T16 (3a) | T18 | 3a |
| T18 | T17 | T22 | 3a |
| T19 | T16 (3b) | T23 | 3b |
| T20 | T16 (3b) | T23 | 3b |
| T21 | T16 (3b), T2 | T23 | 3b |
| T22 | T18, T1 (N≥1) | T23 | 4 |
| T23 | T19–T21 OR T22 | T24 | 5 |
| T24 | T23 | F1–F4 | 5 |
| F1 | T24 | user okay | final |
| F2 | T24 | user okay | final |
| F3 | T24 | user okay | final |
| F4 | T24 | user okay | final |

### Agent Dispatch Summary

| Wave | Count | Assignments |
|---|---|---|
| 0 | 4 | T1 → quick; T2 → unspecified-high; T3 → quick; T4 → unspecified-high |
| 1-prep | 1 | T5 → unspecified-high (heavy single task: build 10-subcommand diagnostic script) |
| 1 | 8 | T6–T13 → quick (each runs one existing subcommand + threshold check) |
| 2 | 2 | T14–T15 → unspecified-high (negative controls; require careful pipeline construction) |
| Checkpoint | 1 | T16 → deep (judgment under uncertainty across 10 probe outputs) |
| 3a | 2 | T17 → deep; T18 → writing |
| 3b | 3 | T19 → unspecified-high; T20 → quick; T21 → writing |
| 4 | 1 | T22 → unspecified-high |
| 5 | 2 | T23 → writing; T24 → quick |
| Final | 4 | F1 → oracle; F2 → unspecified-high; F3 → unspecified-high; F4 → deep |

---

## TODOs

- [x] 1. Authorize cluster budget (gate task)

  **What to do**:
  - Ask the user (via the orchestrator's question mechanism) for an integer N ∈ {0, 1, 2} representing the maximum number of `sbatch` jobs this investigation may submit. Default proposal: N=2.
  - Record the answer in `.omo/evidence/owi-diag-budget.txt` with format: `N=<int>\ndate=<ISO-8601>\nrationale=<one line>`.
  - If N=0, mark Wave 4 (T22) as "DEFERRED — no budget" upfront in the report's running notes.

  **Must NOT do**:
  - Assume N=∞ or "user will approve later." If the user does not respond, set N=0 and proceed.
  - Submit any `sbatch` job before T22 runs; T22 may only submit if N ≥ 1.

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Simple user-interaction gate. No code, no analysis.
  - **Skills**: `[]`
    - Skills Evaluated but Omitted: none — pure orchestration.

  **Parallelization**:
  - **Can Run In Parallel**: NO
  - **Parallel Group**: Wave 0 sequential head
  - **Blocks**: T2, T3, T4, T22
  - **Blocked By**: None (can start immediately)

  **References**:

  **Pattern References**:
  - `AGENTS.md` (Cluster section) — describes csedu SLURM topology and the `csedui00041` account; cluster jobs require explicit account/partition flags.

  **API/Type References**: N/A — no code involved.

  **Test References**: N/A (no test infra).

  **External References**: None.

  **WHY Each Reference Matters**:
  - AGENTS.md gives the only authoritative description of which nodes are available and what costs jobs incur — the agent must reference it when explaining the budget to the user.

  **Acceptance Criteria**:
  - [ ] File `.omo/evidence/owi-diag-budget.txt` exists.
  - [ ] Command: `grep -E "^N=[0-2]$" .omo/evidence/owi-diag-budget.txt` → exit 0.
  - [ ] Command: `grep -E "^date=" .omo/evidence/owi-diag-budget.txt` → exit 0.

  **QA Scenarios**:

  ```
  Scenario: User authorizes N=2
    Tool: Bash
    Preconditions: No existing budget file
    Steps:
      1. Orchestrator presents budget question to user (e.g., via Question tool with options 0/1/2).
      2. User responds with their choice (assume 2 for happy path).
      3. Agent writes file: printf "N=2\ndate=$(date -u +%Y-%m-%dT%H:%M:%SZ)\nrationale=User authorized 2 Exp 1 reruns\n" > .omo/evidence/owi-diag-budget.txt
    Expected Result: File contains "N=2", ISO-8601 date, rationale line.
    Failure Indicators: Missing file, N out of range, no date, no rationale.
    Evidence: .omo/evidence/owi-diag-budget.txt

  Scenario: User declines / no response (defaults to N=0)
    Tool: Bash
    Preconditions: User skipped question or said "no cluster"
    Steps:
      1. Agent writes file with N=0 and rationale "user declined / no response".
      2. Update plan's running notes that T22 is DEFERRED.
    Expected Result: File contains "N=0", T22 marked DEFERRED in `.omo/evidence/owi-diag-runlog.txt`.
    Evidence: .omo/evidence/owi-diag-budget.txt
  ```

  **Commit**: NO.

- [x] 2. Characterize colleagues' setup

  **What to do**:
  - Attempt to elicit from the user any of the following about colleagues' OWI eval:
    - Exact model (BM25? BM25+RM3? dense retriever? hybrid?)
    - Query field used (`text`? `title`? something else?)
    - Retrieval depth (top-100? top-1000?)
    - Metric variant (MAP? MAP@10? MAP@100? MAP@1000?)
    - Qrels source (`ir_datasets` `owi/dev`? custom file?)
    - Tokenizer / stemmer / stopword settings if differ from PyTerrier default
    - Whether colleagues have a Git repo or written description we can read
  - Record findings in `.omo/evidence/owi-diag-colleagues-config.md` using the structured table format below.
  - If the user cannot answer any field, mark it `UNKNOWN` and proceed.
  - If the user can obtain colleagues' code/repo, record path; do NOT clone or run it without explicit additional approval.

  **Must NOT do**:
  - Run colleagues' code on the user's cluster account.
  - Speculate about fields the user cannot answer — write `UNKNOWN`.
  - Block plan progress on full characterization. Best-effort skip is acceptable.

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: Research / elicitation task requiring judgment about what counts as a usable answer.
  - **Skills**: `[]`
    - Skills Evaluated but Omitted: none.

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 0 (with T3, T4)
  - **Blocks**: T16 (checkpoint uses this), T21 (alternative-hypothesis enumeration)
  - **Blocked By**: T1

  **References**:

  **Pattern References**:
  - `feedback.md` — confirms colleagues exist and refers to "similar experiments." This is the only mention in the repo of colleagues; no further detail is available here.

  **API/Type References**: N/A.

  **Test References**: N/A.

  **External References**:
  - The user's classmates/instructor — outside the repo; agent must surface what's obtainable.

  **WHY Each Reference Matters**:
  - feedback.md is the only project artifact mentioning colleagues; without it the agent has no anchor for whose results these are.

  **Acceptance Criteria**:
  - [ ] File `.omo/evidence/owi-diag-colleagues-config.md` exists.
  - [ ] File contains a Markdown table with rows for each of: Model, QueryField, RetrievalDepth, MetricVariant, QrelsSource, Tokenizer, RepoLink.
  - [ ] Each row has a value (one of: concrete value, `UNKNOWN`, `BEST-EFFORT-SKIP`).
  - [ ] Command: `grep -c "^|" .omo/evidence/owi-diag-colleagues-config.md` → ≥ 8 (7 rows + header).

  **QA Scenarios**:

  ```
  Scenario: User provides partial info
    Tool: Bash + agent dialog
    Preconditions: T1 complete
    Steps:
      1. Agent asks user about each of the 7 fields.
      2. User answers some (e.g., Model=BM25, QueryField=text), leaves others UNKNOWN.
      3. Agent writes Markdown table to file, marking unanswered as UNKNOWN.
    Expected Result: Table present, ≥8 lines starting with "|", all 7 fields enumerated.
    Failure Indicators: File missing, fewer rows, fields silently omitted.
    Evidence: .omo/evidence/owi-diag-colleagues-config.md

  Scenario: User cannot provide info at all
    Tool: Bash
    Preconditions: T1 complete; user unable to characterize colleagues' setup
    Steps:
      1. Agent records all 7 fields as BEST-EFFORT-SKIP with rationale "user unable to provide; defaulting to alternative-hypothesis branch".
      2. Sets flag in `.omo/evidence/owi-diag-runlog.txt` that T16 should default to 3b.
    Expected Result: Table all-skip, runlog flag set.
    Evidence: .omo/evidence/owi-diag-colleagues-config.md
  ```

  **Commit**: NO.

- [x] 3. Confirm disputed rows identity (all five)

  **What to do**:
  - Open `experiment_results/FINAL_RESULTS.md` (or the equivalent OWI results file) and locate ALL five disputed rows: BM25-default (0.4101), BM25-tuned (0.3836), BM25+RM3 (0.4134), SPLADE baseline (0.3257), Hybrid (0.4134).
  - For each row, identify and record: (a) Experiment ID, (b) row label, (c) metric variant (`ir_measures.MAP` with no cutoff vs `MAP@100` etc.) — this MUST be the same variant across all five (otherwise the comparison is muddied), (d) retrieval depth at retrieval time, (e) path to the cached pickle.
  - Save to `.omo/evidence/owi-diag-disputed-rows.txt` with one block per row.

  **Must NOT do**:
  - Modify `FINAL_RESULTS.md` or the source files. Read-only.
  - Speculate about the variant — must verify against source/code.
  - Skip any of the five rows.

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Code/file reading + structured output. No analysis or judgment.
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 0 (with T2, T4)
  - **Blocks**: T5–T14 (all Wave 1+2 probes need to know what they're verifying against)
  - **Blocked By**: T1

  **References**:

  **Pattern References**:
  - `experiment_results/FINAL_RESULTS.md` — current results table with the 0.4101 figure.
  - `run_experiments_optimised.py:1143-1169` — Experiment 20 definition (the experiment where the 0.4101 appears as a comparison row).
  - `run_experiments_optimised.py:28` — metric imports (`from pyterrier.measures import MAP, nDCG, Recall, P`).

  **API/Type References**:
  - `pyterrier.measures.MAP` — default variant has no cutoff (mean average precision over full ranking).

  **Test References**: N/A.

  **External References**:
  - `ir_measures` docs: https://ir-measur.es/en/latest/measures.html#ap — MAP/AP semantics.

  **WHY Each Reference Matters**:
  - FINAL_RESULTS.md is where 0.4101 was reported; the source row must be located there.
  - Experiment 20 is the experiment that produces the comparison; the BM25-default baseline row is one of three rows reported.
  - The MAP variant matters because colleagues might be reporting MAP@10 or MAP@100, which differ on shallow pools.

  **Acceptance Criteria**:
  - [ ] File `.omo/evidence/owi-diag-disputed-rows.txt` exists.
  - [ ] Contains exactly 5 row blocks, each with: `row_id=<bm25_default|bm25_tuned|bm25_rm3|splade|hybrid>`, `experiment_id=<int>`, `row_label=<str>`, `metric_variant=<one of: MAP|MAP@10|MAP@100|MAP@1000>`, `retrieval_depth=<int>`, `cache_pickle=<path or NONE>`, `cache_mtime=<ISO date or NONE>`.
  - [ ] All 5 rows use the SAME `metric_variant` (otherwise emit warning: cross-row comparison is non-meaningful).
  - [ ] Command: `grep -cE "^row_id=" .omo/evidence/owi-diag-disputed-rows.txt` → 5.

  **QA Scenarios**:

  ```
  Scenario: All five rows found in cached pickles
    Tool: Bash
    Preconditions: T1 complete; experiment_results/ exists; ./data/retrieval_cache/owi/ may exist
    Steps:
      1. For each of the 5 expected MAP values (0.4101, 0.3836, 0.4134, 0.3257, 0.4134), grep them in experiment_results/FINAL_RESULTS.md.
      2. Identify which Experiment ID produced each (BM25-default likely Exp 1, BM25-tuned likely Exp 2, BM25+RM3 likely Exp 8/Exp 20, SPLADE likely Exp 13 or similar, Hybrid Exp 20 'best'). Trace exact origin.
      3. For each, identify the cache pickle name (e.g., bm25_base.pkl, bm25_tuned_rm3_d10_t15_l05.pkl, splade_base.pkl).
      4. Verify metric variant is consistent across all 5 (read run_experiments_optimised.py lines 28 + 1143-1169).
      5. Write structured output with one block per row.
    Expected Result: 5 row blocks; consistent metric variant; cache pickles exist.
    Failure Indicators: Any row not found; metric variants differ across rows.
    Evidence: .omo/evidence/owi-diag-disputed-rows.txt

  Scenario: One of the five disputed MAP values is not in FINAL_RESULTS.md
    Tool: Bash
    Preconditions: Some numbers may be in different result files
    Steps:
      1. grep -rE "0\\.4101|0\\.3836|0\\.4134|0\\.3257" experiment_results/ .omo/ to locate alternative sources.
      2. Document where each was found.
      3. If genuinely missing, emit ANOMALY for that row only and continue with the rest.
    Expected Result: Sources located OR explicit ANOMALY per row.
    Evidence: .omo/evidence/owi-diag-disputed-rows.txt
  ```

  **Commit**: NO.

- [x] 4. Reference baseline check

  **What to do**:
  - Search for any published or course-provided OWI/OWS BM25 baseline MAP numbers. Search at minimum:
    - The papers referenced in `assignment.md` (Hendriksen et al. 2024, Granitzer et al. 2024, Dinzinger et al. 2023) — open-access if available.
    - `feedback.md` — instructor feedback may mention expected baselines.
    - Web search for "Open Web Index BM25 baseline MAP" or "OWS BM25 dev MAP".
    - The `assignment.md` references list itself.
  - For each source: record whether a number was found, what number, what dataset (which OWI split), and the citation.
  - Make an explicit recommendation: which of `{0.04, 0.4101, both wrong, no published baseline}` is closer to the published baseline (if any).

  **Must NOT do**:
  - Treat any unverified blog post or forum as authoritative.
  - Conclude based on a single source — at minimum 3 attempted sources.

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: Research task with judgment about source authority.
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 0 (with T2, T3)
  - **Blocks**: T16 (checkpoint uses this)
  - **Blocked By**: T1

  **References**:

  **Pattern References**:
  - `assignment.md` (References section) — bibliographic anchors.
  - `feedback.md` — instructor commentary.
  - `AGENTS.md` (OWI dataset section) — describes OWI access constraints.

  **API/Type References**: N/A.

  **Test References**: N/A.

  **External References**:
  - Hendriksen et al. 2024 "The Open Web Index" — typically accessible via arXiv.
  - Granitzer et al. 2024 "Impact and development of an Open Web Index" — published in a journal.

  **WHY Each Reference Matters**:
  - The 10× user-vs-colleagues gap is meaningless if neither matches the published baseline. Anchoring against a third reference disambiguates whose number is the outlier.

  **Acceptance Criteria**:
  - [ ] File `.omo/evidence/owi-diag-reference-baselines.md` exists.
  - [ ] File lists ≥3 attempted sources (one per row in a Markdown table).
  - [ ] File ends with explicit `Recommendation: <one of: user-aligned | colleagues-aligned | both-wrong | no-public-baseline>`.
  - [ ] Command: `grep -cE "^\\| " .omo/evidence/owi-diag-reference-baselines.md` → ≥ 4 (3 source rows + header).
  - [ ] Command: `grep -cE "^Recommendation: " .omo/evidence/owi-diag-reference-baselines.md` → 1.

  **QA Scenarios**:

  ```
  Scenario: Public baseline found (e.g., Hendriksen et al. cites BM25 MAP ~ 0.08)
    Tool: Bash (with web fetch via available agent tools, e.g., webfetch on arXiv)
    Preconditions: T1 complete
    Steps:
      1. Fetch arXiv abstract / paper for each of the 3 reference papers.
      2. grep for BM25 / MAP / baseline numbers in fetched content.
      3. Record findings to evidence file in table format.
      4. Recommend: if found baseline ∈ [0.03, 0.06] → "colleagues-aligned"; if ∈ [0.35, 0.5] → "user-aligned"; if elsewhere → "both-wrong" or "no-public-baseline".
    Expected Result: Evidence file with ≥3 source rows + Recommendation line.
    Failure Indicators: Fewer than 3 sources attempted, no Recommendation line.
    Evidence: .omo/evidence/owi-diag-reference-baselines.md

  Scenario: No public baseline found
    Tool: Bash
    Preconditions: All 3 source fetches return no usable number
    Steps:
      1. Record each attempt with "no MAP value found in abstract / introduction" annotation.
      2. Set Recommendation: no-public-baseline.
    Expected Result: Recommendation: no-public-baseline; ≥3 attempts logged.
    Evidence: .omo/evidence/owi-diag-reference-baselines.md
  ```

  **Commit**: NO.

- [x] 5. Build complete diagnostic script (scripts/owi_diagnostics.py)

  **What to do**:
  - Create `scripts/owi_diagnostics.py` with argparse CLI dispatch and the following `--probe` subcommands fully implemented:
    - `qrels-stats` — count topics, count qrels, count distinct judged docs, grade histogram for `owi/dev`.
    - `query-text` — dump first 10 topics with full `text` and `title` fields, count tokens per field.
    - `index-integrity` — list `./data/owi_bm25_index/part_*` and `./data/owi_splade_index/part_*` (if exists), verify `data.properties` in each, sum doc counts, cross-check vs 20,746,181.
    - `cache-inventory` — list `./data/retrieval_cache/owi/*.pkl`, report mtime, size, and most-recent shard mtime in the BM25 index for comparison.
    - `per-query-intersection` — iterate over ALL 5 cached OWI runs identified in T3 (bm25_base, bm25_tuned, bm25_rm3, splade, hybrid). Per system: compute per-topic |top-100 retrieved ∩ judged_docs| and emit a histogram.
    - `per-topic-ap` — iterate over ALL 5 cached OWI runs. Per system: load run + qrels, compute per-topic AP via `ir_measures.iter_calc`, dump per-topic AP, count topics with AP=0, compute BOTH `sum(AP)/N_all_topics` AND `sum(AP)/N_topics_with_results`, identify which one matches the reported MAP for that system. Emit one block per system.
    - `topic-id-types` — load topics frame and qrels frame, print `type()` and a sample value of `qid` column in each.
    - `query-field-content` — sample 10 random topics, print full `text` field with token count; compute mean/median token count across all 28 topics; flag if mean > 30 tokens (verbose-query indicator).
    - `shuffled-qrels` — load qrels, randomly permute the `doc_id` column WITHIN each `qid` so qrels stay topic-bound but point to random docs; rerun BM25 retrieval against original topics; compute MAP; pass threshold: MAP < 0.01.
    - `random-queries` — load topics, replace each topic's `query` field with a random English token bag (e.g., 5 tokens sampled from common stopwords + random nouns from a word list); rerun BM25 retrieval; compute MAP; pass threshold: MAP < 0.01.
  - All subcommands must be **read-only on indices and qrels** (no rebuilding, no caching new artifacts to the canonical cache directory). Use `./data/retrieval_cache/owi/` for reads; write all outputs to `.omo/evidence/owi-diag-*.{txt|csv|json}`.
  - Use shared helpers: `_load_dataset()` (registers OWI via `ir_datasets_owi.register()` then `pt.get_dataset(...)`), `_load_bm25_index()` (multi-shard read), `_write_evidence(name, content)` (writes to `.omo/evidence/owi-diag-{name}.{ext}` with consistent header: probe, timestamp, hypothesis, threshold, observed, verdict).
  - Each subcommand emits a final line: `VERDICT: PASS` or `VERDICT: FAIL` based on its threshold.
  - Provide `--help` showing all subcommands.

  **Must NOT do**:
  - Modify any production code (`run_experiments_optimised.py`, `ir_system.py`, `build_indices.py`, `build_indices_sharding.py`, `ir_datasets_owi.py`).
  - Write to `./data/retrieval_cache/` (cache is read-only for this script).
  - Submit any cluster job (these probes run locally / on a node where indices are accessible).
  - Add new dependencies to `pyproject.toml`. Use only what's already installed.
  - Implement bpref or MAP@k variants in this script — those go in Wave 3b tasks.
  - Implement any probe touching SPLADE indices' content (only `index-integrity` may *list* the SPLADE shards; no SPLADE retrieval).

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: Heavy single-task implementation requiring careful read-only discipline + 10 subcommands.
  - **Skills**: `[]`
    - Skills Evaluated but Omitted: none specifically. PyTerrier patterns are already exercised in `ir_system.py`; use as reference.

  **Parallelization**:
  - **Can Run In Parallel**: NO (must complete before T6–T15)
  - **Parallel Group**: Wave 1 prep (effectively a critical-path task)
  - **Blocks**: T6, T7, T8, T9, T10, T11, T12, T13, T14, T15
  - **Blocked By**: T3 (needs disputed-row info to know which cached pickle to load)

  **References**:

  **Pattern References**:
  - `ir_datasets_owi.py:106` — TrecQrels loader pattern.
  - `ir_datasets_owi.py:67` — ParquetDocs schema (`id AS doc_id`).
  - `run_experiments_optimised.py:217-220` — OWI dataset registration call site.
  - `run_experiments_optimised.py:308-318` — topics loading + query field resolution.
  - `run_experiments_optimised.py:1143-1169` — Experiment 20 pipeline; structure for `pt.Experiment` invocation.
  - `run_experiments_optimised.py:104-125` — cache path / cache load pattern (read-only equivalent for the script).
  - `ir_system.py:62-67` — config constants reference (BM25_K1=0.9 etc. — note: disputed number uses defaults k1=1.2, b=0.75 from Experiment 1).
  - `build_indices_sharding.py:82-111` — sharded index build pattern (read structure of `data/owi_bm25_index/part_N/`).

  **API/Type References**:
  - `pyterrier.IndexFactory.of(path)` — index loading (multi-shard via `+` operator or shard iteration).
  - `pyterrier.BatchRetrieve` — BM25 retrieval transformer.
  - `ir_measures.iter_calc(metrics, qrels, run)` — per-query metric computation; supports per-query breakdowns.
  - `pyterrier.measures.MAP` — wraps `ir_measures.AP`.

  **Test References**: N/A (no test infra).

  **External References**:
  - PyTerrier docs: https://pyterrier.readthedocs.io/en/latest/terrier-retrieval.html — BatchRetrieve config.
  - `ir_measures` docs: https://ir-measur.es/en/latest/api.html#iter-calc — per-query iter_calc API.

  **WHY Each Reference Matters**:
  - The script must mirror how the production pipeline loads OWI (so probe results compare apples-to-apples). Every reference above is a production-side touch point the script must match.
  - Experiment 20 (1143-1169) is the canonical pattern for `pt.Experiment` invocation that the negative controls (`shuffled-qrels`, `random-queries`) must replicate.

  **Acceptance Criteria**:
  - [ ] File `scripts/owi_diagnostics.py` exists.
  - [ ] Command: `python -m py_compile scripts/owi_diagnostics.py` → exit 0.
  - [ ] Command: `python scripts/owi_diagnostics.py --help` → exit 0, output contains all 10 subcommand names.
  - [ ] Command: `python scripts/owi_diagnostics.py --probe qrels-stats --dry-run` (or equivalent no-op flag) → exit 0 without performing heavy work.
  - [ ] Command: `git diff --name-only HEAD -- run_experiments_optimised.py ir_system.py build_indices.py build_indices_sharding.py ir_datasets_owi.py` → empty (no edits to production code).
  - [ ] Code review: script contains the string `read-only` or equivalent comment near the top stating the no-write invariant.

  **QA Scenarios**:

  ```
  Scenario: Script compiles and exposes all subcommands
    Tool: Bash
    Preconditions: scripts/owi_diagnostics.py written
    Steps:
      1. python -m py_compile scripts/owi_diagnostics.py
      2. python scripts/owi_diagnostics.py --help 2>&1 | tee .omo/evidence/owi-diag-script-help.txt
      3. for p in qrels-stats query-text index-integrity cache-inventory per-query-intersection per-topic-ap topic-id-types query-field-content shuffled-qrels random-queries; do grep -q -- "$p" .omo/evidence/owi-diag-script-help.txt || echo "MISSING: $p"; done
    Expected Result: Step 1 exits 0; Step 2 output lists all 10 subcommands; Step 3 prints no MISSING lines.
    Failure Indicators: Compile error; subcommand missing from --help.
    Evidence: .omo/evidence/owi-diag-script-help.txt

  Scenario: Script does NOT touch production code
    Tool: Bash
    Preconditions: T5 implementation complete
    Steps:
      1. git diff --name-only -- run_experiments_optimised.py ir_system.py build_indices.py build_indices_sharding.py ir_datasets_owi.py
    Expected Result: empty output.
    Failure Indicators: any file listed.
    Evidence: command output recorded in .omo/evidence/owi-diag-script-readonly-check.txt
  ```

  **Commit**: OPTIONAL — `chore(owi): add diagnostic probe script` if user wants the script tracked. Otherwise leave uncommitted; it's a one-off investigation artifact.

- [~] 6. Run qrels-stats probe

  **What to do**:
  - Execute: `python scripts/owi_diagnostics.py --probe qrels-stats > .omo/evidence/owi-diag-qrels-stats.txt 2>&1`.
  - Verify the evidence file contains: total topic count, total qrel count, distinct judged-doc count, grade histogram (e.g., `grade=0: N0, grade=1: N1, grade=2: N2`).
  - Cross-check counts against the dataset claim in user's reported results: 28 topics, ~47 qrels/topic (so ≈ 1,316 total).
  - Set verdict: PASS if counts match the claim within 1% AND grade histogram is consistent (e.g., not all qrels are grade=0).

  **Must NOT do**:
  - Modify the diagnostic script.
  - Skip the verdict line.

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Single command + threshold check.
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 1 (with T7–T13)
  - **Blocks**: T16
  - **Blocked By**: T5

  **References**:

  **Pattern References**:
  - `scripts/owi_diagnostics.py --probe qrels-stats` — created in T5.
  - `ir_datasets_owi.py:106` — qrels loader.

  **API/Type References**:
  - `ir_datasets.load("owi/dev").qrels_iter()` — yields `TrecQrel` named tuples.

  **Test References**: N/A.

  **External References**: None.

  **WHY Each Reference Matters**:
  - The qrels iterator is the only authoritative source for what the eval pipeline actually uses; counting from raw parquet would not match if the loader filters.

  **Acceptance Criteria**:
  - [ ] File `.omo/evidence/owi-diag-qrels-stats.txt` exists.
  - [ ] Command: `grep -E "^topics=[0-9]+" .omo/evidence/owi-diag-qrels-stats.txt` → exit 0.
  - [ ] Command: `grep -E "^qrels=[0-9]+" .omo/evidence/owi-diag-qrels-stats.txt` → exit 0.
  - [ ] Command: `grep -E "^judged_docs=[0-9]+" .omo/evidence/owi-diag-qrels-stats.txt` → exit 0.
  - [ ] Command: `grep -E "^grade_histogram=" .omo/evidence/owi-diag-qrels-stats.txt` → exit 0.
  - [ ] Command: `grep -E "^VERDICT: (PASS|FAIL)" .omo/evidence/owi-diag-qrels-stats.txt` → exit 0.

  **QA Scenarios**:

  ```
  Scenario: Counts match expected (~28 topics, ~1300 qrels)
    Tool: Bash
    Preconditions: T5 complete; OWI accessible
    Steps:
      1. python scripts/owi_diagnostics.py --probe qrels-stats > .omo/evidence/owi-diag-qrels-stats.txt 2>&1
      2. topics=$(grep -E "^topics=" .omo/evidence/owi-diag-qrels-stats.txt | cut -d= -f2)
      3. qrels=$(grep -E "^qrels=" .omo/evidence/owi-diag-qrels-stats.txt | cut -d= -f2)
      4. Verify: 27 ≤ topics ≤ 29 AND 1200 ≤ qrels ≤ 1500.
    Expected Result: Both conditions hold; VERDICT: PASS line present.
    Failure Indicators: Topics ≠ ~28 OR qrels ≠ ~1300 OR all grades = 0 → strong signal of a qrels-loading bug.
    Evidence: .omo/evidence/owi-diag-qrels-stats.txt

  Scenario: Qrels count dramatically wrong (e.g., 13,000 or 130)
    Tool: Bash
    Preconditions: Probe ran but counts disagree by >10%
    Steps:
      1. Mark VERDICT: FAIL in the evidence file (script should do this automatically).
      2. Record in `.omo/evidence/owi-diag-runlog.txt`: "T6 FAILED — qrels count anomaly. Candidate hypothesis: wrong qrels file loaded."
    Expected Result: Failure is flagged for T16 (checkpoint) to consider.
    Evidence: .omo/evidence/owi-diag-qrels-stats.txt, .omo/evidence/owi-diag-runlog.txt
  ```

  **Commit**: NO.

- [~] 7. Run query-text-inspection probe (H21)

  **What to do**:
  - Execute: `python scripts/owi_diagnostics.py --probe query-text > .omo/evidence/owi-diag-query-text.txt 2>&1`.
  - Probe output must include: first 10 topics with full `text` and `title` field contents side-by-side, token count per field, and aggregate stats (mean/median tokens for `text`).
  - Verdict: PASS if `text` field is non-empty, reasonable English, and token-count median ≤ 20 (typical short query). FAIL if `text` contains paragraphs (median > 30 tokens — strong indicator that "text" is actually a description/narrative field, not a short query) — flag as candidate H21 evidence.

  **Must NOT do**:
  - Modify the diagnostic script.
  - Treat any single anomalous topic as conclusive — verdict uses aggregate stats.

  **Recommended Agent Profile**:
  - **Category**: `quick`
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: YES (Wave 1 with T6, T8–T13)
  - **Blocks**: T16
  - **Blocked By**: T5

  **References**:
  - **Pattern**: `run_experiments_optimised.py:308-318` — query field resolution logic (the actual production-side decision about which field to use).
  - **Pattern**: `ir_datasets_owi.py` — OWIQuery NamedTuple schema (must show whether `text` and `title` are separate fields).
  - **External**: `ir_datasets` topic-fields convention — https://ir-datasets.com/python.html#queries-iter
  - **WHY**: AGENTS.md states `text` is the OWI query field, but doesn't specify whether `text` is a short keyword query (like Robust04 `title`) or a verbose description. A 10× MAP gap is plausibly explained by us using a verbose `text` while colleagues use a short `title`.

  **Acceptance Criteria**:
  - [ ] File `.omo/evidence/owi-diag-query-text.txt` exists.
  - [ ] `grep -E "^topic_id=" .omo/evidence/owi-diag-query-text.txt | wc -l` → ≥ 10.
  - [ ] `grep -E "^mean_tokens_text=[0-9.]+" .omo/evidence/owi-diag-query-text.txt` → exit 0.
  - [ ] `grep -E "^median_tokens_text=[0-9.]+" .omo/evidence/owi-diag-query-text.txt` → exit 0.
  - [ ] `grep -E "^VERDICT: (PASS|FAIL)" .omo/evidence/owi-diag-query-text.txt` → exit 0.

  **QA Scenarios**:

  ```
  Scenario: text field is short keywords (~3-10 tokens)
    Tool: Bash
    Preconditions: T5 complete
    Steps:
      1. python scripts/owi_diagnostics.py --probe query-text > .omo/evidence/owi-diag-query-text.txt 2>&1
      2. Verify median_tokens_text ≤ 20 and VERDICT: PASS.
    Expected Result: PASS; not the cause of the 10× gap.
    Evidence: .omo/evidence/owi-diag-query-text.txt

  Scenario: text field is verbose (>30 token median) — candidate H21
    Tool: Bash
    Preconditions: Probe ran with verbose results
    Steps:
      1. Probe emits VERDICT: FAIL.
      2. Update .omo/evidence/owi-diag-runlog.txt with "T7 FAIL: text is verbose; consider H21 alternative branch — colleagues may use a different (shorter) query field."
    Expected Result: Failure flagged for T16.
    Evidence: .omo/evidence/owi-diag-query-text.txt, runlog
  ```

  **Commit**: NO.

- [x] 8. Run index-integrity probe (H12)

  **What to do**:
  - Execute: `python scripts/owi_diagnostics.py --probe index-integrity > .omo/evidence/owi-diag-index-integrity.txt 2>&1`.
  - Probe lists `./data/owi_bm25_index/part_*/` directories, verifies `data.properties` exists in each, parses the doc count from each shard's properties file, sums across all shards.
  - Verdict: PASS if exactly 30 shards present AND each has `data.properties` AND total doc count is within 1% of 20,746,181. FAIL otherwise — H12 candidate.

  **Must NOT do**:
  - Rebuild or repair any shard. Strictly read-only.
  - Open the index for retrieval (just inspect properties files).

  **Recommended Agent Profile**:
  - **Category**: `quick`
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: YES (Wave 1)
  - **Blocks**: T16
  - **Blocked By**: T5

  **References**:
  - **Pattern**: `run_experiments_optimised.py` — `load_sharded_index()` function (per AGENTS.md, iterates `part_0..part_49`).
  - **Pattern**: `build_indices_sharding.py` — sharded build output structure.
  - **External**: PyTerrier shard format — each shard has a `data.properties` Terrier metadata file.
  - **WHY**: H12 is one of Metis's highest-prior hypotheses for silent 10× inflation. If 25 of 30 SLURM array jobs succeeded and the loader silently iterates `os.listdir`, the effective corpus is reduced while qrels remain full — directly inflating precision metrics.

  **Acceptance Criteria**:
  - [ ] File `.omo/evidence/owi-diag-index-integrity.txt` exists.
  - [ ] `grep -E "^shard_count=[0-9]+" .omo/evidence/owi-diag-index-integrity.txt` → exit 0.
  - [ ] `grep -E "^total_docs=[0-9]+" .omo/evidence/owi-diag-index-integrity.txt` → exit 0.
  - [ ] `grep -E "^missing_properties=[0-9]+" .omo/evidence/owi-diag-index-integrity.txt` → exit 0.
  - [ ] `grep -E "^VERDICT: (PASS|FAIL)" .omo/evidence/owi-diag-index-integrity.txt` → exit 0.

  **QA Scenarios**:

  ```
  Scenario: All 30 shards present
    Tool: Bash
    Preconditions: T5 complete; ./data/owi_bm25_index/ exists
    Steps:
      1. python scripts/owi_diagnostics.py --probe index-integrity > .omo/evidence/owi-diag-index-integrity.txt 2>&1
      2. Confirm shard_count=30, missing_properties=0, total_docs within [20.5M, 21M], VERDICT: PASS.
    Expected Result: PASS; H12 ruled out.
    Evidence: .omo/evidence/owi-diag-index-integrity.txt

  Scenario: Only 25 shards present (smoking gun for H12)
    Tool: Bash
    Preconditions: SLURM array partially failed; some part_N dirs missing
    Steps:
      1. Probe emits shard_count=25, missing_properties=0, total_docs ≈ 17M (~83% of expected), VERDICT: FAIL.
      2. Update runlog: "T8 FAIL — only 25 of 30 shards present. STRONG CANDIDATE for 10× inflation. T16 should branch to 3a."
    Expected Result: Smoking gun documented; T16 has a concrete bug to confirm.
    Evidence: .omo/evidence/owi-diag-index-integrity.txt, runlog

  Scenario: Index directory missing entirely (project not built locally)
    Tool: Bash
    Preconditions: User running this from a machine without indices
    Steps:
      1. Probe detects ./data/owi_bm25_index/ does not exist.
      2. Emit VERDICT: ERROR with message "OWI BM25 index not present at expected path; investigation cannot proceed locally — requires running on a node where the index is accessible."
      3. Update runlog with this fact.
    Expected Result: Clear error; user advised to run probes on csedu cluster nodes.
    Evidence: .omo/evidence/owi-diag-index-integrity.txt
  ```

  **Commit**: NO.

- [x] 9. Run cache-inventory probe (H18)

  **What to do**:
  - Execute: `python scripts/owi_diagnostics.py --probe cache-inventory > .omo/evidence/owi-diag-cache-inventory.txt 2>&1`.
  - Probe lists every file under `./data/retrieval_cache/owi/`, reports mtime + size for each, and reports the most-recent mtime among `./data/owi_bm25_index/part_*/data.properties` files (the "index build time").
  - Verdict: PASS if every cache file mtime > most-recent shard mtime (i.e., cache is fresh relative to index). FAIL if any cache file is older than the index — candidate H18 (cache poisoning).

  **Must NOT do**:
  - Delete cache files. Read-only.
  - Modify mtimes (no `touch`).

  **Recommended Agent Profile**:
  - **Category**: `quick`
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: YES (Wave 1)
  - **Blocks**: T16
  - **Blocked By**: T5

  **References**:
  - **Pattern**: `run_experiments_optimised.py:108-125` — `get_cached(name, compute_fn)` cache load logic; loads from disk if path exists, never re-validates against index.
  - **Pattern**: `run_experiments_optimised.py:213` — cache dir construction (`./data/retrieval_cache/<index_prefix>/`).
  - **WHY**: If the OWI BM25 cache file was written from an intermediate buggy build (e.g., before all 30 shards were complete), the runner will serve stale results without ever re-validating. This is one of the few mechanisms that produces silent-but-stable wrong numbers.

  **Acceptance Criteria**:
  - [ ] File `.omo/evidence/owi-diag-cache-inventory.txt` exists.
  - [ ] Contains lines per cache file: `cache_file=<path> mtime=<ISO> size=<bytes>`.
  - [ ] Contains line: `latest_shard_mtime=<ISO>`.
  - [ ] `grep -E "^VERDICT: (PASS|FAIL)" .omo/evidence/owi-diag-cache-inventory.txt` → exit 0.

  **QA Scenarios**:

  ```
  Scenario: Cache files all fresher than index
    Tool: Bash
    Preconditions: T5 complete; ./data/retrieval_cache/owi/ exists
    Steps:
      1. python scripts/owi_diagnostics.py --probe cache-inventory > .omo/evidence/owi-diag-cache-inventory.txt 2>&1
      2. Verify VERDICT: PASS in evidence file.
    Expected Result: PASS; H18 ruled out.
    Evidence: .omo/evidence/owi-diag-cache-inventory.txt

  Scenario: bm25_base.pkl predates latest shard mtime by >1 day
    Tool: Bash
    Preconditions: Shards were rebuilt after the cache was created
    Steps:
      1. Probe detects bm25_base.pkl is older than the latest part_N rebuild.
      2. Emit VERDICT: FAIL; runlog: "T9 FAIL — bm25_base.pkl predates index by N days. STRONG CANDIDATE for H18."
    Expected Result: Smoking gun for cache staleness; T16 should branch toward Wave 4 cache invalidation.
    Evidence: .omo/evidence/owi-diag-cache-inventory.txt, runlog

  Scenario: No cache directory exists yet
    Tool: Bash
    Preconditions: First-time run, cache hasn't been populated
    Steps:
      1. Probe emits VERDICT: N/A with explanation that cache is empty so no staleness risk.
    Expected Result: N/A verdict, treated as PASS-equivalent for checkpoint purposes.
    Evidence: .omo/evidence/owi-diag-cache-inventory.txt
  ```

  **Commit**: NO.

- [~] 10. Run per-query-intersection probe (H9 expanded)

  **What to do**:
  - Execute: `python scripts/owi_diagnostics.py --probe per-query-intersection > .omo/evidence/owi-diag-per-query-intersection.txt 2>&1`.
  - Probe: load cached `bm25_base.pkl` (path from T3), load OWI qrels, for each of the 28 topics compute |retrieved_top100 ∩ judged_docs|, emit histogram + median + min + max.
  - Verdict: PASS if median ≥ 2 AND no topic has 0 intersection (well-aligned with pool, plausible MAP). FAIL if median is 0 (judging not touching our top results — would mean MAP should be near 0, contradicting reported 0.4101 → indicates eval bug or data leak).

  **Must NOT do**:
  - Recompute retrieval; use cached pickle.
  - Sort or filter qrels in unintended ways.

  **Recommended Agent Profile**:
  - **Category**: `quick`
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: YES (Wave 1)
  - **Blocks**: T16
  - **Blocked By**: T5

  **References**:
  - **Pattern**: `run_experiments_optimised.py:108-125` — cache load.
  - **Pattern**: `run_experiments_optimised.py:319` — `_qrels = _dataset.get_qrels()`.
  - **WHY**: Cross-checks that the retrieved doc-ids and qrels doc-ids are in the same namespace. Doc-id namespace mismatch would silently give MAP=0 (not 0.41), but the converse — overly-high intersection — confirms the pool/retriever alignment that pool bias predicts.

  **Acceptance Criteria**:
  - [ ] File `.omo/evidence/owi-diag-per-query-intersection.txt` exists.
  - [ ] Contains lines: `topic_id=<id> intersection_count=<int>` for each of 28 topics.
  - [ ] Contains summary: `median_intersection=<int>`, `min_intersection=<int>`, `max_intersection=<int>`.
  - [ ] `grep -E "^VERDICT: (PASS|FAIL)" .omo/evidence/owi-diag-per-query-intersection.txt` → exit 0.

  **QA Scenarios**:

  ```
  Scenario: Median intersection ≈ 30 (most pool docs recalled in top-100; explains 0.41 MAP via pool bias)
    Tool: Bash
    Preconditions: T5 complete; cached bm25_base.pkl exists
    Steps:
      1. python scripts/owi_diagnostics.py --probe per-query-intersection > .omo/evidence/owi-diag-per-query-intersection.txt 2>&1
      2. Verify median_intersection ≥ 20; VERDICT: PASS.
    Expected Result: PASS; supports pool-bias explanation, no bug.
    Evidence: .omo/evidence/owi-diag-per-query-intersection.txt

  Scenario: Median intersection = 0 (top-100 never overlaps with qrels)
    Tool: Bash
    Preconditions: doc-id mismatch or wrong index
    Steps:
      1. Probe emits median=0; VERDICT: FAIL.
      2. Runlog: "T10 FAIL — doc-id mismatch between retrieval and qrels. STRONG BUG CANDIDATE."
    Expected Result: Critical bug confirmed; T16 branches to 3a.
    Evidence: .omo/evidence/owi-diag-per-query-intersection.txt, runlog
  ```

  **Commit**: NO.

- [~] 11. Run per-topic-AP-distribution probe across all 5 systems (H11 — HIGHEST PRIOR for 10× inflation)

  **What to do**:
  - Execute: `python scripts/owi_diagnostics.py --probe per-topic-ap > .omo/evidence/owi-diag-per-topic-ap.txt 2>&1`.
  - Probe iterates over all 5 cached runs (from T3 evidence): `bm25_base.pkl`, `bm25_tuned*.pkl`, `bm25_tuned_rm3*.pkl`, `splade_base.pkl`, plus the hybrid (fused via _fuse() if not pre-cached). For each: load run + qrels, use `ir_measures.iter_calc` per-query, compute AP per topic.
  - Critically per system: compute and print BOTH `sum(AP) / N_topics_with_results` AND `sum(AP) / N_all_topics_in_qrels`, then identify which one matches the row's reported MAP from T3.
  - Verdict: PASS if for all 5 systems both averaging methods give ≈ the reported MAP (averaging method doesn't matter). FAIL if for ANY system `sum/N_all` ≈ colleagues' magnitude AND `sum/N_with_results` ≈ this project's reported MAP — H11 confirmed as the shared mechanism.

  **Must NOT do**:
  - Recompute retrieval; use cached pickles.
  - Drop topics with AP=0.
  - Skip any of the 5 systems.

  **Recommended Agent Profile**:
  - **Category**: `quick`
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: YES (Wave 1)
  - **Blocks**: T16
  - **Blocked By**: T5

  **References**:
  - **Pattern**: `run_experiments_optimised.py:1143-1169` — `pt.Experiment` invocation; we need to verify the per-topic averaging matches.
  - **Pattern**: `.venv/lib/python3.10/site-packages/pyterrier/_evaluation/_execution.py:170-176` — `_ir_measures_to_dict` aggregation; check `num_q` parameter handling.
  - **API**: `ir_measures.iter_calc(metrics, qrels, run)` — yields per-query measure values; the aggregator decides averaging.
  - **External**: `pt.Experiment` source — verify `perquery=False` aggregation path; if PyTerrier silently drops empty-result topics, this probe will surface it.
  - **WHY**: Metis identified this as the single highest-prior hypothesis for silent 10× inflation. If pt.Experiment averages over only topics-with-results, and our system fails on the hardest topics (the ones colleagues also struggle with), our reported MAP is inflated by the omission. Colleagues' system may not omit, giving the true lower MAP.

  **Acceptance Criteria**:
  - [ ] File `.omo/evidence/owi-diag-per-topic-ap.txt` exists.
  - [ ] Contains a block per system (5 blocks for: bm25_default, bm25_tuned, bm25_rm3, splade, hybrid).
  - [ ] Each block contains: `system=<id>`, per-topic `topic_id=<id> ap=<float>` lines, `mean_ap_with_results=<float>`, `mean_ap_all_topics=<float>`, `N_topics_with_results=<int>`, `N_all_topics=<int>`, `matches_reported=<which_average or neither>`.
  - [ ] `grep -cE "^system=" .omo/evidence/owi-diag-per-topic-ap.txt` → 5.
  - [ ] `grep -E "^VERDICT: (PASS|FAIL)" .omo/evidence/owi-diag-per-topic-ap.txt` → exit 0 (one final aggregate verdict).

  **QA Scenarios**:

  ```
  Scenario: Both averages match reported MAP across all 5 systems (averaging method doesn't matter)
    Tool: Bash
    Preconditions: T5 complete; all 5 cached pickles exist (or hybrid computed on-the-fly)
    Steps:
      1. python scripts/owi_diagnostics.py --probe per-topic-ap > .omo/evidence/owi-diag-per-topic-ap.txt 2>&1
      2. For each system, verify mean_ap_with_results ≈ reported MAP AND mean_ap_all_topics ≈ reported MAP (within 0.005).
    Expected Result: VERDICT: PASS; H11 ruled out as 10× cause for any system.
    Evidence: .omo/evidence/owi-diag-per-topic-ap.txt

  Scenario: For ALL 5 systems, mean_ap_with_results ≈ reported and mean_ap_all_topics ≈ reported / 10 (smoking gun for shared H11 bug)
    Tool: Bash
    Preconditions: Pipeline silently drops empty-result topics for all evaluators
    Steps:
      1. Probe emits per-system: mean_ap_with_results matches the project's reported number; mean_ap_all_topics ≈ 10× lower (matches colleagues' magnitude).
      2. For all 5: matches_reported=with_results (H11 CONFIRMED uniformly).
      3. Emit aggregate VERDICT: FAIL with detailed message.
      4. Runlog: "T11 FAIL — H11 CONFIRMED across all 5 OWI systems. Reported MAPs are sum(AP)/N_with_results; TREC-canonical sum(AP)/N_all gives ≈10× lower numbers matching colleagues. Single shared bug explains the entire pattern. T16 → 3a; fix is to change averaging."
    Expected Result: Single shared bug confirmed; investigation converges fast.
    Evidence: .omo/evidence/owi-diag-per-topic-ap.txt, runlog

  Scenario: Mixed — H11 confirmed for some but not all systems
    Tool: Bash
    Preconditions: Different pt.Experiment invocations might behave differently
    Steps:
      1. Probe emits e.g., BM25 family confirms H11 but SPLADE doesn't.
      2. Note as PARTIAL in runlog; T16 may still branch to 3a with reduced confidence.
    Expected Result: Partial confirmation; further probes needed.
    Evidence: .omo/evidence/owi-diag-per-topic-ap.txt, runlog
  ```

  **Commit**: NO.

- [~] 12. Run topic-id-type-match probe (H14)

  **What to do**:
  - Execute: `python scripts/owi_diagnostics.py --probe topic-id-types > .omo/evidence/owi-diag-topic-id-types.txt 2>&1`.
  - Probe: load topics frame (via `_dataset.get_topics()`) and qrels frame (via `_dataset.get_qrels()`); print `type(topics.qid.iloc[0])`, `type(qrels.qid.iloc[0])`, sample values, and whether the intersection of unique qids is non-empty.
  - Verdict: PASS if types match (both str or both int) AND intersection covers all topics. FAIL if type mismatch (e.g., topics has str, qrels has int) — H14 confirmed.

  **Must NOT do**:
  - Convert types silently. Probe diagnoses, doesn't fix.

  **Recommended Agent Profile**:
  - **Category**: `quick`
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: YES (Wave 1)
  - **Blocks**: T16
  - **Blocked By**: T5

  **References**:
  - **Pattern**: `run_experiments_optimised.py:308-319` — topics + qrels load.
  - **Pattern**: `.venv/lib/python3.10/site-packages/pyterrier/_evaluation/_experiment.py:241-244` — `filter_by_topics=True` inner-joins on qid; type mismatch would silently produce empty/partial result.
  - **WHY**: H14 is one of Metis's bug-class hypotheses for silent inflation. PyTerrier's pandas merge on `qid` is type-strict; if topics emit `str("100")` and qrels emit `int(100)`, the inner-join silently drops all rows and only topics-with-results-and-qrels-of-matching-type survive into averaging. This is structurally similar to H11.

  **Acceptance Criteria**:
  - [ ] File `.omo/evidence/owi-diag-topic-id-types.txt` exists.
  - [ ] Contains: `topics_qid_type=<type>`, `qrels_qid_type=<type>`, `topics_sample=<value>`, `qrels_sample=<value>`, `intersection_size=<int>`, `topics_total=<int>`, `qrels_topics_total=<int>`.
  - [ ] `grep -E "^VERDICT: (PASS|FAIL)" .omo/evidence/owi-diag-topic-id-types.txt` → exit 0.

  **QA Scenarios**:

  ```
  Scenario: Types match (both str or both int)
    Tool: Bash
    Preconditions: T5 complete
    Steps:
      1. python scripts/owi_diagnostics.py --probe topic-id-types > .omo/evidence/owi-diag-topic-id-types.txt 2>&1
      2. Verify types equal AND intersection_size == topics_total == qrels_topics_total.
    Expected Result: VERDICT: PASS; H14 ruled out.
    Evidence: .omo/evidence/owi-diag-topic-id-types.txt

  Scenario: Type mismatch (topics: str, qrels: int)
    Tool: Bash
    Preconditions: Loader inconsistency
    Steps:
      1. Probe emits topics_qid_type=<class 'str'>, qrels_qid_type=<class 'int'>, intersection_size=0.
      2. VERDICT: FAIL. Runlog: "T12 FAIL — topic-id type mismatch. Inner-join silently drops all rows. STRONG BUG CANDIDATE for H14."
    Expected Result: H14 confirmed; T16 to 3a.
    Evidence: .omo/evidence/owi-diag-topic-id-types.txt, runlog
  ```

  **Commit**: NO.

- [~] 13. Run query-field-content aggregate probe (H21 aggregate)

  **What to do**:
  - Execute: `python scripts/owi_diagnostics.py --probe query-field-content > .omo/evidence/owi-diag-query-field-content.txt 2>&1`.
  - Probe computes across ALL 28 topics: mean/median/min/max token count for `text` field; also for `title` if present.
  - Verdict: PASS if median tokens for `text` ≤ 15 (typical short query). FAIL if median > 30 (verbose field — supports H21 as candidate explanation for 10× gap if colleagues use a shorter field).
  - This is the aggregate counterpart to T7's spot-inspection; both must agree.

  **Must NOT do**:
  - Modify the script.
  - Skip topics with empty `text` — flag them instead.

  **Recommended Agent Profile**:
  - **Category**: `quick`
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: YES (Wave 1)
  - **Blocks**: T16
  - **Blocked By**: T5

  **References**:
  - **Pattern**: same as T7. Statistical complement to qualitative inspection.
  - **WHY**: A median tokens > 30 means `text` is essentially a description/narrative — using that as a query through BM25 will match much more aggressively against documents than a short keyword query. If colleagues use a different field (e.g., `title`), they're effectively running a different system. This probe quantifies that exact difference.

  **Acceptance Criteria**:
  - [ ] File `.omo/evidence/owi-diag-query-field-content.txt` exists.
  - [ ] Contains: `mean_tokens_text=<float>`, `median_tokens_text=<int>`, `min_tokens_text=<int>`, `max_tokens_text=<int>`, `N_topics_empty_text=<int>`.
  - [ ] `grep -E "^VERDICT: (PASS|FAIL)" .omo/evidence/owi-diag-query-field-content.txt` → exit 0.

  **QA Scenarios**:

  ```
  Scenario: text field median ≤ 15 tokens (short queries)
    Tool: Bash
    Preconditions: T5 complete
    Steps:
      1. python scripts/owi_diagnostics.py --probe query-field-content > .omo/evidence/owi-diag-query-field-content.txt 2>&1
    Expected Result: VERDICT: PASS; H21 not the cause.
    Evidence: .omo/evidence/owi-diag-query-field-content.txt

  Scenario: text median = 50 tokens (verbose; consistent with H21)
    Tool: Bash
    Preconditions: text field actually contains a paragraph description
    Steps:
      1. Probe emits median_tokens_text=50, VERDICT: FAIL.
      2. Runlog: "T13 FAIL — `text` is verbose (median 50 tokens). H21 candidate: colleagues may use a shorter field like `title`. T16 should consider as methodology-difference (outcome B) if no internal bug found."
    Expected Result: H21 confirmed as candidate for outcome B; not necessarily a bug.
    Evidence: .omo/evidence/owi-diag-query-field-content.txt, runlog
  ```

  **Commit**: NO.

- [~] 14. Run shuffled-qrels negative control (unconditional)

  **What to do**:
  - Execute: `python scripts/owi_diagnostics.py --probe shuffled-qrels > .omo/evidence/owi-diag-shuffled-qrels.txt 2>&1`.
  - Probe permutes the `doc_id` column within each `qid` (so qrels remain bound to topics but point to random docs from the qrels pool). Re-evaluates BM25-default against shuffled qrels. Records MAP.
  - Verdict: PASS if MAP < 0.01 (eval pipeline correctly produces near-zero MAP when qrels are randomized). FAIL if MAP ≥ 0.01 — eval pipeline is broken in an inflationary way that produces non-trivial MAP even on random qrels.
  - Must be deterministic: use a fixed random seed (e.g., 42) so the probe is reproducible.

  **Must NOT do**:
  - Skip this control even if Wave 1 finds a smoking gun. Negative controls are unconditional.
  - Use a non-deterministic shuffle.

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: Requires understanding the eval pipeline well enough to verify the shuffle preserves structural validity (same topics, same number of qrels per topic, just different doc-ids).
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: YES (Wave 2 with T15)
  - **Blocks**: T16
  - **Blocked By**: T6, T7, T8, T9, T10, T11, T12, T13 (Wave 1 must complete first — gate ensures we don't run the more expensive Wave 2 if Wave 1 found something dispositive; orchestrator may relax this if Wave 1 evidence is favorable)

  **References**:
  - **Pattern**: `run_experiments_optimised.py:1143-1169` — same `pt.Experiment` invocation pattern.
  - **Pattern**: `numpy.random.default_rng(seed=42).permutation(...)` — deterministic shuffling.
  - **WHY**: If MAP is non-zero after shuffling qrels, the eval pipeline is fundamentally broken in a way that would inflate metrics regardless of retrieval quality. This is the cheapest, strongest negative control.

  **Acceptance Criteria**:
  - [ ] File `.omo/evidence/owi-diag-shuffled-qrels.txt` exists.
  - [ ] Contains: `shuffle_seed=42`, `shuffled_MAP=<float>`, `threshold=0.01`.
  - [ ] `grep -E "^VERDICT: (PASS|FAIL)" .omo/evidence/owi-diag-shuffled-qrels.txt` → exit 0.

  **QA Scenarios**:

  ```
  Scenario: Shuffled MAP < 0.01 (eval pipeline OK)
    Tool: Bash
    Preconditions: T5 complete, Wave 1 complete
    Steps:
      1. python scripts/owi_diagnostics.py --probe shuffled-qrels > .omo/evidence/owi-diag-shuffled-qrels.txt 2>&1
      2. Verify shuffled_MAP < 0.01 and VERDICT: PASS.
    Expected Result: PASS; eval pipeline is sound, no structural bug.
    Evidence: .omo/evidence/owi-diag-shuffled-qrels.txt

  Scenario: Shuffled MAP ≈ 0.4 (eval pipeline produces high MAP from random qrels — CATASTROPHIC bug)
    Tool: Bash
    Preconditions: Eval pipeline somehow ignores qrels content
    Steps:
      1. Probe emits shuffled_MAP=0.4, VERDICT: FAIL.
      2. Runlog: "T14 FAIL — eval pipeline gives MAP=0.4 on random qrels. CATASTROPHIC: investigation must halt all other probes and converge on this as the bug."
    Expected Result: T16 forced to outcome (A) branch with the eval pipeline as the bug class.
    Evidence: .omo/evidence/owi-diag-shuffled-qrels.txt, runlog
  ```

  **Commit**: NO.

- [~] 15. Run random-queries negative control (unconditional)

  **What to do**:
  - Execute: `python scripts/owi_diagnostics.py --probe random-queries > .omo/evidence/owi-diag-random-queries.txt 2>&1`.
  - Probe replaces each topic's query content with a 5-token random sample from a generic English word list (e.g., `["the", "and", "of", "in", "to"]` mixed with random words). Re-runs BM25 retrieval, evaluates against the real qrels, records MAP.
  - Verdict: PASS if MAP < 0.01 (random queries cannot meaningfully retrieve relevant docs). FAIL if MAP ≥ 0.01 — query path is broken (e.g., queries are being ignored, retrieval is somehow seeing qrels).
  - Deterministic: fixed seed (42).

  **Must NOT do**:
  - Skip this control.
  - Cache the result (this should run fresh each time the probe is invoked).

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: Same as T14.
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: YES (Wave 2 with T14)
  - **Blocks**: T16
  - **Blocked By**: Wave 1 complete

  **References**:
  - **Pattern**: `run_experiments_optimised.py:1143-1169` — eval invocation.
  - **WHY**: Pairs with T14: T14 randomizes qrels (eval-side test); T15 randomizes queries (retrieval-side test). Both should drive MAP toward zero. If either fails, that side of the pipeline is broken.

  **Acceptance Criteria**:
  - [ ] File `.omo/evidence/owi-diag-random-queries.txt` exists.
  - [ ] Contains: `random_seed=42`, `random_MAP=<float>`, `threshold=0.01`.
  - [ ] `grep -E "^VERDICT: (PASS|FAIL)" .omo/evidence/owi-diag-random-queries.txt` → exit 0.

  **QA Scenarios**:

  ```
  Scenario: Random-query MAP < 0.01
    Tool: Bash
    Preconditions: T5 + Wave 1 complete
    Steps:
      1. python scripts/owi_diagnostics.py --probe random-queries > .omo/evidence/owi-diag-random-queries.txt 2>&1
      2. Verify VERDICT: PASS.
    Expected Result: PASS; retrieval path is sound.
    Evidence: .omo/evidence/owi-diag-random-queries.txt

  Scenario: Random-query MAP ≈ 0.4
    Tool: Bash
    Preconditions: Retrieval is somehow not using the query field
    Steps:
      1. Probe emits VERDICT: FAIL.
      2. Runlog: "T15 FAIL — MAP=0.4 even on random queries. Retrieval is not using the query field. CATASTROPHIC bug; T16 must converge to outcome (A) with this as the bug."
    Expected Result: Smoking gun in retrieval path.
    Evidence: .omo/evidence/owi-diag-random-queries.txt, runlog
  ```

  **Commit**: NO.

- [x] 16. Post-Wave-2 checkpoint — branch decision

  **What to do**:
  - Read all 10 evidence files in `.omo/evidence/owi-diag-*.txt` and the runlog.
  - Apply this decision logic. Each rule must hold across **at least the BM25-default system** (since that's the easiest comparison anchor to colleagues' 0.04); ideally consistent across multiple of the 5 systems for stronger evidence:
    1. If ANY of T14 (shuffled-qrels) or T15 (random-queries) FAILED → **outcome (A) branch confirmed**; specific bug class is the eval/retrieval pipeline. Skip to Wave 3a → T17.
    2. Else, if T8 (index-integrity) FAILED → outcome (A) branch; bug class is incomplete shard set (affects all systems uniformly). Skip to Wave 3a → T17.
    3. Else, if T11 (per-topic-AP) FAILED with `matches_reported=with_results` for ≥3 of 5 systems AND `mean_ap_all_topics` ≈ colleagues' magnitude for those systems → outcome (A) branch; bug class is empty-topic averaging (H11). Skip to Wave 3a → T17. **This is the highest-prior single-shared-bug explanation**.
    4. Else, if T12 (topic-id-types) FAILED → outcome (A) branch; bug class is topic-id type mismatch (H14, affects shared eval). Skip to Wave 3a → T17.
    5. Else, if T10 (per-query-intersection) FAILED with median=0 for ≥3 of 5 systems → outcome (A) branch; bug class is shared doc-id mismatch. Skip to Wave 3a → T17.
    6. Else, if T9 (cache-inventory) FAILED → outcome (A) branch; bug class is cache poisoning. Skip to Wave 3a → T17.
    7. **Default**: no concrete reproducible bug found in Waves 1+2 → switch to alternative-hypothesis branch. Execute Wave 3b → T19, T20, T21 in parallel.
  - Write `.omo/evidence/owi-diag-checkpoint.txt` recording: which probes failed, the branch decision, rationale, and the next tasks to execute.
  - Confirm branch decision is internally consistent with the runlog before proceeding.

  **Must NOT do**:
  - Coerce outcome (A) by interpreting passing probes as "weak evidence" of a bug.
  - Pattern-match on the SPLADE max_length inconsistency — that is OUT of scope and cannot affect BM25-only MAP.
  - Make the branch decision based on the user's preference (the user wants to find a bug, but the plan must follow the evidence).

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: Judgment under uncertainty across 10 probe outputs; must resist confirmation bias.
  - **Skills**: `[]`
    - Skills Evaluated but Omitted: none.

  **Parallelization**:
  - **Can Run In Parallel**: NO (sequential gate)
  - **Parallel Group**: Checkpoint
  - **Blocks**: T17 OR (T18, T19, T20)
  - **Blocked By**: T6, T7, T8, T9, T10, T11, T12, T13, T14, T15

  **References**:
  - **Pattern**: Every Wave 1+2 evidence file.
  - **Pattern**: `.omo/drafts/owi-eval-debugging.md` § "Confirmation-Bias Tripwire" — explicit reminder that (C) is acceptable.
  - **WHY**: Without an explicit checkpoint, the natural agent behavior is to keep probing until "something" looks bug-like. The checkpoint forces a structured decision based on evidence thresholds.

  **Acceptance Criteria**:
  - [ ] File `.omo/evidence/owi-diag-checkpoint.txt` exists.
  - [ ] Contains: `branch=<one of: 3a, 3b>`, `failed_probes=<comma-separated list or NONE>`, `rationale=<one paragraph>`, `next_tasks=<list>`.
  - [ ] Decision logic is auditable: each step in the logic chain is recorded with its evaluated condition.

  **QA Scenarios**:

  ```
  Scenario: All probes pass → branch 3b (alternative-hypothesis)
    Tool: Bash + agent reasoning
    Preconditions: All 10 evidence files present, all VERDICT: PASS
    Steps:
      1. Agent reads all evidence files.
      2. Apply decision logic — falls through all steps to default (3b).
      3. Write checkpoint file with branch=3b, failed_probes=NONE, rationale, next_tasks=[T18, T19, T20].
    Expected Result: Branch 3b chosen; Wave 3a skipped.
    Evidence: .omo/evidence/owi-diag-checkpoint.txt

  Scenario: T11 fails with H11 signature → branch 3a
    Tool: Bash
    Preconditions: T11 VERDICT: FAIL with matches_reported_0.4101=with_results
    Steps:
      1. Decision logic step 3 fires.
      2. Write checkpoint: branch=3a, failed_probes=[T11], rationale="H11 confirmed: empty-topic averaging inflates reported MAP. Fix: change averaging method.", next_tasks=[T17, T18].
    Expected Result: Branch 3a chosen with concrete bug class.
    Evidence: .omo/evidence/owi-diag-checkpoint.txt

  Scenario: Multiple probes fail — pick highest-severity
    Tool: Bash
    Preconditions: Both T11 and T9 fail
    Steps:
      1. Decision logic step 3 fires first (T11 has highest prior).
      2. Note T9 in evidence as "co-issue" but not the primary bug.
    Expected Result: One primary bug class; secondaries noted.
    Evidence: .omo/evidence/owi-diag-checkpoint.txt
  ```

  **Commit**: NO.

- [~] 17. (Wave 3a — bug confirmation) Reproduce bug with minimal failing case

  **What to do**:
  - Triggered ONLY if T16 selected branch 3a with a concrete bug class.
  - Write a minimal Python script (`scripts/owi_reproduce_bug.py` — NEW FILE) that demonstrates the bug in <30 lines: loads OWI dataset, sets up the minimum needed environment, triggers the bug, asserts the buggy behavior (e.g., for H11: that `pt.Experiment` returns MAP=0.41 but `sum(per_topic_AP) / total_topic_count = 0.04`).
  - Run the script and save output to `.omo/evidence/owi-diag-reproduce.txt`.
  - The reproduction must be DETERMINISTIC (no random seeds varying between runs) and must produce the exact symptom that T16 identified.

  **Must NOT do**:
  - Modify any production code yet — this is reproduction only, not fix.
  - Add hidden dependencies or workarounds that mask the bug.
  - Generalize the script to "test the entire pipeline" — it's a minimal failing case.

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: Requires understanding the exact failure mode well enough to construct a minimal case.
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: NO (sequential within 3a)
  - **Parallel Group**: Wave 3a
  - **Blocks**: T18
  - **Blocked By**: T16 (with branch=3a)

  **References**:
  - **Pattern**: The specific failing probe identified in T16 (which evidence file).
  - **Pattern**: `scripts/owi_diagnostics.py` — diagnostic script as reference; the reproduction script is a stripped-down variant focused on the one bug.
  - **WHY**: A minimal reproducible case is required before any fix can be confidently proposed. It also serves as the regression-prevention artifact (we can re-run it post-fix to verify resolution).

  **Acceptance Criteria**:
  - [ ] File `scripts/owi_reproduce_bug.py` exists.
  - [ ] `python -m py_compile scripts/owi_reproduce_bug.py` → exit 0.
  - [ ] `python scripts/owi_reproduce_bug.py > .omo/evidence/owi-diag-reproduce.txt 2>&1` → exit 0.
  - [ ] Evidence file contains an `ASSERT_BUG_PRESENT: TRUE` line.
  - [ ] Script is ≤ 50 lines (focused minimal case).

  **QA Scenarios**:

  ```
  Scenario: H11 (empty-topic averaging) — minimal reproduction
    Tool: Bash
    Preconditions: T16 selected branch 3a with H11
    Steps:
      1. Write scripts/owi_reproduce_bug.py that: loads OWI qrels, loads cached BM25 run, computes per-topic AP, prints both averages, asserts they differ by >5×.
      2. Run script; verify output shows MAP_with_results ≈ 0.41 and MAP_all_topics ≈ 0.04.
    Expected Result: Bug reproduced deterministically.
    Evidence: scripts/owi_reproduce_bug.py, .omo/evidence/owi-diag-reproduce.txt

  Scenario: Bug doesn't reproduce after T16 selected 3a
    Tool: Bash
    Preconditions: T16 made a wrong call OR bug is non-deterministic
    Steps:
      1. Script runs but assertion fails (ASSERT_BUG_PRESENT: FALSE).
      2. Runlog: "T17 — bug class from T16 did NOT reproduce. T16 decision is suspect. Reverting to branch 3b."
      3. Mark T18 cancelled, mark T19-T21 to run instead.
    Expected Result: Honest re-routing back to alternative-hypothesis branch.
    Evidence: .omo/evidence/owi-diag-reproduce.txt, runlog
  ```

  **Commit**: NO (script is a one-off artifact; commit only after T22 confirms fix works).

- [~] 18. (Wave 3a) Document bug class + propose minimal fix

  **What to do**:
  - Triggered ONLY if T17 reproduced the bug.
  - Write a section in `.omo/OWI_DIAGNOSTIC_REPORT.md` (initially as a draft if report doesn't yet exist) with: bug class, root cause, exact file:line of the buggy code, proposed minimal fix (diff format), and rationale for why this is the right fix.
  - For H11 (empty-topic averaging): identify whether the issue is in `pt.Experiment` (third-party) or in our wrapper code; propose the smallest possible patch.
  - For H12 (incomplete shards): propose either (a) rebuilding the missing shards, or (b) detecting and erroring on incomplete shard sets in the loader.
  - For H14 (topic-id type mismatch): propose casting both to str at load time.
  - For H10 (doc-id mismatch): propose explicit doc-id normalization.

  **Must NOT do**:
  - Implement the fix yet — that's T22.
  - Propose changes broader than the minimal fix (no refactoring).
  - Suggest fixes that touch unrelated code.

  **Recommended Agent Profile**:
  - **Category**: `writing`
    - Reason: Documentation of root cause + small code diff proposal; clear technical writing.
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: NO
  - **Parallel Group**: Wave 3a
  - **Blocks**: T22
  - **Blocked By**: T17

  **References**:
  - **Pattern**: The file:line identified by T17 reproduction.
  - **Pattern**: `git log` for prior fixes of similar issues (if any) — match style.

  **Acceptance Criteria**:
  - [ ] Draft report section exists with: bug class header, root cause paragraph, file:line citation, diff-format proposed fix, rationale.
  - [ ] The diff is ≤ 20 lines of changes (minimal fix).
  - [ ] `grep -E "^### Bug Class:" .omo/OWI_DIAGNOSTIC_REPORT.md` → exit 0 (when report exists).

  **QA Scenarios**:

  ```
  Scenario: H11 bug — propose averaging fix
    Tool: Edit/Write on .omo/OWI_DIAGNOSTIC_REPORT.md
    Preconditions: T17 reproduced H11
    Steps:
      1. Identify code location for averaging.
      2. Write diff: change `sum(AP) / N_with_results` to `sum(AP) / N_all_topics`.
      3. Add section to report with all required fields.
    Expected Result: Report contains structured bug section with diff < 20 lines.
    Evidence: .omo/OWI_DIAGNOSTIC_REPORT.md

  Scenario: Proposed fix is large (>20 lines)
    Tool: Review
    Preconditions: Bug requires structural change
    Steps:
      1. Re-examine whether fix can be reduced.
      2. If genuinely larger: split into smallest-coherent-fix and follow-up improvements; document only the first as the "minimal fix".
    Expected Result: Diff is genuinely ≤ 20 lines OR a justified exception is documented.
    Evidence: .omo/OWI_DIAGNOSTIC_REPORT.md
  ```

  **Commit**: NO.

- [~] 19. (Wave 3b — alt hypothesis) Compute bpref across all 5 systems (H20 quantitative pool-bias test)

  **What to do**:
  - Triggered ONLY if T16 selected branch 3b.
  - Write a small inline Python invocation that loads each of the 5 cached OWI runs + OWI qrels and computes `ir_measures.Bpref` alongside `ir_measures.AP` per topic and aggregate, **for each system**.
  - Output to `.omo/evidence/owi-diag-bpref.txt`: one block per system with `system=<id>`, `MAP=<float>`, `bpref=<float>`, `ratio=MAP/bpref`. Then an aggregate summary.
  - Verdict: if median ratio across 5 systems > 3 → pool bias is dominant explanation (outcome B candidate); the bpref-magnitudes should be ~ colleagues' MAP magnitude. If median ratio < 1.5 → pool bias is NOT the explanation.

  **Must NOT do**:
  - Add bpref to `run_experiments_optimised.py`. Use `ir_measures.iter_calc` directly.
  - Re-run retrieval; use cached pickle.

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: Direct `ir_measures` usage + interpretation of pool-bias semantics.
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: YES (Wave 3b with T20, T21)
  - **Blocks**: T23
  - **Blocked By**: T16 (with branch=3b)

  **References**:
  - **Pattern**: `run_experiments_optimised.py:28` — `from pyterrier.measures import MAP, nDCG, Recall, P` (existing usage of ir_measures-style metrics).
  - **External**: `ir_measures.Bpref` — https://ir-measur.es/en/latest/measures.html#bpref
  - **External**: Buckley & Voorhees 2004 "Retrieval evaluation with incomplete information" — original bpref paper; explains why bpref is unjudged-aware.
  - **WHY**: bpref is the standard unjudged-aware alternative to MAP on shallow pools. If MAP=0.41 but bpref=0.05, the 10× gap is explained entirely by treating unjudged docs as non-relevant (which inflates MAP) — and colleagues might be reporting bpref or a similar unjudged-aware metric.

  **Acceptance Criteria**:
  - [ ] File `.omo/evidence/owi-diag-bpref.txt` exists.
  - [ ] Contains one block per system: `system=<id>`, `MAP=<float>`, `bpref=<float>`, `ratio=<float>`.
  - [ ] Contains aggregate: `median_ratio_across_systems=<float>`, `interpretation=<one of: pool-bias-dominant, mixed, pool-bias-minor>`.
  - [ ] `grep -cE "^system=" .omo/evidence/owi-diag-bpref.txt` → 5.
  - [ ] `grep -E "^VERDICT: " .omo/evidence/owi-diag-bpref.txt` → exit 0.

  **QA Scenarios**:

  ```
  Scenario: MAP=0.41, bpref=0.05, ratio=8.2 → pool bias dominant
    Tool: Bash + Python inline
    Preconditions: T16 selected 3b; cached BM25 run available
    Steps:
      1. python -c "import ir_measures, pickle, ir_datasets_owi; ir_datasets_owi.register(); import ir_datasets; d=ir_datasets.load('owi/dev'); qrels=list(d.qrels_iter()); run=pickle.load(open('./data/retrieval_cache/owi/bm25_base.pkl','rb')); ..." (full script in evidence)
      2. Save MAP, bpref, ratio, per-topic breakdown.
    Expected Result: Ratio > 3 documented; outcome (B) candidate.
    Evidence: .omo/evidence/owi-diag-bpref.txt

  Scenario: MAP=0.41, bpref=0.40, ratio=1.02 → pool bias NOT the cause
    Tool: Bash
    Preconditions: Pool is dense, not actually shallow
    Steps:
      1. Probe shows ratio ≈ 1.
      2. Interpretation: pool bias is minor; the 10× gap must be explained by another mechanism (probably colleagues' setup).
    Expected Result: Rules out outcome (B); points toward outcome (C).
    Evidence: .omo/evidence/owi-diag-bpref.txt
  ```

  **Commit**: NO.

- [~] 20. (Wave 3b) Compute MAP@k variants across all 5 systems (H16)

  **What to do**:
  - Triggered ONLY if T16 selected branch 3b.
  - Compute `ir_measures.AP @ 10`, `@ 100`, `@ 1000` alongside default `AP` (no cutoff) — **for each of the 5 cached OWI runs**.
  - Output to `.omo/evidence/owi-diag-map-variants.txt`: a 5-system × 4-variant table.
  - Verdict: identify whether any single variant choice consistently moves all 5 systems toward colleagues' magnitudes (~0.03-0.04). If yes → outcome (B) candidate (colleagues likely use that variant). If different variants are needed for different systems, the explanation isn't a uniform variant difference.

  **Must NOT do**:
  - Re-run retrieval; use cached pickle.
  - Add a new metric to production code.

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Same probe pattern as T19 but multiple metric variants; straightforward.
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: YES (Wave 3b)
  - **Blocks**: T23
  - **Blocked By**: T16 (with branch=3b)

  **References**:
  - **API**: `ir_measures.AP @ N` — cutoff-truncated AP.
  - **External**: https://ir-measur.es/en/latest/measures.html#ap
  - **WHY**: H16 — colleagues may report a cutoff-MAP variant. PyTerrier's `MAP` wrapper uses `ir_measures.AP` (no cutoff); colleagues might use `AP @ 100` from `trec_eval`. The variants can differ by 2-3× on shallow pools.

  **Acceptance Criteria**:
  - [ ] File `.omo/evidence/owi-diag-map-variants.txt` exists.
  - [ ] Contains a 5-system × 4-variant table.
  - [ ] Contains aggregate analysis: `uniform_variant_explains_all=<yes|no>`, `best_candidate_variant=<one of: MAP|MAP@10|MAP@100|MAP@1000|none>`.
  - [ ] `grep -cE "^system=" .omo/evidence/owi-diag-map-variants.txt` → 5.

  **QA Scenarios**:

  ```
  Scenario: MAP@10=0.05 ≈ colleagues' 0.04
    Tool: Bash + Python inline
    Preconditions: T16 branch 3b
    Steps:
      1. Compute all 4 variants; identify closest to 0.04.
      2. If MAP@10 close: record as outcome (B) candidate — colleagues likely use MAP@10.
    Expected Result: Methodology difference identified.
    Evidence: .omo/evidence/owi-diag-map-variants.txt

  Scenario: All variants are 0.30+ (no variant matches 0.04)
    Tool: Bash
    Preconditions: Cutoff doesn't explain the gap
    Steps:
      1. closest_to_colleagues_0.04 reports the smallest variant + the residual gap.
    Expected Result: Rules out MAP variant; H16 not the cause.
    Evidence: .omo/evidence/owi-diag-map-variants.txt
  ```

  **Commit**: NO.

- [x] 21. (Wave 3b) Methodological-differences enumeration

  **What to do**:
  - Triggered ONLY if T16 selected branch 3b.
  - Synthesize T2 (colleagues' config), T4 (reference baselines), T19 (bpref), T20 (MAP variants), and any Wave 1 findings (T7/T13 query field, etc.) into a single structured comparison.
  - Output to `.omo/evidence/owi-diag-methodology.md`: table with columns `Aspect | Our value | Colleagues' value (or UNKNOWN) | Reference baseline (or UNKNOWN) | Plausibility as cause of 10× gap (high/med/low)`.
  - Rank candidate methodology differences by plausibility.
  - Output: top-3 ranked candidates as outcome (B) hypotheses for the report.

  **Must NOT do**:
  - Make up colleagues' values for UNKNOWN cells.
  - Conclude a single cause — rank and present.

  **Recommended Agent Profile**:
  - **Category**: `writing`
    - Reason: Synthesis and structured comparison; benefits from careful prose.
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: YES (Wave 3b)
  - **Blocks**: T23
  - **Blocked By**: T16 (with branch=3b); T2 (informational)

  **References**:
  - **Pattern**: T2 evidence, T19 evidence, T20 evidence, Wave 1 evidence files.

  **Acceptance Criteria**:
  - [ ] File `.omo/evidence/owi-diag-methodology.md` exists.
  - [ ] Contains a table with ≥5 rows for `Aspect` and ≥5 columns including Plausibility.
  - [ ] Contains a "Top-3 candidates" enumerated list at the end.

  **QA Scenarios**:

  ```
  Scenario: pool-bias + verbose query field rank highest
    Tool: Edit/Write
    Preconditions: bpref ratio > 3 AND T13 median tokens > 30
    Steps:
      1. Synthesize evidence into the table.
      2. Rank pool-bias and verbose-query as top candidates.
    Expected Result: Outcome (B) supported by structured ranking.
    Evidence: .omo/evidence/owi-diag-methodology.md

  Scenario: All candidates have low plausibility → outcome (C) recommended
    Tool: Edit/Write
    Preconditions: bpref ratio ≈ 1 AND query field normal AND no MAP variant matches
    Steps:
      1. Table shows all rows with low plausibility.
      2. Recommend outcome (C) — gap unexplained.
    Expected Result: Honest (C) outcome.
    Evidence: .omo/evidence/owi-diag-methodology.md
  ```

  **Commit**: NO.

- [~] 22. (Wave 4 — conditional verification) Apply fix + clean rerun

  **What to do**:
  - Triggered ONLY if T16 selected branch 3a AND T1 authorized N ≥ 1 cluster jobs AND T18 produced a concrete diff-format fix.
  - Apply the minimal fix from T18 to production code. ONE commit, focused: `fix(owi): <bug class one-liner>`.
  - Clear OWI cache (the affected pickles only — for a shared-pipeline fix this means ALL OWI cache pickles, since the bug affected all systems): `rm -f ./data/retrieval_cache/owi/*.pkl` (still NOT the whole `./data/retrieval_cache/`). Keep Robust04 cache intact.
  - Resubmit Exp 1 BM25-default rerun on `owi/dev` via `sbatch run_experiments_optimised.sh --exp 1 --dataset owi --clear-cache`. Wait for completion. (Exp 1 BM25-default is the representative experiment — if the shared bug is fixed, this row's MAP should drop to ~0.04. If budget allows N=2, also rerun one other representative experiment, e.g., Exp 20 best, to verify the fix propagates as expected to the other 4 systems.)
  - Parse the resulting metrics. Save to `.omo/evidence/owi-diag-fix-rerun.txt`: per rerun experiment, `pre_fix_MAP=<reported>`, `post_fix_MAP=<new>`, `delta=<float>`, plus `verdict=<one of: fix-resolves, fix-partial, fix-doesnt-help>`. Verdict considers all reran experiments — fix-resolves only if BM25-default moves materially toward 0.04 AND (if applicable) other systems shift proportionally.

  **Must NOT do**:
  - Apply the fix without T18's diff approval.
  - Submit more than 1 sbatch job (within the N=2 budget — leave 1 in reserve for retries).
  - Clear the whole retrieval cache or rebuild indices.

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: Code modification + cluster orchestration + result interpretation.
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: NO
  - **Parallel Group**: Wave 4
  - **Blocks**: T23
  - **Blocked By**: T18; T1 (with N ≥ 1)

  **References**:
  - **Pattern**: `run_experiments_optimised.sh` — sbatch entry point.
  - **Pattern**: T18's proposed diff.
  - **WHY**: A fix is only confirmed if the verification rerun shows materially different metrics. This is the final gate before outcome (A) is declared.

  **Acceptance Criteria**:
  - [ ] If fix applied: `git log --oneline -1` shows the fix commit with conventional-commit prefix `fix(owi):`.
  - [ ] File `.omo/evidence/owi-diag-fix-rerun.txt` exists.
  - [ ] Contains per rerun: `experiment=<id>`, `pre_fix_MAP=<reported>`, `post_fix_MAP=<float>`, `delta=<float>`.
  - [ ] Contains aggregate `verdict=<fix-resolves|fix-partial|fix-doesnt-help>`.
  - [ ] `verdict` is `fix-resolves` if BM25-default post_fix_MAP moves to within 50% of colleagues' magnitude (`|post_fix_MAP - 0.04| < 0.02`) AND any other rerun shows proportional shift.

  **QA Scenarios**:

  ```
  Scenario: Fix resolves to colleagues' range
    Tool: Bash + sbatch
    Preconditions: T18 produced fix; T1 authorized N ≥ 1
    Steps:
      1. Apply diff: edit relevant file lines per T18.
      2. git diff to confirm change is minimal.
      3. python -m py_compile on modified file.
      4. git add + git commit -m "fix(owi): ..." (no co-authoring lines, no AI signature).
      5. rm -f ./data/retrieval_cache/owi/bm25_base.pkl
      6. sbatch run_experiments_optimised.sh --exp 1 --dataset owi --clear-cache
      7. Poll squeue; on completion, parse output for new MAP.
      8. Write evidence: post_fix_MAP=0.04, verdict=fix-resolves.
    Expected Result: New MAP ≈ 0.04, fix confirmed.
    Evidence: .omo/evidence/owi-diag-fix-rerun.txt + commit

  Scenario: Fix doesn't help (post_fix_MAP still 0.4)
    Tool: Bash
    Preconditions: Fix applied but bug was misidentified
    Steps:
      1. Evidence: verdict=fix-doesnt-help.
      2. git revert the fix commit (or leave it — user discretion; default: revert and document).
      3. Runlog: "T22 — fix did not resolve. Bug class from T16 was wrong. Re-running checkpoint or accepting outcome (C)."
    Expected Result: Honest failure; investigation may pivot to (C).
    Evidence: .omo/evidence/owi-diag-fix-rerun.txt
  ```

  **Commit**: YES (only if `verdict=fix-resolves` or `fix-partial`; conventional-commit format `fix(owi): <one-liner>`).

- [x] 23. (Wave 5) Write final OWI_DIAGNOSTIC_REPORT.md

  **What to do**:
  - Create `.omo/OWI_DIAGNOSTIC_REPORT.md` (or append to existing draft from T18).
  - Structure (must have ALL of these sections):
    1. `# OWI Evaluation Diagnostic — Final Report`
    2. `## TL;DR` — 1-3 sentence summary + the outcome line (this is set in T24, leave a placeholder here).
    3. `## Context` — the disputed number (BM25 default MAP=0.4101 on owi/dev), colleagues' number (~0.04), the investigation goal.
    4. `## Methodology` — the 22 tasks of this plan, what each probed.
    5. `## Probe Results Table` — markdown table with columns `Probe | Hypothesis | Expected | Observed | Verdict | Evidence file`.
    6. `## Checkpoint Decision` — what T16 concluded and why.
    7. `## Wave 3 Findings` — either bug class (3a) or methodology comparison (3b).
    8. `## Verification` — what T22 showed (if 3a).
    9. `## Conclusion` — explicit one of:
       - "Outcome (A): Bug found and fixed. Pre-fix MAP=0.4101, post-fix MAP=<X>."
       - "Outcome (B): No bug; gap explained by methodology difference: <which one>."
       - "Outcome (C): Gap unexplained; rigorously probed; recommend halting and documenting caveats."
    10. `## Recommendations` — 3-5 bullet recommendations for the user (e.g., update `FINAL_RESULTS.md` with pool-bias caveat; deferred SPLADE max_length fix; future bpref-based reporting).
  - Cite every evidence file by relative path in the table.
  - One paragraph max per section. The Probe Results Table is the most important artifact.

  **Must NOT do**:
  - Edit `FINAL_RESULTS.md`, `AGENTS.md`, or the academic report. The diagnostic report is a separate artifact.
  - Fabricate evidence values. Every value in the table must trace to a real evidence file.
  - Conclude outcome (A) without T22 verification.
  - Use the report to push for additional follow-up work — recommendations are advisory, not actions.

  **Recommended Agent Profile**:
  - **Category**: `writing`
    - Reason: Synthesis of technical findings into a clear structured report.
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: NO
  - **Parallel Group**: Wave 5
  - **Blocks**: T24, F1, F2, F3, F4
  - **Blocked By**: Either {T17, T18, T22} (3a branch) OR {T19, T20, T21} (3b branch)

  **References**:
  - **Pattern**: `FINAL_RESULTS.md` — existing reporting tone/format in the project. Match it.
  - **Pattern**: All evidence files under `.omo/evidence/owi-diag-*`.

  **Acceptance Criteria**:
  - [ ] File `.omo/OWI_DIAGNOSTIC_REPORT.md` exists.
  - [ ] `grep -E "^## (TL;DR|Context|Methodology|Probe Results Table|Checkpoint Decision|Wave 3 Findings|Verification|Conclusion|Recommendations)$" .omo/OWI_DIAGNOSTIC_REPORT.md | wc -l` → 9.
  - [ ] Probe Results Table has rows for every probe T6–T21 (at minimum the ones in the active branch).
  - [ ] Every "Evidence file" cell in the table references a real file under `.omo/evidence/`.

  **QA Scenarios**:

  ```
  Scenario: 3a outcome — bug found
    Tool: Write
    Preconditions: T22 verdict=fix-resolves
    Steps:
      1. Write all 10 sections per template.
      2. Table includes T6-T16 + T17-T18 + T22.
      3. Conclusion: "Outcome (A): Bug class <X> found. Pre-fix 0.4101 → post-fix <Y>."
    Expected Result: Report complete; outcome statement present.
    Evidence: .omo/OWI_DIAGNOSTIC_REPORT.md

  Scenario: 3b outcome — gap explained by pool bias + verbose queries
    Tool: Write
    Preconditions: T19 ratio>3, T13 verbose
    Steps:
      1. Write report sections.
      2. Conclusion: "Outcome (B): No bug. Gap explained by combination of pool bias (bpref ratio 8.2) and likely query-field difference."
    Expected Result: Report complete with (B).
    Evidence: .omo/OWI_DIAGNOSTIC_REPORT.md

  Scenario: 3b outcome — gap unexplained
    Tool: Write
    Preconditions: All Wave 3b probes inconclusive
    Steps:
      1. Conclusion: "Outcome (C): Gap unexplained. All probes pass; bpref ratio modest; no MAP variant matches. Recommend halting."
    Expected Result: Honest (C); recommendations include "obtain colleagues' code for direct comparison."
    Evidence: .omo/OWI_DIAGNOSTIC_REPORT.md
  ```

  **Commit**: NO (the report is a working artifact; commit only if user requests, with separate `docs(owi): add diagnostic report`).

- [x] 24. (Wave 5) Final outcome statement line

  **What to do**:
  - Add or update the final outcome line in `.omo/OWI_DIAGNOSTIC_REPORT.md`. The line MUST match exactly one of these regex patterns (case-sensitive):
    - `^Outcome: \(A\)`
    - `^Outcome: \(B\)`
    - `^Outcome: \(C\)`
  - The line is in the `## Conclusion` section. There must be EXACTLY ONE such line in the file.
  - Verify by running `grep -cE "^Outcome: \\((A|B|C)\\)" .omo/OWI_DIAGNOSTIC_REPORT.md` and confirming output is `1`.

  **Must NOT do**:
  - Have multiple outcome lines (causes ambiguity).
  - Use a non-canonical format (e.g., "Outcome: A" without parens, or "outcome: (a)" lowercased).
  - Stamp outcome (A) without T22 evidence. Stamp outcome (B) without T19/T20/T21 evidence. Outcome (C) requires Wave 3b ran fully.

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Single-line edit + grep verification.
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: NO
  - **Parallel Group**: Wave 5
  - **Blocks**: F1, F2, F3, F4
  - **Blocked By**: T23

  **References**:
  - **Pattern**: The report draft from T23.
  - **Pattern**: This plan's "Success Criteria" verification commands — they grep for this exact line format.

  **Acceptance Criteria**:
  - [ ] Command: `grep -cE "^Outcome: \\((A|B|C)\\)" .omo/OWI_DIAGNOSTIC_REPORT.md` → exactly `1`.
  - [ ] The choice of (A/B/C) is consistent with the evidence: (A) requires `.omo/evidence/owi-diag-fix-rerun.txt` with `verdict=fix-resolves` or `fix-partial`; (B) requires Wave 3b evidence files; (C) requires Wave 3b evidence files showing all probes inconclusive.

  **QA Scenarios**:

  ```
  Scenario: Outcome (A) stamped with T22 evidence
    Tool: Edit + Bash
    Preconditions: T22 exists with verdict=fix-resolves
    Steps:
      1. Edit report's Conclusion section to insert "Outcome: (A)" line.
      2. grep verification → 1.
    Expected Result: Single canonical outcome line; consistent with evidence.
    Evidence: .omo/OWI_DIAGNOSTIC_REPORT.md

  Scenario: Outcome (C) stamped because all Wave 3b probes inconclusive
    Tool: Edit + Bash
    Preconditions: T19 ratio≈1; T20 no matching variant; T21 all-low-plausibility
    Steps:
      1. Insert "Outcome: (C)" line.
      2. grep verification → 1.
    Expected Result: Honest (C); not a failure of the investigation.
    Evidence: .omo/OWI_DIAGNOSTIC_REPORT.md

  Scenario: Trying to stamp (A) without T22 evidence (BLOCKED)
    Tool: Bash
    Preconditions: T22 was skipped because N=0 budget
    Steps:
      1. Detect: T22 evidence missing or has verdict=fix-doesnt-help.
      2. Refuse to stamp (A). Default to (B) or (C) based on Wave 3b.
    Expected Result: No premature (A) declaration.
    Evidence: .omo/OWI_DIAGNOSTIC_REPORT.md (with B or C)
  ```

  **Commit**: NO (combined with T23 if user later wants to commit).

---

## Final Verification Wave (MANDATORY — after ALL implementation tasks)

> 4 review agents run in PARALLEL. ALL must APPROVE. Present consolidated results to user and get explicit "okay" before completing.
>
> **Do NOT auto-proceed after verification. Wait for user's explicit approval before marking work complete.**
> **Never mark F1–F4 as checked before getting user's okay.** Rejection or user feedback → fix → re-run → present again → wait for okay.

- [x] F1. **Plan Compliance Audit** — `oracle`
  Read this plan end-to-end. For each "Must Have": verify implementation exists in evidence files / report / source tree. For each "Must NOT Have": verify by `git diff` and `grep` that no forbidden change occurred (no edits to runners during Waves 0–2; no SPLADE work; no SLURM rebuilds; no SPLADE `max_length` edits; no edits to `FINAL_RESULTS.md` / `AGENTS.md` / report). Check evidence files exist and pass thresholds in `.omo/evidence/`. Verify exactly one `Outcome: (A|B|C)` line in report.
  Output: `Must Have [N/N] | Must NOT Have [N/N] | Probes [N/N evidence present] | Outcome line [PRESENT/ABSENT] | VERDICT: APPROVE/REJECT`

- [x] F2. **Code Quality Review** — `unspecified-high`
  Applies only if Wave 4 modified code (outcome A) — otherwise auto-APPROVE with note "no code changed."
  If code changed: review `scripts/owi_diagnostics.py` for `as any`/`@ts-ignore`/empty catches/console-spam/dead code; review the Wave 4 fix commit for AI slop (excessive comments, over-abstraction, generic names like data/result/temp). Run `python -m py_compile scripts/owi_diagnostics.py` to verify syntactic validity.
  Output: `Compile [PASS/FAIL] | Slop [N items / clean] | VERDICT: APPROVE/REJECT`

- [x] F3. **Real Manual QA** — `unspecified-high`
  Re-execute EVERY probe from a clean shell. Compare each probe's observed output to the threshold recorded in the report. Spot-check 3 random evidence files to confirm they were not fabricated. Verify both negative controls produce MAP < 0.01. Verify the outcome line in the report matches the evidence (e.g., if Outcome: (A), Wave 4 evidence must exist showing changed MAP).
  Output: `Probes re-executed [N/N pass] | Controls [PASS/FAIL] | Outcome consistency [CONSISTENT/INCONSISTENT] | VERDICT`

- [x] F4. **Scope Fidelity Check** — `deep`
  For each task in this plan: read "What to do," compare to actual artifacts produced (commits, files in `.omo/evidence/`, sections in report). Verify 1:1 — everything in spec was produced (no missing), nothing beyond spec was produced (no creep, especially no SPLADE work, no rebuilds, no full reruns, no docs changes outside `.omo/`). Check "Must NOT do" compliance per-task. Detect cross-task contamination. Flag unaccounted changes.
  Output: `Tasks [N/N compliant] | Contamination [CLEAN/N issues] | Unaccounted [CLEAN/N files] | VERDICT`

---

## Commit Strategy

Most tasks produce NO commits — they write to `.omo/evidence/` (gitignored or explicitly committed at user discretion). Only commit when:

| Task | Commit? | Message format | Pre-commit check |
|---|---|---|---|
| T1–T4 | NO | (Wave 0; evidence files only) | — |
| T5 | OPTIONAL | `chore(owi): add diagnostic probe script` (separate, user-discretion) | `python -m py_compile scripts/owi_diagnostics.py` |
| T6–T15 | NO | (probes; evidence files only) | — |
| T16 | NO | (decision artifact) | — |
| T17–T18 | NO | (design only) | — |
| T19–T21 | NO | (analysis; evidence files only) | — |
| T22 | YES (only if `verdict=fix-resolves` or `fix-partial`) | `fix(owi): <one-line bug summary>` | `python -m py_compile <changed files>` |
| T23 | OPTIONAL | `docs(owi): add diagnostic report` (separate, user-discretion) | — |
| T24 | NO | (combined with T23 if committed) | — |

No batch commits. No commit per Wave. Investigation is intentionally low-commit until/unless a fix is applied.

---

## Success Criteria

### Verification Commands

```bash
# 1. Diagnostic script exists and is syntactically valid
test -f scripts/owi_diagnostics.py && python -m py_compile scripts/owi_diagnostics.py
# Expected: exit 0

# 2. All Wave 1+2 probes produced evidence
ls -1 .omo/evidence/owi-diag-*.{txt,csv,json} 2>/dev/null | wc -l
# Expected: ≥ 10 evidence files

# 3. Negative controls passed (MAP < 0.01)
grep -E "MAP.*[0]\.00[0-9]" .omo/evidence/owi-diag-shuffled-qrels.txt
grep -E "MAP.*[0]\.00[0-9]" .omo/evidence/owi-diag-random-queries.txt
# Expected: both match

# 4. Per-system breakdowns include all 5 systems
grep -cE "^system=" .omo/evidence/owi-diag-per-topic-ap.txt
grep -cE "^system=" .omo/evidence/owi-diag-bpref.txt 2>/dev/null || echo "0 (3b branch only)"
grep -cE "^row_id=" .omo/evidence/owi-diag-disputed-rows.txt
# Expected: 5 for each (or 0 for bpref if outcome was 3a)

# 5. Final report exists with exactly one outcome line
grep -cE "^Outcome: \((A|B|C)\)" .omo/OWI_DIAGNOSTIC_REPORT.md
# Expected: 1

# 6. No forbidden production code edits during Waves 0-2
git log --oneline --all -- run_experiments_optimised.py ir_system.py build_indices.py ir_datasets_owi.py | head -5
# Expected: no new commits to these files unless Wave 4 fix commit (outcome A only)

# 7. No SPLADE max_length edits
git diff HEAD~5..HEAD -- run_experiments_optimised.py | grep "max_length"
# Expected: empty (the 128→256 fix is OUT of this plan's scope; deferred separately)
```

### Final Checklist
- [ ] All "Must Have" items present in deliverables.
- [ ] All "Must NOT Have" items absent (verified by F1 and F4).
- [ ] Both negative controls produced MAP < 0.01.
- [ ] Outcome statement is exactly one of A/B/C with supporting evidence.
- [ ] All F1–F4 review tasks returned APPROVE.
- [ ] User explicitly okayed final outcome.
