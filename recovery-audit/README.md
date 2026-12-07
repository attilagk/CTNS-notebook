# CTNS data recovery and notebook reproduction

The project closed on **2026-12-07 with documented limitations**. All 81 notebooks in the recovery inventory are tracked at their canonical paths on `main` at `c09e2b3`. The project owner confirmed review of all 81, including 12 reviewed in the earlier study-specific pass. Canonical presence, execution, agreement with reference artifacts, and promotion each have their own evidence. The separately tracked September 26 sigmoid-4 reproduction notebook is supporting evidence outside the 81.

## What was recovered

1. The original static audit inventoried notebook inputs and identified missing paths and potential backup copies. The baseline and later snapshots preserve the observations at each stage. Use the [current inventory report](current/REPORT.md), the [baseline](baseline/), and the [inventory guide](CSV-filter-guide.md) together. The [original audit](CTNS-notebooks-recovery-audit-REPORT.md) links to the professional vault on the recovery workstation.
2. The project restored manuscript inputs, reconciled behavioral units, reconstructed selected assay inputs from surviving records, and recovered figures from notebook displays, existing exports, backups, and fresh runs. The reports distinguish provenance and file survival from scientific agreement. See [manuscript restoration](manuscript-restoration.md), [behavioral units](behavioral-units.md), and [figure reconciliation](figure-reconciliation/REPORT.md).
3. The November backup batch assessed 69 notebooks and recorded 66 complete executions and 3 partial replays. The 12 prior reproductions were excluded from that batch. Across the 69, the historical comparison labels were 14 with all compared evidence matching, 50 with differences, 3 with incomplete execution, and 2 without an assessed backup counterpart. Review and later promotion decisions are newer than those labels. See the [batch report](reproductions/backup-ctns-20261125/REPORT.md), [notebook status](reproductions/backup-ctns-20261125/notebook-status.csv), and [artifact comparisons](reproductions/backup-ctns-20261125/artifact-comparisons.csv).
4. Canonical promotions followed study-specific validation, the initial verified batch, the reviewed batch, four Bayesian historical replays, and the canonical repeatability pass. The latter installed 16 verified notebooks and then 12 approved after side-by-side review. The final four ran from their canonical directories and landed in PR #25. See the [promotion reports](promotions/), [approved repeatability reruns](promotions/approved-repeatability-fresh-run.md), and [final four reruns](promotions/final-four-canonical-rerun.md).

## Limitations at closeout

| Scope | Recorded outcome |
| --- | --- |
| `2021-12-31-rank-aggregation` | Promoted as a partial replay through original cell 42. The two long CEMC fits and downstream comparisons were outside that run. |
| `2022-05-23-functional-enrichment` and `2022-08-31-dream-modules-gprofiler` | Promoted as partial replays using archived g:Profiler results. The live queries and related plots remain unverified. |
| `2022-05-13-GO-new-AD-drugs` | The reproduction had a material ranking mismatch. Canonical version retained. |
| `2024-01-08-apoe-logistic-regression` | The owner reviewed the notebook. The audit has no later promotion receipt. Canonical version retained. |
| `2025-05-25-ad-subtype-random-fx` | Execution completed. The audit has no assessed backup counterpart or later promotion receipt. Canonical version retained. |
| `2023-09-05-ipsc-results` | Execution completed and the owner validated the result by review. No backup counterpart was assessed. |

- Some accepted reruns differ in tables, figures, or display order. Five early promotions verified execution only. Figure reconciliation retains the CO28154 target discrepancy and the probe plot label issue. Hand-edited manuscript versions can differ from notebook exports. See the [figure reconciliation findings](figure-reconciliation/REPORT.md#remaining-gaps).
- Bayesian historical replays use archived draws with documented divergences and convergence limitations. The final September 13 fresh fit also diverged and changed stochastic outputs. The September 26 replay skips the missing BV2 MTT fit. Successful execution and review establish the recorded replay scope. Refer to the inference warnings before reusing those results. See [reviewed Bayesian replays](promotions/reviewed-bayesian-replays.md) and [final four reruns](promotions/final-four-canonical-rerun.md).

## Evidence and storage

Use the [target artifact catalog](target-artifacts/target-artifacts.md) and the corresponding promotion report to identify the interpreter, inputs, helpers and comparisons for a replay. Some notebooks require the local compatibility bundle in `../resources/ctns-reproduction-dependencies/backup-20261125/`. Some also need archived NetCDF draws and indexes under `../results/`. See the [batch dependency notes](reproductions/backup-ctns-20261125/DEPENDENCIES.md).

Git holds canonical notebooks, selected artifacts, and compact audit records. The workspace also holds external resources, results, posterior draws, ignored run logs and executed copies. Paths into these locations and into the professional vault are machine local. Independent backup retention remains unverified. The [review handout](REPRODUCTION-REVIEW-HANDOUT.md) records the historical review procedure and the locations used during recovery.
