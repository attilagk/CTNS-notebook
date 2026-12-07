# CTNS backup reproduction

**Project closeout (2026-12-07).** The recovery and reproduction project is complete with documented limitations. These counts describe the original backup batch. The owner later reviewed all inventory notebooks. See the [project closeout](../../README.md) for the final review status and exceptions.

Updated 2026-11-26T03:19:19+00:00. Backup is `/home/attila/CTNS~`.

The batch includes **69 remaining notebooks**. The **12 prior study reproductions** were excluded. The previous focused sigmoid-4 run was preserved and a full cell-assay run was attempted independently.

| Execution | Notebooks |
|---|---:|
| complete | 66 |
| excluded | 12 |
| partial replay | 3 |

| Backup comparison | Notebooks |
|---|---:|
| all compared evidence matches | 14 |
| differences need review | 50 |
| execution incomplete | 3 |
| no backup counterpart assessed | 2 |

The selected attempts produced **1376 files**. **1339** had a backup counterpart, and **741** matched by checksum, rendered pixels, or table values. Inline evidence is counted separately in the CSV.

- [Notebook status](notebook-status.csv) lists the selected run, verdict, and exact execution blocker.
- [Artifact comparisons](artifact-comparisons.csv) lists the new and backup paths, hashes, and comparison details.
- [Backup file inventory](backup-file-inventory.csv) includes unassigned historical files and files intended as inputs.
- [Run attempts](attempts.csv) records earlier attempts and failed retries.
- [Dependency inventory](scope.json) identifies notebook source and expected input/output paths from the existing audit.
- [Dependency setup](DEPENDENCIES.md) records the compatibility environments and upstream sources.

Runs used read-only backup layers with project fallbacks. A copy-on-write layer retained new writes under each run’s `artifacts/` directory. Run-level manifests and logs record the source revision, dependencies and execution-only fixes. The historical environments were reconstructed with installed Conda environments or an isolated compatibility interpreter. No canonical notebook was replaced.

Table comparisons check corresponding cells at a relative tolerance of 1e-8 and absolute tolerance of 1e-10. Differing rendered figures retain their pixel metrics for review. A visual mismatch may reflect plotting versions or a substantive result difference. Saved inline tables cover the displayed cells only. Historical NetCDF fits loaded by the source notebooks need independent model-identity and inference review.

## Execution blockers

| Notebook | Failure |
|---|---|
| [2021-12-31-rank-aggregation](runs/2021-12-31-rank-aggregation/20261126T025848591504Z) | Reproduced the local stages through cell 42. The archived notebook records roughly 10 and 6.5 hours for the two CEMC fits in cell 43. Those fits and downstream comparisons need the full run. |
| [2022-05-23-functional-enrichment](runs/2022-05-23-functional-enrichment/20261126T025359513590Z) | Regenerated local enrichment-map exports from archived g:Profiler result tables. Live enrichment queries and plots remain unverified. |
| [2022-08-31-dream-modules-gprofiler](runs/2022-08-31-dream-modules-gprofiler/20261126T025359513857Z) | Regenerated the workbook from the archived results table. The g:Profiler service query and plot were outside this partial replay. |

The following posterior-curve requests had no corresponding historical fit. The artifact inventory lists the figures that were produced.

- `2023-09-26-cell-bayes-assays` — Posterior curve unavailable: ('LPS neuroinflammation (BV2 cells)', 'MTT') has no archived fit

[Fresh fit diagnostics](fresh-fit-diagnostics.csv) covers the new posterior draws. Fit diagnostics are tracked separately from checkout and export results.

The long rank-aggregation run was launched separately. See [its log](rank-full-run.log).
