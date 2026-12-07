# Final four Bayesian notebook promotion and canonical rerun

**Project closeout (2026-12-07).** The recovery and reproduction project is complete with documented limitations. This document describes the stage it recorded. See the [project closeout](../README.md) for the final review status and exceptions.

Run All completed for each promoted notebook in a fresh `bayes` kernel, with its canonical directory as the working directory. `target-artifacts.md` has no sections for these exact notebooks; the reviewed reproduction manifests declare `bayes`. September 26 used the repository’s recorded Seaborn 0.12.2 compatibility files for its historical stacked bar API. The other runs used installed Seaborn 0.13.2.

Run evidence is in the local audit directory `recovery-audit/reproductions/backup-ctns-20261125/runs/final-four-canonical-verified-20261206`. Executed copies, logs, and NetCDF draws remain outside Git. Compact run provenance and fresh-fit hashes are in `final-four-promotion.json`. All previously recorded input hashes match the files used in these runs.

| Canonical notebook | Run | Inline differences | Export differences | Notes |
|---|---:|---:|---:|---|
| `2023-09-13-cell-based-assays-bayes` | completed (207.8 s) | 14/99 | 17/52 | Fresh stochastic fits; 25/32 had divergences (813 total; max 335). Known, user-approved historical-replay warning. |
| `2023-09-26-cell-bayes-assays` | completed (201.1 s) | 0/152 | 0/194 | Reviewed fit archive reused; all 152 inline and 194 exports matched. Missing BV2 MTT fit remains skipped/reported. |
| `2024-04-21-cell-bayes` | completed (31.9 s) | 0/18 | 0/7 | Reviewed fit archive reused; all 18 inline and 7 exports matched. Existing convergence warning retained. |
| `2024-04-09-qps-results-summary` | completed (61.9 s) | 1/99 | 0/138 | All 138 exports matched; sole inline mismatch is pandas index labels; experiment/assay rows match. |

## Assessment

Execution succeeded for all four. The September 13 run is an accepted historical replay, not a clean inference result: its fresh posterior draws repeat the documented divergence problem, and its stochastic summaries/figures differ from the reviewed draw set. September 26 and April 21 reuse archived fits with the warnings recorded in the promotion report. QPS aggregates those archived summaries. No fit files were added to Git.

The QPS mismatch is non-scientific: sorted table values are identical, but pandas index labels inherited from set iteration differ. The September 13 helper change makes the existing prior explicit as `nu=10, sigma=20.0`; it preserves the reviewed scale and matches the recovery compatibility fix.

Canonical `named-figure` PDF and PNG outputs are included in Git using narrow path-specific `.gitignore` exceptions. NetCDF caches and run copies stay out of Git. Project `results/` exports remain in their canonical sibling directory and are covered by the checksum report.
