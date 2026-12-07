# CTNS recovery and reproduction review

**Project closeout (2026-12-07).** The recovery and reproduction project is complete with documented limitations. The owner confirmed review of all 81 inventory notebooks. The procedure and status counts below describe the earlier review stage. See the [project closeout](README.md) for the final review status and exceptions.

Review the recovery independently using the files on disk. Establish which notebooks ran, which figures and tables were regenerated, which agree with historical references, and where the verified copies live. Flag any claims you cannot substantiate. Start with a read-only review. Preserve the backup, canonical notebooks, baseline audit, and existing run directories.

## Where to start

- Git checkout: `/home/attila/projects/CTNS/notebooks`. Read its `AGENTS.md`.
- Historical backup: `/home/attila/CTNS~`. Look in `notebooks/`, `resources/`, and `results/` under that root.
- Professional vault: `/home/attila/professional-vault/Projects/CTNS-data-recovery/`. Start with `CTNS-data-recovery-journal.md` and `CTNS-figure-recovery-reconciliation-2026-11-25.md`.
- Study-specific evidence: [target artifacts](target-artifacts/target-artifacts.md), [promotion reports](promotions/), and [before-recovery baseline](baseline/). The original audit report in this checkout is a symlink to the vault. Look at canonical notebook directories and their `recovered-results/` subdirectories for surviving copies. Verify provenance before treating any copy as a fresh rerun.

## Backup batch and its evidence

The Nov 25 local backup batch covered 69 remaining notebooks and excluded 12 previously reproduced TUDCA + HCQ notebooks. The batch ran the project notebook sources in isolated run directories, using backup data with project fallbacks and retaining writes in per-run `artifacts/` directories. The runner used Conda or an isolated compatibility interpreter, kept earlier attempts, and recorded execution-only changes. This batch left canonical notebooks in place.

The recorded snapshot shows **66 complete executions and 3 partial replays**. Of the 69, **14 matched on all compared evidence**, **50 had differences to review**, **3 were incomplete**, and **2 had no assessed counterpart**. Selected runs produced **1,376 files**, with **1,339 paired** to backup counterparts and **741 matching** by checksum, rendered pixels, or table values. A separate verification pass recorded opening **1,233 figures**. These are snapshot counts. Inline notebook comparisons are additional evidence and should be excluded when reconciling exported-file totals.

| File | How to use it |
|---|---|
| [REPORT.md](reproductions/backup-ctns-20261125/REPORT.md) and [summary.json](reproductions/backup-ctns-20261125/summary.json) | Recorded snapshot, counting categories, and blockers |
| [notebook-status.csv](reproductions/backup-ctns-20261125/notebook-status.csv) | Start here. The `run` column points to the selected attempt. Check `execution`, `comparison`, `execution_fixes`, `analysis_notes`, and `failure`. |
| [artifact-comparisons.csv](reproductions/backup-ctns-20261125/artifact-comparisons.csv) | Per-artifact paths, historical counterparts, hashes, comparison outcomes, and details. Includes inline evidence and missing-output rows. |
| [attempts.csv](reproductions/backup-ctns-20261125/attempts.csv) | Earlier attempts, retries, partial executions, and the selected flag |
| [backup-file-inventory.csv](reproductions/backup-ctns-20261125/backup-file-inventory.csv) and [scope.csv](reproductions/backup-ctns-20261125/scope.csv) | Historical inventory, including files used as inputs and unassigned files, plus notebook scope and source comparison |
| [scope.json](reproductions/backup-ctns-20261125/scope.json) and [DEPENDENCIES.md](reproductions/backup-ctns-20261125/DEPENDENCIES.md) | Expected dependency paths and reconstructed environments |
| [artifact-verification.json](reproductions/backup-ctns-20261125/artifact-verification.json) and [fresh-fit-diagnostics.csv](reproductions/backup-ctns-20261125/fresh-fit-diagnostics.csv) | Prior file checks and diagnostics for newly sampled fits |
| [scripts/](reproductions/backup-ctns-20261125/scripts/) | Runner, execution fixes, comparison logic, and reporting code |

For each selected attempt, inspect `manifest.json`, `environment.json`, `execution.log`, `execution.json`, and `comparison.json` where present. `source.ipynb` snapshots the regular project notebook at the start of that attempt. The historical notebook is the separate `backup_notebook` entry in the CSV. Compare source to executed for changes made during the run, and historical to executed for review against the reference. Use artifact comparisons to assess actual exports.

### Open a comparison by line number

From the repository root, add the batch scripts to your shell's search path:

```sh
export PATH="$PWD/recovery-audit/reproductions/backup-ctns-20261125/scripts:$PATH"
artifact_reviewer 3
```

Use the original physical line number in `artifact-comparisons.csv`, counting the header as line 1. The reviewer prints the comparison and opens the two artifacts. For inline results, it opens disposable notebook copies in JupyterLab and jumps to the cell when an ID is available. It remembers notebook pairs it has opened during the session. Run `artifact_reviewer --reopen 3` to open a fresh pair or jump to a different cell by supplying its comparison line. Run `artifact_reviewer --stop` to stop the reviewer's servers.

## Review priorities

Use the `reproduction_scope` column in [notebook-coverage.csv](notebook-coverage.csv) to exclude retired notebooks from follow-up. The bibliography notebook is out of scope as a one-off BibTeX cleanup utility. Its prior batch result remains part of the historical counts.

1. **Trace sigmoid-4 first.** In `2023-09-26-cell-bayes-assays`, there are two distinct pieces of evidence. The focused rerun regenerated `named-figure/prior-posterior-curves-sigmoid-4.png`. The vault reconciliation identifies the preserved fresh and older versions under `/home/attila/projects/CTNS/recovered-figures/2026-11-25/`. It records qualitative agreement, a pixel difference, and 27 divergences in the fresh fit. The later broader batch also exported a sigmoid-4 PNG and PDF, both with render differences in its CSV. Check fit provenance separately for each. The broader report also lists a posterior curve unavailable because there was no archived fit for the BV2/MTT combination.
2. **Check the partial runs.** Rank aggregation reached cell 42 in the selected replay. The separate [full-run log](reproductions/backup-ctns-20261125/rank-full-run.log) points to the later attempt. At handoff its execution log ends at cell 43, with no completion established. The two g:Profiler notebooks replayed local exports from archived enrichment tables. Live queries and some plots remain unverified.
3. **Review the 12 excluded study notebooks separately.** Cross-check the target list, vault reconciliation, promotion reports, and surviving exports. Open representative water-maze and cytokine figures from their current paths and compare hashes, logs, and notebook outputs. Some prior temporary worktrees may be gone. Keep copied historical outputs and freshly generated outputs distinct in the findings.
4. **Check the scope of output claims.** Compare notebook export calls and target declarations with the backup inventory and artifact CSV. Inspect missing references, unpaired exports, and a sample of claimed matches. Table comparisons used relative tolerance `1e-8` and absolute tolerance `1e-10`. Review visual mismatches for scientific differences as well as rendering changes. Identify cached posterior fits and assess identity and inference diagnostics separately from execution and export agreement.
5. **Check durability.** Confirm which files are present and open at their recorded locations. The batch directory and several `recovered-results/` directories were untracked at handoff. Check actual backup coverage before making durability claims. Treat a recorded path in a temporary worktree as evidence to investigate.

Return a short verdict first, then an evidence table with notebook, expected artifact, current verified path, origin, backup agreement, and remaining gap. Distinguish historical copies, surviving verified reruns, documented reruns with missing exports, and outputs with no rerun evidence. Call out any discrepancy between the notes and what you can verify on disk.
