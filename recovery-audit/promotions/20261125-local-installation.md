# Local installation of recovered notebooks and exports

**Project closeout (2026-12-07).** The recovery and reproduction project is complete with documented limitations. This document describes the stage it recorded. See the [project closeout](../README.md) for the final review status and exceptions.

The 12 study notebooks are accessible in their canonical top-level notebook directories. Seven canonical notebooks display the successful November 25 runs. The June 26 probe notebook displays its November 7 run. The four other study notebooks retain their earlier promoted executions. The focused sigmoid-4 notebook is available as `2023-09-26-cell-bayes-assays/2023-09-26-cell-bayes-assays-sigmoid-4-reproduced.ipynb`.

The canonical notebooks retain their existing source cells and metadata. The installer copied the executed outputs and execution counts after comparing code cells. It excluded the temporary maze sampling guard and June probe import bootstrap. The focused sigmoid copy retains the original run record.

Each notebook's `named-figure/` contains the selected exports. Its `recovered-results/` holds the copied run data, tables and fits where available. The existing sibling results and caches remain in place for normal execution. Historical runs and their ancillary artifacts remain in the audit. Files displaced by installation are preserved under `20261125-displaced-local-files/` in this directory.

The JSON receipt records 568 installed paths, including 313 figure exports and nine executed notebooks. All installed paths were checked against their expected SHA-256 digest and source modification time. This installation uses the existing run evidence and does not establish new scientific agreement.
