# CTNS backup batch promotion

**Project closeout (2026-12-07).** The recovery and reproduction project is complete with documented limitations. This document describes the stage it recorded. See the [project closeout](../README.md) for the final review status and exceptions.

The pre-promotion checkpoint is `09b65de` on `origin/promote-ctns-verified-batch`. The promotion replaced eight canonical notebooks and installed 82 matching batch exports at their original relative paths. The notebook repository contains 50 figures. The other 32 exports live in the sibling project results and resources trees. The source runs remain available.

Each promoted notebook completed in a fresh `old-base` kernel in an isolated project layout, using the environment recorded for it in the batch scope. These notebooks have no entries in the study-specific target document. Validation used the batch export inventory and the recorded historical comparisons. Each regenerated export matched the selected batch export by checksum, decoded pixels, or rendered PDF. The rat study matched both displayed tables and declares no exported files. The installed notebook and export hashes were then checked at their permanent paths.

| Notebook | Executed code cells | Installed exports |
|---|---:|---:|
| `2021-11-28-ad-de-genes-apoe` | 2 | 6 |
| `2021-12-04-ad-subtypes` | 3 | 15 |
| `2021-12-11-bbb-permeability` | 4 | 2 |
| `2022-01-14-top-drugs` | 21 | 23 |
| `2022-02-28-rat-study` | 3 | 0 |
| `2022-10-07-AD-subtypes-rMTA` | 2 | 4 |
| `2023-04-14-AD-subtype-specificity` | 16 | 9 |
| `2023-04-20-cell-based-assays` | 4 | 23 |

The APOE notebook now reads the two byte-identical publisher workbooks in place of unreadable legacy paths. The rat notebook now reads the recovered `resources/rat-metabolites/Rat-study/` paths. The promotion removed the obsolete `%connect_info` cells. It restored 23 missing inputs from checksum-verified historical copies, including upstream tables, workbooks, and the two rat signal files. No existing input was overwritten.

Six other notebooks from the all-matches category remain outside this promotion. Four cell-assay notebooks rely on archived posterior fits whose identity and inference have not been verified. The bibliography notebook lacks `bibtexparser` in `old-base`. The logistic-model benchmark replay consumed the historical `runtimes.csv`, so the declared output still lacks a fresh reproduction. The other batch outcomes remain recorded in the notebook status and artifact-comparison files.

[Per-notebook validation and installed-file receipts](verified-batch-promotion.json)
