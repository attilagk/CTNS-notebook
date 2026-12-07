# Reviewed Bayesian historical replays

**Project closeout (2026-12-07).** The recovery and reproduction project is complete with documented limitations. This document describes the stage it recorded. See the [project closeout](../README.md) for the final review status and exceptions.

The four canonical notebooks replay the archived PyMC draws and preserve the user-reviewed notebook outputs. Their first cells describe the sampling warning. The original branches that automatically sampled and wrote fits on a missing archive index were replaced with direct archive loads. If an index or draw file is missing, the replay fails with the missing path. Git history retains the original fitting entry points.

| Notebook | Selected run | Fits with divergences | Worst divergent draws out of 4,000 |
| --- | --- | ---: | ---: |
| `2024-01-21-cell-bayes-assays-dim` | `20261126T025358738825Z` | 36 of 45 | 265 |
| `2024-02-14-cell-bayes` | `20261126T025130569484Z` | 65 of 75 | 557 |
| `2024-05-09-cell-bayes` | `20261126T024223466112Z` | 89 of 134 | 3,605 |
| `2024-05-14-cell-bayes` | `20261126T024224196622Z` | 359 of 478 | 527 |

The January notebook also reads the September 2023 collection. It has divergences in 62 of 94 archived fits, with a maximum of 3,290 of 4,000 draws. Counts describe the indexed collections. The notebooks apply their historical fit-selection rules, and the May 14 notebook specifies an empty exclusion list. This replay does not establish the original per-fit model, input and sampler identity or the reliability of the posterior summaries.

## Replay and storage

Run each notebook from its own directory with the `bayes` interpreter and the repository's `src/` on the Python import path. The four notebooks have no entries in the target artifact document. The environment and comparisons come from the selected runs in [the batch status](../reproductions/backup-ctns-20261125/notebook-status.csv). January and February use Seaborn 0.12.2. On the recovery workstation, the compatible package is beside the project resources. For those two notebooks, add the compatibility directory at the start of the kernel's Python path.

```sh
# From the notebooks repository root
export PYTHONPATH="$PWD/../resources/ctns-reproduction-dependencies/backup-20261125/bayes-compat:$PWD/src:$HOME/src"
```

Archive indexes and NetCDF draws are under `../results/<notebook>/idatadf/` or `../results/<notebook>/idatas/`, with the January dependency under `../results/2023-09-26-cell-bayes-assays/`. These draws are external replay inputs and require separate backup. The shared helper uses project-relative paths for local assay inputs and preserves treatment-by-parameter columns for its wide diagnostics. The scientific model definitions, seeds and historical exclusion rules are unchanged.

The [verification receipt](reviewed-bayesian-replays.json) records input and draw hashes, fresh comparisons and any displaced exports. The local results audit holds displaced export copies under `../results/ctns-reviewed-bayesian-replay-audit/displaced/`.

All four selected replays completed in fresh kernels with `pymc.sample` instrumented to fail if called. All 199 compared inline outputs matched. Of the 138 reviewed figure files, all 69 PNGs matched byte for byte and all 69 PDFs rendered identically. Installation restored 905 missing inputs and compatibility files, including 826 indexed posterior files. No existing figure needed a displaced copy.
