# Promotion of the twelve approved repeatability runs

**Project closeout (2026-12-07).** The recovery and reproduction project is complete with documented limitations. This document describes the stage it recorded. See the [project closeout](../README.md) for the final review status and exceptions.

The fresh saved outputs reviewed in the artifact reviewer are installed at the canonical notebook paths. All twelve isolated executions completed. The review approved the recorded output differences. The [earlier repeatability report](canonical-repeatability.md) and the per-notebook comparisons preserve those differences and their context.

The installer checked the saved notebook and export hashes, validated notebook structure, and checked installed copies against their sources. The installed copies have a review note and, where needed, versioned input paths. All twelve subsequently completed a [fresh Run All from their final canonical paths](approved-repeatability-fresh-run.md).

| Notebook | Interpreter | Exports installed | Export differences | Inline differences |
| --- | --- | ---: | ---: | ---: |
| `2021-09-15-proximity-summary` | Python 3.11 compatibility | 14 | 4 | 2 |
| `2021-09-25-parallel` | old-base | 1 | 1 | 1 |
| `2021-10-04-CMap-discussion` | Python 3.11 compatibility | 29 | 8 | 5 |
| `2021-10-18-py4cytoscape` | Python 3.11 compatibility | 3 | 1 | 2 |
| `2022-04-04-dilara-drug-rediscovery` | Python 3.11 compatibility | 2 | 0 | 1 |
| `2022-09-26-selected-drugs` | old-base | 16 | 8 | 11 |
| `2022-11-09-rat-metabolites` | old-base | 43 | 27 | 24 |
| `2022-12-13-rat-metabolites` | old-base | 10 | 0 | 21 |
| `2022-21-10-mathys-iMAT` | old-base | 2 | 2 | 1 |
| `2023-01-06-mixed-model-metab` | Python 3.11 compatibility | 52 | 32 | 0 |
| `2024-03-04-cell-bayes-vs-frequentist` | bayes | 12 | 11 | 9 |
| `2024-04-29-cell-bayes` | bayes | 27 | 10 | 5 |

## Run requirements

Use the notebook directory as the working directory. The exact interpreters are in the [installation record](approved-repeatability-promotion.json). Use the import paths in the [repeatability report](canonical-repeatability.md). The Cytoscape notebook also needs a running Cytoscape service and compatible py4cytoscape. The reviewed run used the audit’s Cytoscape service launcher and compatibility package.

Archived inputs with different contents from existing project files have versioned filenames. In particular, the December rat-metabolite notebook reads the pre-update November summary from a versioned copy. Displaced exports are preserved by checksum in `../results/ctns-canonical-repeatability-audit/approved-promotion-displaced/`.

The April 29 Bayesian notebook is a historical replay using its archived NetCDF files under `../results/2024-04-29-cell-bayes/idatas/`. The archive contains divergences in 106 of 140 fits, up to 185 of 4,000 draws per fit. The notebook carries this warning. Keep the NetCDF files in the external results backup.

The Mathys iMAT variance plot retains the reviewed random reaction selection and the current use of the astrocyte frame in each panel.

The run receipts retain historical helper hashes. Since those hashes were recorded, `repos_tools.py` replaced a deprecated NumPy string alias and `cellbayesassay.py` received path and diagnostics compatibility fixes. The canonical run manifests record the helpers used for each fresh run. The November rat-metabolite retry includes the pandas compatibility fix in `ratmetab.py`.
