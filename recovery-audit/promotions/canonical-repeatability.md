# Canonical notebook repeatability

**Project closeout (2026-12-07).** The recovery and reproduction project is complete with documented limitations. The twelve approved repeatability promotions and the final four reruns supersede the remaining holds described here. See the [project closeout](../README.md) for the final review status and exceptions.

The twelve notebooks subsequently approved after side-by-side review are documented in the [approved promotion report](approved-repeatability-promotion.md). This page records their status at the end of the earlier verification pass.

This pass starts from the 32 notebooks still held after the reviewed batch and the four Bayesian historical replays. The existing review decisions and reference artifacts are preserved. The four earlier Bayesian replays and the three earlier partial promotions retain their documented scope.

Sixteen verified notebooks are installed at their canonical paths in the local `canonical-repeatability` branch. The installs preserve the reviewed outputs. The 16 remaining notebooks keep their prior canonical versions. Fourteen of those now have complete isolated rechecks. The September 2023 fitting notebooks were assessed from existing fit and run evidence.

## Installed notebooks

| Notebook | Environment | Exports checked | Inline outputs checked |
| --- | --- | ---: | ---: |
| `2021-07-01-high-conf-ADgenes` | Python 3.11 compatibility | 28 | 20 |
| `2021-08-04-guney-tools` | Python 3.11 compatibility | 14 | 13 |
| `2021-08-11-drugbank` | Python 3.11 compatibility | 6 | 5 |
| `2021-10-11-chembl-bindingdb` | `old-base` | 12 | 21 |
| `2021-10-24-chembl-query` | Python 3.11 compatibility | 7 | 11 |
| `2021-11-09-chembl-screen-v1` | `old-base` | 0 | 4 |
| `2021-11-18-proximity-run-benchmark` | Python 3.11 compatibility | 11 | 7 |
| `2021-12-02-proximity-various-ADgenesets` | `old-base` | 20 | 17 |
| `2021-12-13-chembl-drug-info` | Python 3.11 compatibility | 13 | 25 |
| `2022-01-14-rank-aggregation` | R 4.4.3 | 1 | 6 |
| `2022-08-22-dream-modules` | Python 3.11 compatibility | 10 | 11 |
| `2022-09-21-cell-based-assays` | Python 3.11 compatibility | 22 | 30 |
| `2023-02-06-AD-subtypes-active-reactions` | `old-base` | 27 | 24 |
| `2023-02-22-bayes-logi-model-fitting` | `old-base` | 0 | 1 |
| `2023-03-03-Y-AU-AI-boxplots` | `old-base` | 4 | 6 |
| `2023-08-25-imat-validation` | Python 3.11 compatibility | 0 | 5 |

The AD gene-set exports match by membership and multiplicity. Their writers now sort genes, and the verified exports use new filenames to preserve earlier downstream inputs. The Guney tables match by gene identifier. Both degree plots preserve all 24 labeled bar widths and colors. Tied degrees now sort by gene symbol. The boxplot notebook's strip plot preserves all 26 plotted vertical coordinates in each group and the axis and legend labels. Horizontal jitter varies between runs. The rank CSV matched byte for byte, and the plotted Kendall curve matched pixel for pixel within the axes. Run times and the plot font can vary.

The dedicated output files `merged-proximity-chembl-verified-replay.csv`, `ranked-chembl-ids-verified-replay.csv`, and `aggregated-ranks-verified-replay.csv` preserve the earlier CSVs used by downstream analyses. Rank aggregation reads separately named, checksum-verified copies of the two archived ChEMBL inputs. The UniChem mapping used by BindingDB and the ChEMBL screen is `chembl2drugbank-backup-20261125.tsv`. The ChEMBL query uses the same restored mapping. Its Jaccard table matches after parsing the unordered target sets, and its verified export has a separate filename. The earlier mapping path contains a serialized symlink stub, which is preserved. The DREAM notebook reads the reviewed Pascal results from a versioned copy and writes a separately named output table for its enrichment results. The Bayesian logistic benchmark regenerates its plot from the archived `runtimes.csv`. Its values describe the historical benchmark.

## Run a canonical notebook

Use its own directory as the Jupyter working directory. Use the interpreter listed above for its kernel. For the older notebooks without an environment declaration in the target document, the interpreter is recorded in the replay receipt. On the recovery workstation, the Python 3.11 compatibility interpreter is `../resources/ctns-reproduction-dependencies/backup-20261125/compat311/bin/python` relative to the repository root. It uses the local CPython 3.11.15 installation. The rank notebook uses `r-runtime/bin/ctns-R` in the same bundle, with TopKLists 1.0.8. Start that kernel with `--slave -e 'IRkernel::main()' --args '{connection_file}'`.

For Python, set the import paths from the repository root before starting the kernel. Add the `downloaded-py312` layer for `old-base` only.

```sh
project_notebooks="$PWD"
ctns_bundle="$project_notebooks/../resources/ctns-reproduction-dependencies/backup-20261125"
export PYTHONPATH="$project_notebooks/src:$HOME/src:$ctns_bundle/converted"
# For old-base only
# export PYTHONPATH="$PYTHONPATH:$ctns_bundle/downloaded-py312"
```

The local compatibility runtimes, scientific inputs, and sibling results need separate backup. The receipts and logs are under `../results/ctns-canonical-repeatability-audit/`. The [machine-readable report](canonical-repeatability.json) gives the selected run, input and output checksums, comparison results, and remaining status for each candidate. The reviewed batch and bibliography records remain available as historical evidence.

## Remaining work

- **QPS summary and April 21 Bayesian replay.** All 138 QPS exports matched, and the sole inline difference was a generated row index. The April 21 replay matched with sampling disabled. Its archive contains divergences in 276 of 335 fits, up to 599 of 4,000 draws. Promoting either replay requires a decision about how to present their dependence on the archived fits. The QPS summary also depends on the April 29 fits.
- **April 29 and September fits.** The April 29 replay ran without sampling, with 10 export and 5 inline differences. Its archive contains divergences in 106 of 140 fits, up to 185 of 4,000 draws. The September 13 run preserved 32 new fits, with divergences in 25 and a maximum of 335. The broader September 26 run mixes archived and newly sampled fits. The archived collection has divergences in 62 of 94 fits, up to 3,290 of 4,000 draws. It also lacks the BV2/MTT fit needed for one posterior curve. The focused sigmoid-4 run has separate evidence.
- **Remaining comparison differences.** The table in the JSON report includes all 12 remaining cases with output differences. The Bayesian-versus-frequentist notebook now runs. Its three rankings agree throughout the displayed aggregate table, while the Dunnett scores differ by up to 0.011285 in that table. The mixed-effects notebook still has four differing exported numerical tables. The iMAT variance plot chooses random reactions and its function currently uses the astrocyte frame even when the panel label changes. The intended per-panel input needs confirmation before changing it.
- **Three separate review decisions.** The APOE logistic notebook's four recorded table differences are two date/time differences and two displayed coefficients that differ by 0.000001. All ranks or scientific conclusions should be assessed against the recorded tables before updating its blank review field. The subtype random-effects notebook has three generated artifacts and needs an agreed reference. The rejected GO ranking remains on hold. The historical run used `topGO` 2.38.1 and `GO.db` 3.10.0, whereas recovery used `topGO` 2.58.0 and `GO.db` 3.20.0. The runs scored 1,110 and 964 terms respectively. The recorded annotation and runtime differences are candidates for the ranking change.
