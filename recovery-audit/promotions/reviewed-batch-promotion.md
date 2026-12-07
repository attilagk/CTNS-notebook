# Reviewed CTNS batch promotion

**Project closeout (2026-12-07).** The recovery and reproduction project is complete with documented limitations. Later promotions supersede the holds in this table. The closeout lists the three retained canonical versions and the scope of the partial replays. See the [project closeout](../README.md) for the final review status and exceptions.

Installed 17 complete and 3 partial notebooks after fresh-kernel checks.
The partial notebooks document the covered stage and omitted work in their first cell.
The source runs and review CSV remain the evidence for the reviewed outputs. Exact copies of those outputs were installed.
Sibling results and resources, displaced outputs, and full execution logs require separate backup.
For legacy Python notebooks marked with a dependency bundle, add its `converted/` and `downloaded-py312/` directories to `PYTHONPATH` after the normal project helpers.
R verification used the recovered R 4.4 and IRkernel environment with the recorded packages.

The durable verification logs and displaced files are under `../results/ctns-reviewed-promotion-audit/` relative to the notebook repository. Legacy Python dependencies are under `../resources/ctns-reproduction-dependencies/backup-20261125/`. The rank-aggregation desktop export now lives at `../results/2021-12-31-rank-aggregation/test-cemc-topk.csv`.

Ten prior notebook installations matched their recorded notebook checksums. The eight from PR #21 also matched all 82 installed artifact checksums. The two destination conflicts below preserve outputs or inputs used by other verified installations. See the manifest for the specific paths.

The iPSC notebook completed a fresh run and was accepted on the recorded manual review. The batch had no assessed historical counterpart for it.

[Checksums, paths, and verification results](reviewed-batch-promotion.json)

| Notebook | Status | Evidence or blocker |
|---|---|---|
| `2021-06-14-proximity` | promoted | Fresh run preserved the table rows, unordered gene set, observed distances and proximity score direction. Monte Carlo summary values differed, consistent with the reviewed proximity caveat. |
| `2021-07-01-high-conf-ADgenes` | held | TypeError: Passing a set as an indexer is not supported. Use a list instead. |
| `2021-08-04-guney-tools` | held | Fresh execution completed. 8 export and 8 inline differences in fresh comparison |
| `2021-08-11-drugbank` | held | The legacy code uses a NumPy alias removed from the declared environment. |
| `2021-09-02-asthma-drugs` | promoted | Accepted after manual review. The fresh run matched all 24 target and condition pairs and raw distances. One p-value crossed 0.05 (0.0492 to 0.0527). The installed outputs are the reviewed copies. |
| `2021-09-15-proximity-summary` | held | Fresh execution completed. 12 export and 6 inline differences in fresh comparison |
| `2021-09-25-parallel` | held | OSError: [Errno 30] Read-only file system: '/tmp/2026-12-06T23:25:58.208648.p' |
| `2021-09-28-drugbank-screen-v1` | promoted | Fresh run matched after normalizing unordered set fields and row order in the extended CSV. |
| `2021-10-04-CMap-discussion` | held | TypeError: agg function failed [how->mean,dtype->object] |
| `2021-10-11-chembl-bindingdb` | held | 1 current inputs differ from reviewed run |
| `2021-10-18-py4cytoscape` | held | ModuleNotFoundError: No module named 'toolbox' |
| `2021-10-24-chembl-query` | held | 1 current inputs differ from reviewed run |
| `2021-11-09-chembl-screen-v1` | held | 1 current inputs differ from reviewed run |
| `2021-11-18-proximity-run-benchmark` | held | Fresh execution completed. 8 export and 3 inline differences in fresh comparison |
| `2021-11-28-ad-de-genes-apoe` | previous | existing promotion evidence |
| `2021-11-30-proximity-cmap` | promoted | fresh comparison passed |
| `2021-12-02-proximity-various-ADgenesets` | held | protected destination or changed source |
| `2021-12-04-ad-subtypes` | previous | existing promotion evidence |
| `2021-12-08-apoe-de-genes-tunahan` | promoted | fresh comparison passed |
| `2021-12-11-bbb-permeability` | previous | existing promotion evidence |
| `2021-12-13-chembl-drug-info` | held | Fresh execution completed. 8 export and 11 inline differences in fresh comparison |
| `2021-12-31-rank-aggregation` | promoted partial | Reproduced the local stages through cell 42. The archived notebook records roughly 10 and 6.5 hours for the two CEMC fits in cell 43. Those fits and downstream comparisons need the full run. Fresh verification completed the replay through original cell 42. All 168 rendered PDFs and both ChEMBL CSVs matched. Two breast-cancer CSVs and the test CEMC table differed, along with seven inline comparisons, including rankings and times. The installed outputs are the exact reviewed copies. |
| `2022-01-14-rank-aggregation` | held | protected destination or changed source |
| `2022-01-14-top-drugs` | previous | existing promotion evidence |
| `2022-01-31-single-cell-de-genes` | promoted | fresh comparison passed |
| `2022-02-01-AD-DE-gene-sets` | promoted | fresh comparison passed |
| `2022-02-22-twas-update` | promoted | fresh comparison passed |
| `2022-02-25-dilara-rmta-geneset` | promoted | fresh comparison passed |
| `2022-02-28-rat-study` | previous | existing promotion evidence |
| `2022-04-04-dilara-drug-rediscovery` | held | 1 current inputs differ from reviewed run |
| `2022-05-09-AD-drugs` | promoted | fresh comparison passed |
| `2022-05-13-GO-new-AD-drugs` | excluded | Review rejected the reproduction |
| `2022-05-17-geneset-subtract` | promoted | fresh comparison passed |
| `2022-05-23-functional-enrichment` | promoted partial | Regenerated local enrichment-map exports from archived g:Profiler result tables. Live enrichment queries and plots remain unverified. |
| `2022-08-11-pascal` | promoted | fresh comparison passed |
| `2022-08-22-dream-modules` | held | TypeError: Passing a set as an indexer is not supported. Use a list instead. |
| `2022-08-31-dream-modules-gprofiler` | promoted partial | Regenerated the workbook from the archived results table. The g:Profiler service query and plot were outside this partial replay. |
| `2022-09-21-cell-based-assays` | held | Fresh execution completed. 17 export and 10 inline differences in fresh comparison |
| `2022-09-26-selected-drugs` | held | TypeError: Passing a set as an indexer is not supported. Use a list instead. |
| `2022-09-30-tutorial` | promoted | fresh comparison passed |
| `2022-10-07-AD-subtypes-rMTA` | previous | existing promotion evidence |
| `2022-11-09-rat-metabolites` | held | TypeError: Passing a set as an indexer is not supported. Use a list instead. |
| `2022-12-12-rat-metabolites` | promoted | fresh comparison passed |
| `2022-12-13-rat-metabolites` | held | Fresh execution completed. 0 export and 21 inline differences in fresh comparison |
| `2022-21-10-mathys-iMAT` | held | Fresh execution completed. 2 export and 1 inline differences in fresh comparison |
| `2023-01-06-mixed-model-metab` | held | Fresh execution completed. 52 export and 27 inline differences in fresh comparison |
| `2023-02-01-bibliography` | excluded | retired BibTeX utility |
| `2023-02-06-AD-subtypes-active-reactions` | held | Two isolated fresh attempts reached the verification time limit before completing. |
| `2023-02-10-gem-subsystems` | promoted | fresh comparison passed |
| `2023-02-22-bayes-logi-model-fitting` | held | fit provenance or fresh runtimes.csv still unresolved |
| `2023-03-03-Y-AU-AI-boxplots` | held | Fresh execution completed. 2 export and 1 inline differences in fresh comparison |
| `2023-04-14-AD-subtype-specificity` | previous | existing promotion evidence |
| `2023-04-20-cell-based-assays` | previous | existing promotion evidence |
| `2023-08-25-imat-validation` | held | ModuleNotFoundError: No module named 'sympy' |
| `2023-09-05-ipsc-results` | promoted | fresh comparison passed |
| `2023-09-13-cell-based-assays-bayes` | held | fit provenance or fresh runtimes.csv still unresolved |
| `2023-09-26-cell-bayes-assays` | held | fit provenance or fresh runtimes.csv still unresolved |
| `2023-10-13-5xfad-maze` | excluded | No review approval on this row |
| `2023-11-07-5xfad-maze-latency` | excluded | No review approval on this row |
| `2023-11-07-5xfad-maze-test-probe` | excluded | No review approval on this row |
| `2023-11-15-5xfad-nfl-gfap` | excluded | No review approval on this row |
| `2023-11-19-cell-based-assays` | promoted | Fresh run matched after comparing the displayed test items as unordered rows. |
| `2023-12-18-5xfad-nfl-gfap-frequentist` | previous | existing promotion evidence |
| `2024-01-05-5xfad-nfl-frequentist` | excluded | No review approval on this row |
| `2024-01-08-apoe-logistic-regression` | excluded | No review approval on this row |
| `2024-01-21-cell-bayes-assays-dim` | held | fit provenance or fresh runtimes.csv still unresolved |
| `2024-02-14-cell-bayes` | held | fit provenance or fresh runtimes.csv still unresolved |
| `2024-02-29-Y-maze` | excluded | No review approval on this row |
| `2024-03-04-cell-bayes-vs-frequentist` | held | FileNotFoundError: [Errno 2] No such file or directory: '/Users/jonesa7/CTNS/resources/cell-based-assays/experiment-controls2.csv' |
| `2024-04-09-qps-results-summary` | held | FileNotFoundError: [Errno 2] Unable to synchronously open file (unable to open file: name = '../../results/2023-09-26-cell-bayes-assays/idatadf/idata-0.nc', errno = 2, error message = 'No such file or directory', flags = 0, o_flags = 0) |
| `2024-04-21-cell-bayes` | held | fit provenance or fresh runtimes.csv still unresolved |
| `2024-04-29-cell-bayes` | held | fit provenance or fresh runtimes.csv still unresolved |
| `2024-05-09-cell-bayes` | held | fit provenance or fresh runtimes.csv still unresolved |
| `2024-05-14-cell-bayes` | held | fit provenance or fresh runtimes.csv still unresolved |
| `2024-05-20-nfl-modeling` | excluded | No review approval on this row |
| `2024-06-04-5xfad-behavior-CO28154` | excluded | No review approval on this row |
| `2024-06-26-mwm-test-probe-CO28154` | excluded | No review approval on this row |
| `2024-08-08-biochemistry` | excluded | No review approval on this row |
| `2024-08-08-biochemistry` | previous | existing promotion evidence |
| `2024-11-11-cytokines` | excluded | No review approval on this row |
| `2025-05-25-ad-subtype-random-fx` | excluded | No review approval on this row |
