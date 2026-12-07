# Reproduction dependencies

**Project closeout (2026-12-07).** The recovery and reproduction project is complete with documented limitations. This document describes the stage it recorded. See the [project closeout](../../README.md) for the final review status and exceptions.

The original notebooks span Python 3.8–3.12 and R 3.6. The runs record the interpreter actually used in each manifest, the import probe, and, for later runs, the installed package versions. The compatibility environment uses Python 3.11, pandas 1.5.3, NumPy 1.23.5, Matplotlib 3.6.3 and Seaborn 0.12.2. The R environment uses R 4.4 and IRkernel. Compatibility changes apply in the run workspace.

- Network proximity runs use a Python 3 compatibility copy of Guney's toolbox at commit `b662ce66f5e0825eadca02aeed8844a39de43b16`. The conversion and local compatibility changes are preserved under `dependencies/converted/`. The 2021-09-25 CLI run uses the CTNS helper from commit `25d268a` to match the archived configuration. [Guney toolbox source](https://github.com/emreg00/toolbox)
- Rank aggregation uses TopKLists 1.0.8 at source commit `3d5c0172e44156db6647ef5f692208d811a6c38c`. [CRAN package record](https://cran.r-project.org/web/packages/TopKLists/index.html)
- The Cytoscape notebook uses the installed Cytoscape 3.9.1 application in a private virtual display and local network namespace. Java 11 and py4cytoscape 0.0.11 are in the audit dependencies. The backup identifies py4cytoscape 0.0.11 and Cytoscape 3.8.2. [Cytoscape 3.9.1 manual](https://manual.cytoscape.org/_/downloads/en/3.9.1/pdf/)
- The Statannotations demonstration uses the upstream public `tips.csv` fixture. [Seaborn fixture](https://github.com/mwaskom/seaborn-data/blob/master/tips.csv)

The two g:Profiler downstream replays use archived results directly. They preserve new export files and their comparisons under the relevant runs. The original service-dependent attempts are also preserved.
