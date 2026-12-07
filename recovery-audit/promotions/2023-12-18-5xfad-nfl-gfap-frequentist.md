# 2023-12-18-5xfad-nfl-gfap-frequentist: local promotion

**Project closeout (2026-12-07).** The recovery and reproduction project is complete with documented limitations. This document describes the stage it recorded. See the [project closeout](../README.md) for the final review status and exceptions.

Promoted successful execution-only rerun from reproduction commit 922c808. Fresh base kernel reran all 18 code cells successfully from canonical source in an isolated mirrored layout. No MCMC/cache required. Only source change is removal of connection-info cell; scientific code retained. Reference targets not assessed by explicit user instruction. Statsmodels reports singular random-effects covariance and an MLE boundary convergence warning; these remain unresolved scientific/inference-quality limitations, not execution failures. Canonical external inputs/results untouched.

Evidence: `recovery-audit/reproductions/rerun-2023-12-18-5xfad-nfl-gfap-frequentist-20261108/verification-manifest.json`. No push, PR or merge performed.
