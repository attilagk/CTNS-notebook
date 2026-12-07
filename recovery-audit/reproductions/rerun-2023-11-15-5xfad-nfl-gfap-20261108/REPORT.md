# 2023-11-15-5xfad-nfl-gfap: execution-only rerun

**Project closeout (2026-12-07).** The recovery and reproduction project is complete with documented limitations. This document describes the stage it recorded. See the [project closeout](../../README.md) for the final review status and exceptions.

Fresh base kernel completed 25 code cells without an unhandled error. No scientific code changes; removed `%connect_info` for promotion. Source notebook suppresses warnings globally and catches polynomial-fit LinAlgError; these original behaviors are retained, so execution success does not establish every regression succeeded. No MCMC. Reference artifacts not assessed by user request. Inputs and canonical results were not modified. See reproduction-manifest.json for hashes, interpreter, versions and generated artifacts.
