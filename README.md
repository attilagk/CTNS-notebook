# CTNS research notebooks

The dated directories contain the canonical CTNS Jupyter notebooks and selected figures. Shared Python helpers live in `src/`. The notebooks use a project layout with data in `../resources/` and generated results and posterior draws in `../results/`, relative to this repository.

## Run a notebook

1. Find the notebook's target artifacts and declared Conda environment in the [target artifact catalog](recovery-audit/target-artifacts/target-artifacts.md). For a notebook without a declaration there, check its selected run or promotion report for the recorded interpreter.
2. Open the canonical notebook in Jupyter and use its own directory as the kernel's working directory. Select a kernel backed by the recorded interpreter. Follow the notebook's promotion report for any additional Python import paths, compatibility packages, or archived fits.
3. Keep new verification outputs separate from canonical results until you have compared them with the declared targets. See [repository working conventions](AGENTS.md).

The recovery and reproduction project is complete with documented limitations. For the project history, review status, replay exceptions, and storage requirements, see the [recovery audit](recovery-audit/README.md).
