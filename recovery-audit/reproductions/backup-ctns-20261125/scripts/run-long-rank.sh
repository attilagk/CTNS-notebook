#!/usr/bin/env bash
set -euo pipefail
base="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python=/home/attila/miniconda3/envs/old-base/bin/python
export PYTHONDONTWRITEBYTECODE=1
date -u +'%FT%TZ' > "$base/rank-full-started.txt"
"$python" "$base/scripts/run.py" --kind r --apply-fixes --jobs 1 --run-timeout 108000 --cell-timeout 79200 2021-12-31-rank-aggregation
"$python" "$base/scripts/report.py"
"$python" "$base/scripts/verify.py"
date -u +'%FT%TZ' > "$base/rank-full-finished.txt"
