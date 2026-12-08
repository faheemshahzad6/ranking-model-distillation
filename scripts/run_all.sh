#!/usr/bin/env bash
# Runs every stage in order. RMD_SMOKE=1 runs the same pipeline on a small slice in a few minutes.
set -euo pipefail
cd "$(dirname "$0")/.."
export TOKENIZERS_PARALLELISM=false
uv run scripts/prepare_data.py
uv run scripts/choose_teacher.py
uv run scripts/baseline.py
uv run scripts/mine.py
for fraction in ${RMD_FRACTIONS:-0.25 0.5 1.0}; do
  uv run scripts/train.py --fraction "$fraction"
  uv run scripts/evaluate.py --fraction "$fraction"
done
uv run scripts/make_tables.py
