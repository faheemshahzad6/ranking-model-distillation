#!/usr/bin/env bash
# Runs every stage in order. RMD_SMOKE=1 runs the same pipeline on a small slice in a few minutes.
set -euo pipefail
cd "$(dirname "$0")/.."
export TOKENIZERS_PARALLELISM=false
if [ "${RMD_SMOKE:-}" = "1" ]; then
  # 20 dev queries are too few for the teacher rule to be stable, so the smoke run pins the teacher.
  export RMD_TEACHER="${RMD_TEACHER:-Alibaba-NLP/gte-reranker-modernbert-base}"
  export RMD_FRACTIONS="${RMD_FRACTIONS:-1.0}"
fi
uv run scripts/prepare_data.py
uv run scripts/choose_teacher.py
uv run scripts/baseline.py
uv run scripts/mine.py
for fraction in ${RMD_FRACTIONS:-0.25 0.5 1.0}; do
  uv run scripts/train.py --fraction "$fraction"
  uv run scripts/evaluate.py --fraction "$fraction"
done
# One variation, judged on dev only: two epochs instead of one on all training queries.
uv run scripts/train.py --fraction 1.0 --epochs 2
uv run scripts/evaluate.py --fraction 1.0 --epochs 2
uv run scripts/speed.py
if [ "${RMD_SMOKE:-}" != "1" ]; then uv run scripts/make_tables.py; fi
