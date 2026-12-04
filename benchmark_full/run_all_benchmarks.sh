#!/bin/bash
# One-shot sweep: runs run_all_benchmarks.py once over every dataset that has completed the
# 00-04 pipeline (../data03/<name>/*.tag.tsv present), then exits. Safe to re-run any time --
# each (dataset, split, model) already recorded in results/results_<dataset>.jsonl is skipped.
#
# Usage: ./run_all_benchmarks.sh
set -u
cd "$(dirname "$0")"

echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) starting a run_all_benchmarks.py sweep ==="
python3 run_all_benchmarks.py
echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) done ==="
