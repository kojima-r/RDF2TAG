#!/bin/bash
# Repeatedly invokes run_all_benchmarks.py so newly-pipeline-completed datasets (produced by
# ../run_all_datasets.py, running concurrently) get picked up for benchmarking without needing to
# be manually relaunched -- each pass is a full, resumable sweep over every dataset currently ready
# (../data03/<name>/*.tag.tsv present); a pass that finds nothing new to do finishes in seconds.
#
# Usage: nohup ./run_all_benchmarks_loop.sh > logs/run_all_benchmarks_loop.log 2>&1 &
set -u
cd "$(dirname "$0")"
SLEEP_SECONDS="${SLEEP_SECONDS:-1800}"

while true; do
  echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) starting a run_all_benchmarks.py sweep ==="
  python3 run_all_benchmarks.py
  echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) sweep done, sleeping ${SLEEP_SECONDS}s ==="
  sleep "$SLEEP_SECONDS"
done
