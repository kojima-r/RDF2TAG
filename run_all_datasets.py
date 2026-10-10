#!/usr/bin/env python3
"""Master driver: runs run_pipeline.py (download -> 00-04 -> summaries) for every dataset
discovered at https://rdfportal.org/pub/ntriples/ (see rdfportal_registry.py), one at a time.

Resumable/interruption-safe at two levels: run_pipeline.py itself skips any stage that already
completed (marker files under .pipeline_state/<dataset>/), and this driver skips any dataset whose
pipeline already fully completed (or was found EMPTY) on a previous run. A dataset whose pipeline
fails is logged and skipped -- one bad dataset never blocks the rest of the sweep. Progress and a
final summary are printed to stderr; run under `nohup ... &` for an unattended multi-dataset sweep.

Usage:
    python3 run_all_datasets.py                  # every dataset discovered at the portal root
    python3 run_all_datasets.py --datasets chembl rhea hgnc
    python3 run_all_datasets.py --refresh-list    # re-fetch the dataset name list first
"""
import argparse
import os
import sys
import time

from rdfportal_registry import discover_datasets
from run_pipeline import run_pipeline, is_empty_dataset, stage_done, SUMMARY_STAGES


def pipeline_fully_done(dataset, skip_summaries):
    if is_empty_dataset(dataset):
        return True
    stages = ["04to_tag3"] if skip_summaries else [name for name, _ in SUMMARY_STAGES]
    return all(stage_done(dataset, s) for s in stages) and stage_done(dataset, "04to_tag3")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+', default=None,
                         help="explicit dataset name list (default: everything discovered at the portal root)")
    parser.add_argument('--skip-summaries', action='store_true')
    parser.add_argument('--refresh-list', action='store_true',
                         help="re-fetch the dataset name list from the portal instead of using the cache")
    args = parser.parse_args()

    names = args.datasets if args.datasets is not None else discover_datasets(refresh=args.refresh_list)
    print(f"[run_all] {len(names)} dataset(s) to process", file=sys.stderr)

    t_start = time.time()
    n_ok = n_failed = n_skipped = n_empty = 0
    failed_names = []
    for i, name in enumerate(names, 1):
        if pipeline_fully_done(name, args.skip_summaries):
            if is_empty_dataset(name):
                n_empty += 1
                print(f"[run_all] ({i}/{len(names)}) {name}: already known EMPTY, skipping", file=sys.stderr)
            else:
                n_skipped += 1
                print(f"[run_all] ({i}/{len(names)}) {name}: already fully done, skipping", file=sys.stderr)
            continue

        print(f"\n[run_all] ({i}/{len(names)}) === {name} ===", file=sys.stderr)
        t0 = time.time()
        ok = run_pipeline(name, skip_summaries=args.skip_summaries)
        dt = time.time() - t0
        if ok:
            if is_empty_dataset(name):
                n_empty += 1
            else:
                n_ok += 1
            print(f"[run_all] ({i}/{len(names)}) {name}: OK in {dt/60:.1f} min", file=sys.stderr)
        else:
            n_failed += 1
            failed_names.append(name)
            print(f"[run_all] ({i}/{len(names)}) {name}: FAILED after {dt/60:.1f} min "
                  f"(see logs/pipeline/{name}/) -- continuing with next dataset", file=sys.stderr)

    print(f"\n[run_all] done: {n_ok} ok, {n_empty} empty, {n_skipped} already-done, {n_failed} failed "
          f"in {(time.time()-t_start)/3600:.2f}h total", file=sys.stderr)
    if failed_names:
        print(f"[run_all] failed datasets: {', '.join(failed_names)}", file=sys.stderr)


if __name__ == "__main__":
    main()
