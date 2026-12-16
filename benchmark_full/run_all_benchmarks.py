#!/usr/bin/env python3
"""Master driver: runs data_prep_data03.py + run_data03.py (the 5-stage vocab/split extraction,
then the 16-combo negative-sampling KGE grid) for every RDF Portal dataset that has completed the
00-04 pipeline at the repo root (i.e. has ../data03/<name>/*.tag.tsv), one dataset at a time.

Both underlying scripts are themselves resumable (data_prep_data03.py skips any stage whose output
already exists; run_data03.py skips any (dataset, split, model) combo already present in its
results file), so this driver is safe to interrupt and re-run -- it just re-invokes both scripts
per dataset and lets them fast-skip whatever is already done. A dataset that fails at either step
is logged and skipped; one bad/oversized dataset never blocks the rest of the sweep.

This is the GPU-bound, slow half of the two-phase pipeline (the other half, run_all_datasets.py at
the repo root, is the CPU/IO-bound download+tagging phase) -- expect this to dominate wall-clock
time by a wide margin once more than a couple of large datasets are queued up (chembl alone took
~30h for this stage; see report_en.html's per-run wall_seconds for the full history). Run this only
for datasets you actually want benchmarked; re-run it later to pick up any dataset whose pipeline
stage finished after this was last started (it re-scans ../data03/ each time it starts).

Usage:
    python3 run_all_benchmarks.py                       # every dataset with ../data03/<name>/*.tag.tsv
    python3 run_all_benchmarks.py --datasets chembl rhea hgnc
    python3 run_all_benchmarks.py --order smallest-first  # (default) smallest raw-file-count first
"""
import argparse
import glob
import os
import subprocess
import sys
import time

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
RAW_ROOT = os.path.join(REPO_ROOT, "..", "data03")
PIPELINE_STATE_ROOT = os.path.join(REPO_ROOT, "..", ".pipeline_state")


def discover_ready_datasets():
    # Checking for *.tag.tsv existence alone is not enough: 04to_tag3.py creates each batch's output
    # file (via DuckDB COPY) at 0 bytes the moment it starts that batch, only reaching full size once
    # the query completes -- so a dataset mid-join can transiently have one non-empty-looking (but
    # actually empty, or only partially written) *.tag.tsv sitting in data03/ while the rest of its
    # batches haven't been written yet. Scanning at exactly the wrong moment (confirmed to have
    # actually happened for pdb: benchmarked with "0 lines, 0 distinct entities" from a single
    # freshly-created empty batch file, producing an all-NaN result) silently benchmarks a dataset
    # against a tiny, arbitrary fraction of its real data. The repo-root pipeline writes
    # .pipeline_state/<dataset>/04to_tag3.done only after every batch has finished and the DuckDB
    # connection has closed, so require that marker (not just glob existence) before considering a
    # dataset ready.
    if not os.path.isdir(RAW_ROOT):
        return []
    names = []
    for d in sorted(os.listdir(RAW_ROOT)):
        p = os.path.join(RAW_ROOT, d)
        marker = os.path.join(PIPELINE_STATE_ROOT, d, "04to_tag3.done")
        if os.path.isdir(p) and os.path.exists(marker) and glob.glob(os.path.join(p, "*.tag.tsv")):
            names.append(d)
    return names


def shard_count(name):
    return len(glob.glob(os.path.join(RAW_ROOT, name, "*.tag.tsv")))


def run_step(name, cmd, log_path):
    print(f"[{name}] running: {' '.join(cmd)} (log: {log_path})", file=sys.stderr)
    t0 = time.time()
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, 'a', encoding='utf-8') as logf:
        logf.write(f"\n=== {' '.join(cmd)} @ {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        logf.flush()
        ret = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=REPO_ROOT)
    dt = time.time() - t0
    ok = ret.returncode == 0
    print(f"[{name}] {'done' if ok else 'FAILED'} in {dt/60:.1f} min", file=sys.stderr)
    return ok


def run_dataset_benchmark(name, workers=None):
    log_path = os.path.join(REPO_ROOT, "logs", f"data_prep_{name}.log")
    prep_cmd = [sys.executable, "data_prep_data03.py", "--dataset", name, "--stage", "all"]
    if workers:
        prep_cmd += ["--workers", str(workers)]
    if not run_step(name, prep_cmd, log_path):
        return False

    run_log_path = os.path.join(REPO_ROOT, "logs", f"run_{name}.log")
    run_cmd = [sys.executable, "run_data03.py", "--dataset", name]
    if not run_step(name, run_cmd, run_log_path):
        return False
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+', default=None,
                         help="explicit dataset name list (default: every ../data03/<name> with *.tag.tsv)")
    parser.add_argument('--order', choices=['smallest-first', 'as-listed'], default='smallest-first',
                         help="smallest-first (default) processes low-shard-count datasets first, so "
                              "small/fast datasets land results quickly rather than waiting behind a huge one")
    parser.add_argument('--workers', type=int, default=None, help="data_prep_data03.py --workers override")
    args = parser.parse_args()

    names = args.datasets if args.datasets is not None else discover_ready_datasets()
    if args.order == 'smallest-first' and args.datasets is None:
        names = sorted(names, key=shard_count)
    print(f"[run_all_benchmarks] {len(names)} dataset(s) queued: {names}", file=sys.stderr)

    t_start = time.time()
    n_ok = n_failed = 0
    failed_names = []
    for i, name in enumerate(names, 1):
        print(f"\n[run_all_benchmarks] ({i}/{len(names)}) === {name} ===", file=sys.stderr)
        t0 = time.time()
        ok = run_dataset_benchmark(name, workers=args.workers)
        dt = time.time() - t0
        if ok:
            n_ok += 1
            print(f"[run_all_benchmarks] ({i}/{len(names)}) {name}: OK in {dt/3600:.2f}h", file=sys.stderr)
        else:
            n_failed += 1
            failed_names.append(name)
            print(f"[run_all_benchmarks] ({i}/{len(names)}) {name}: FAILED after {dt/3600:.2f}h "
                  f"(see logs/data_prep_{name}.log, logs/run_{name}.log) -- continuing with next dataset",
                  file=sys.stderr)

    print(f"\n[run_all_benchmarks] done: {n_ok} ok, {n_failed} failed in "
          f"{(time.time()-t_start)/3600:.2f}h total", file=sys.stderr)
    if failed_names:
        print(f"[run_all_benchmarks] failed datasets: {', '.join(failed_names)}", file=sys.stderr)


if __name__ == "__main__":
    main()
