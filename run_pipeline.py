#!/usr/bin/env python3
"""End-to-end 00-04 pipeline (download -> tsv -> tag1 -> tag2 -> tag3 -> summaries) for a single
RDF Portal dataset. Each stage is skipped if it already completed (tracked via a marker file per
stage per dataset under .pipeline_state/), so this is safe to interrupt and re-run at any point --
see run_all_datasets.py for the driver that loops this over every dataset discovered at the portal.

A dataset that turns out to have no *.nt.gz published under its latest/ (several directories are
listed at the portal root but 404, or list only non-.nt.gz files -- see 00download.py's docstring)
is recorded as EMPTY (not a failure) and the remaining stages are skipped for it.

Usage:
    python3 run_pipeline.py --dataset chembl
    python3 run_pipeline.py --dataset rhea --skip-summaries
"""
import argparse
import os
import subprocess
import sys
import time

STAGES = [
    ("00download", "00download.py"),
    ("01to_tsv", "01to_tsv.py"),
    ("02to_tag1", "02to_tag1.py"),
    ("03to_tag2", "03to_tag2.py"),
    ("04to_tag3", "04to_tag3.py"),
]
SUMMARY_STAGES = [
    ("01summary", "01summary.py"),
    ("02summary", "02summary.py"),
    ("03summary", "03summary.py"),
    ("04summary", "04summary.py"),
    ("04summary_hist", "04summary_hist.py"),
    ("04summary_edge", "04summary_edge.py"),
]

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
MARKER_DIR = os.path.join(REPO_ROOT, ".pipeline_state")


def marker_path(dataset, stage):
    return os.path.join(MARKER_DIR, dataset, f"{stage}.done")


def stage_done(dataset, stage):
    return os.path.exists(marker_path(dataset, stage))


def mark_done(dataset, stage):
    p = marker_path(dataset, stage)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w') as f:
        f.write("ok\n")


def is_empty_dataset(dataset):
    return os.path.exists(marker_path(dataset, "EMPTY"))


def mark_empty(dataset):
    mark_done(dataset, "EMPTY")


def has_downloaded_files(dataset):
    root = os.path.join(REPO_ROOT, "data00", dataset)
    if not os.path.isdir(root):
        return False
    for _root, _dirs, files in os.walk(root):
        if any(f.endswith('.nt.gz') for f in files):
            return True
    return False


def has_tag_files(dataset):
    root = os.path.join(REPO_ROOT, "data03", dataset)
    if not os.path.isdir(root):
        return False
    # A dataset whose graph edges never point to a node with local literal properties on BOTH
    # ends (e.g. pubmed: every edge goes from an article to an external MeSH descriptor URI, which
    # has no literal properties within pubmed's own dump) produces a *.tag.tsv file that EXISTS but
    # is 0 bytes -- the inner join legitimately matched zero rows. Checking existence alone would
    # miss this and let empty-input summary stages run; require non-empty, matching the "nothing to
    # summarize" rationale below.
    return any(f.endswith('.tag.tsv') and os.path.getsize(os.path.join(root, f)) > 0
               for f in os.listdir(root))


def run_stage(dataset, name, script, log_dir):
    if stage_done(dataset, name):
        print(f"[{dataset}] [{name}] SKIP (already done)", file=sys.stderr)
        return True
    cmd = [sys.executable, os.path.join(REPO_ROOT, script), "--dataset", dataset]
    log_path = os.path.join(log_dir, f"{name}.log")
    print(f"[{dataset}] [{name}] running (log: {log_path}) ...", file=sys.stderr)
    t0 = time.time()
    with open(log_path, 'w', encoding='utf-8') as logf:
        ret = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=REPO_ROOT)
    dt = time.time() - t0
    if ret.returncode != 0:
        print(f"[{dataset}] [{name}] FAILED (exit {ret.returncode}, {dt:.1f}s) -- see {log_path}",
              file=sys.stderr)
        return False
    mark_done(dataset, name)
    print(f"[{dataset}] [{name}] done in {dt:.1f}s", file=sys.stderr)
    return True


def run_pipeline(dataset, skip_summaries=False):
    if is_empty_dataset(dataset):
        print(f"[{dataset}] previously found empty (no .nt.gz published) -- skipping", file=sys.stderr)
        return True

    log_dir = os.path.join(REPO_ROOT, "logs", "pipeline", dataset)
    os.makedirs(log_dir, exist_ok=True)

    t_start = time.time()
    for name, script in STAGES:
        ok = run_stage(dataset, name, script, log_dir)
        if not ok:
            print(f"[{dataset}] pipeline stopped at {name} after "
                  f"{(time.time()-t_start)/60:.1f} min", file=sys.stderr)
            return False
        if name == "00download" and not has_downloaded_files(dataset):
            mark_empty(dataset)
            print(f"[{dataset}] no .nt.gz files published under this name at rdfportal.org -- "
                  f"marking EMPTY and skipping remaining stages", file=sys.stderr)
            return True
        if name == "04to_tag3" and not has_tag_files(dataset):
            mark_empty(dataset)
            print(f"[{dataset}] 04to_tag3 produced zero *.tag.tsv output (no literal properties "
                  f"or no URI-URI edges anywhere in this dataset -- see its 04to_tag3.log) -- "
                  f"marking EMPTY and skipping the summary stages, which would have nothing to "
                  f"summarize", file=sys.stderr)
            return True

    if not skip_summaries:
        for name, script in SUMMARY_STAGES:
            ok = run_stage(dataset, name, script, log_dir)
            if not ok:
                print(f"[{dataset}] pipeline stopped at {name} (summaries) after "
                      f"{(time.time()-t_start)/60:.1f} min", file=sys.stderr)
                return False

    print(f"[{dataset}] pipeline complete in {(time.time()-t_start)/60:.1f} min", file=sys.stderr)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--skip-summaries', action='store_true')
    args = parser.parse_args()

    ok = run_pipeline(args.dataset, skip_summaries=args.skip_summaries)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
