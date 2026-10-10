#!/usr/bin/env python3
"""Collapse data02/*.literal.tsv into per-node "document" rows in data02/*.doc.tsv.

Each data02/<base>.literal.tsv is already sorted (by 02to_tag1.py, via the
external `sort` command), so rows sharing the same node1 text (column 4) are
guaranteed to be contiguous. This lets us group them with a simple streaming
pass -- no need to hold the file in memory.

Output: data02/<base>.doc.tsv, 2 tab-separated columns:
    1. node1 text (the join key)
    2. if PRE_URI is False:
           "relation text(1)<sep1>node2 text(1)<sep2>relation text(2)<sep1>node2 text(2)<sep2>..."
       if PRE_URI is True, node1 text is additionally prepended as its own <sep2>-delimited segment:
           "node1 text<sep2>relation text(1)<sep1>node2 text(1)<sep2>relation text(2)<sep1>node2 text(2)<sep2>..."
       where <sep1> joins relation/node2 within a pair (configurable via --sep1, default: "|||")
       and <sep2> joins pairs (and the optional leading node1 text) together
       (configurable via --sep2, default: "###").
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

STAGE_DIR = "data02"
DEFAULT_SEP1 = "|||"
DEFAULT_SEP2 = "###"
PRE_URI = True


def out_name_for(in_name):
    base = in_name
    if base.endswith('.literal.tsv'):
        base = base[:-len('.literal.tsv')]
    return base + '.doc.tsv'


def process_file(in_path, out_path, sep1, sep2, pre_uri):
    n_keys = 0
    n_rows = 0
    current_key = None
    pairs = []

    def flush(fout):
        if current_key is not None:
            segments = [current_key] if pre_uri else []
            segments.extend(f"{r}{sep1}{v}" for r, v in pairs)
            fout.write(current_key)
            fout.write('\t')
            fout.write(sep2.join(segments))
            fout.write('\n')

    with open(in_path, 'r', encoding='utf-8', newline='') as fin, \
            open(out_path, 'w', encoding='utf-8', newline='') as fout:
        for lineno, line in enumerate(fin, 1):
            fields = line.rstrip('\n').split('\t')
            if len(fields) != 6:
                print(f"[{in_path}:{lineno}] skipping malformed row (expected 6 columns, got {len(fields)})",
                      file=sys.stderr)
                continue
            v1, v2, v3 = fields[3], fields[4], fields[5]
            n_rows += 1
            if v1 != current_key:
                flush(fout)
                current_key = v1
                pairs = []
                n_keys += 1
            pairs.append((v2, v3))
        flush(fout)

    return in_path, n_keys, n_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True,
                         help="dataset name, e.g. 'chembl' -- reads/writes data02/<dataset>/")
    parser.add_argument('--sep1', default=DEFAULT_SEP1,
                         help=f"separator used between relation and node2 within a pair "
                              f"(default: {DEFAULT_SEP1!r})")
    parser.add_argument('--sep2', default=DEFAULT_SEP2,
                         help=f"separator used between pairs (and before them, for the optional "
                              f"leading node1 text) (default: {DEFAULT_SEP2!r})")
    pre_uri_group = parser.add_mutually_exclusive_group()
    pre_uri_group.add_argument('--pre-uri', dest='pre_uri', action='store_true', default=PRE_URI,
                                help=f"prepend node1 text to the doc string (default: {PRE_URI})")
    pre_uri_group.add_argument('--no-pre-uri', dest='pre_uri', action='store_false',
                                help="do not prepend node1 text to the doc string")
    args = parser.parse_args()

    in_dir = os.path.join(STAGE_DIR, args.dataset)
    out_dir = os.path.join(STAGE_DIR, args.dataset)
    os.makedirs(out_dir, exist_ok=True)

    in_files = sorted(f for f in os.listdir(in_dir) if f.endswith('.literal.tsv'))
    if not in_files:
        print(f"No .literal.tsv files found in {in_dir}/", file=sys.stderr)
        sys.exit(1)

    jobs = []
    for name in in_files:
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, out_name_for(name))
        jobs.append((in_path, out_path))

    max_workers = min(len(jobs), os.cpu_count() or 1)
    print(f"Building doc rows for {len(jobs)} files with {max_workers} workers "
          f"(sep1={args.sep1!r}, sep2={args.sep2!r}, pre_uri={args.pre_uri})...", file=sys.stderr)

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(process_file, in_path, out_path, args.sep1, args.sep2, args.pre_uri): in_path
            for in_path, out_path in jobs
        }
        for fut in as_completed(futures):
            in_path = futures[fut]
            try:
                path, n_keys, n_rows = fut.result()
                print(f"OK   {path}: {n_rows} literal rows -> {n_keys} doc rows", file=sys.stderr)
            except Exception as e:
                print(f"FAIL {in_path}: {e}", file=sys.stderr)

    print("Done.", file=sys.stderr)


if __name__ == "__main__":
    main()
