#!/usr/bin/env python3
"""Split the 6-column TSV files in data01/ into TAG-ready subsets in data02/.

For each data01/<base>.tsv:
    - rows where node1 type == URI and node2 type == URI
      -> data02/<base>.graph.tsv   (unsorted, streamed straight through)
    - rows where node1 type == URI and node2 type == LITERAL
      -> data02/<base>.literal.tsv (sorted, via the external `sort` command)

Rows are streamed line-by-line; the literal rows are piped directly into a
`sort` subprocess so the whole file is never loaded into Python memory, which
keeps this workable for large-scale (multi-GB) inputs.
"""
import argparse
import os
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

STAGE_IN = "data01"
STAGE_OUT = "data02"


def out_name_for(in_name, suffix):
    base = in_name
    if base.endswith('.tsv'):
        base = base[:-len('.tsv')]
    return f"{base}.{suffix}.tsv"


def process_file(in_path, graph_out_path, literal_out_path, tmp_dir):
    env = dict(os.environ)
    env['LC_ALL'] = 'C'

    literal_out_f = open(literal_out_path, 'wb')
    sort_proc = subprocess.Popen(
        ['sort', '-T', tmp_dir],
        stdin=subprocess.PIPE,
        stdout=literal_out_f,
        env=env,
    )

    n_graph = 0
    n_literal = 0
    n_skipped = 0

    try:
        with open(in_path, 'r', encoding='utf-8', newline='') as fin, \
                open(graph_out_path, 'w', encoding='utf-8', newline='') as fgraph:
            for lineno, line in enumerate(fin, 1):
                row = line.rstrip('\n')
                fields = row.split('\t')
                if len(fields) != 6:
                    print(f"[{in_path}:{lineno}] skipping malformed row (expected 6 columns, got {len(fields)})",
                          file=sys.stderr)
                    n_skipped += 1
                    continue
                t1, t2, t3 = fields[0], fields[1], fields[2]
                if t1 == 'URI' and t3 == 'URI':
                    fgraph.write(row)
                    fgraph.write('\n')
                    n_graph += 1
                elif t1 == 'URI' and t3 == 'LITERAL':
                    sort_proc.stdin.write((row + '\n').encode('utf-8'))
                    n_literal += 1
                else:
                    n_skipped += 1
    finally:
        sort_proc.stdin.close()
        ret = sort_proc.wait()
        literal_out_f.close()

    if ret != 0:
        raise RuntimeError(f"sort exited with code {ret} while processing {in_path}")

    return in_path, n_graph, n_literal, n_skipped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True,
                         help="dataset name, e.g. 'chembl' -- reads data01/<dataset>/, writes data02/<dataset>/")
    args = parser.parse_args()

    in_dir = os.path.join(STAGE_IN, args.dataset)
    out_dir = os.path.join(STAGE_OUT, args.dataset)
    tmp_dir = os.path.join(out_dir, ".sort_tmp")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(tmp_dir, exist_ok=True)

    in_files = sorted(f for f in os.listdir(in_dir) if f.endswith('.tsv'))
    if not in_files:
        print(f"No .tsv files found in {in_dir}/", file=sys.stderr)
        sys.exit(1)

    jobs = []
    for name in in_files:
        in_path = os.path.join(in_dir, name)
        graph_out_path = os.path.join(out_dir, out_name_for(name, 'graph'))
        literal_out_path = os.path.join(out_dir, out_name_for(name, 'literal'))
        jobs.append((in_path, graph_out_path, literal_out_path))

    max_workers = min(len(jobs), os.cpu_count() or 1)
    print(f"Splitting {len(jobs)} files with {max_workers} workers...", file=sys.stderr)

    try:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(process_file, in_path, graph_out_path, literal_out_path, tmp_dir): in_path
                for in_path, graph_out_path, literal_out_path in jobs
            }
            for fut in as_completed(futures):
                in_path = futures[fut]
                try:
                    path, n_graph, n_literal, n_skipped = fut.result()
                    print(f"OK   {path}: {n_graph} graph rows, {n_literal} literal rows, "
                          f"{n_skipped} skipped", file=sys.stderr)
                except Exception as e:
                    print(f"FAIL {in_path}: {e}", file=sys.stderr)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print("Done.", file=sys.stderr)


if __name__ == "__main__":
    main()
