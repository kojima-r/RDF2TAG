#!/usr/bin/env python3
"""Summarize the 6-column TSV files in data01/ (output of 01to_tsv.py).

For each data01/<name>.tsv, streams the file line-by-line (never holding the
whole file in memory) and tallies:
    - number of rows / malformed rows
    - node1 type distribution (URI / BLANK / LITERAL)
    - node2 type distribution
    - (node1 type, node2 type) pair distribution

Writes a human-readable report to summaries/<dataset>/summary01.txt (per-file stats +
totals across all files).
"""
import argparse
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

STAGE_DIR = "data01"
SUMMARY_DIR = "summaries"


def process_file(in_path):
    n_lines = 0
    n_malformed = 0
    t1_counts = Counter()
    t3_counts = Counter()
    pair_counts = Counter()

    with open(in_path, 'r', encoding='utf-8', newline='') as fin:
        for line in fin:
            fields = line.rstrip('\n').split('\t')
            if len(fields) != 6:
                n_malformed += 1
                continue
            t1, t2, t3 = fields[0], fields[1], fields[2]
            n_lines += 1
            t1_counts[t1] += 1
            t3_counts[t3] += 1
            pair_counts[f"{t1}-{t3}"] += 1

    size_bytes = os.path.getsize(in_path)
    return {
        'file': os.path.basename(in_path),
        'size_bytes': size_bytes,
        'n_lines': n_lines,
        'n_malformed': n_malformed,
        't1_counts': t1_counts,
        't3_counts': t3_counts,
        'pair_counts': pair_counts,
    }


def fmt_counter(c):
    if not c:
        return "  (none)"
    return "\n".join(f"    {k}: {v}" for k, v in sorted(c.items(), key=lambda kv: -kv[1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True, help="dataset name, e.g. 'chembl'")
    args = parser.parse_args()

    in_dir = os.path.join(STAGE_DIR, args.dataset)
    out_dir = os.path.join(SUMMARY_DIR, args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "summary01.txt")

    in_files = sorted(f for f in os.listdir(in_dir) if f.endswith('.tsv'))
    if not in_files:
        print(f"No .tsv files found in {in_dir}/", file=sys.stderr)
        sys.exit(1)

    in_paths = [os.path.join(in_dir, name) for name in in_files]
    max_workers = min(len(in_paths), os.cpu_count() or 1)
    print(f"Summarizing {len(in_paths)} files in {in_dir}/ with {max_workers} workers...", file=sys.stderr)

    results = []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(process_file, p): p for p in in_paths}
        for fut in as_completed(futures):
            in_path = futures[fut]
            try:
                res = fut.result()
                results.append(res)
                print(f"OK   {in_path}: {res['n_lines']} rows, {res['n_malformed']} malformed", file=sys.stderr)
            except Exception as e:
                print(f"FAIL {in_path}: {e}", file=sys.stderr)

    results.sort(key=lambda r: r['file'])

    total_size = sum(r['size_bytes'] for r in results)
    total_lines = sum(r['n_lines'] for r in results)
    total_malformed = sum(r['n_malformed'] for r in results)
    total_t1 = Counter()
    total_t3 = Counter()
    total_pair = Counter()
    for r in results:
        total_t1 += r['t1_counts']
        total_t3 += r['t3_counts']
        total_pair += r['pair_counts']

    with open(out_file, 'w', encoding='utf-8') as out:
        out.write(f"Summary of {in_dir}/ ({len(results)} files)\n")
        out.write("=" * 60 + "\n\n")

        for r in results:
            out.write(f"[{r['file']}]\n")
            out.write(f"  size: {r['size_bytes']} bytes\n")
            out.write(f"  rows: {r['n_lines']} (malformed: {r['n_malformed']})\n")
            out.write("  node1 type distribution:\n")
            out.write(fmt_counter(r['t1_counts']) + "\n")
            out.write("  node2 type distribution:\n")
            out.write(fmt_counter(r['t3_counts']) + "\n")
            out.write("  (node1 type, node2 type) distribution:\n")
            out.write(fmt_counter(r['pair_counts']) + "\n")
            out.write("\n")

        out.write("-" * 60 + "\n")
        out.write("TOTAL\n")
        out.write(f"  files: {len(results)}\n")
        out.write(f"  size: {total_size} bytes\n")
        out.write(f"  rows: {total_lines} (malformed: {total_malformed})\n")
        out.write("  node1 type distribution:\n")
        out.write(fmt_counter(total_t1) + "\n")
        out.write("  node2 type distribution:\n")
        out.write(fmt_counter(total_t3) + "\n")
        out.write("  (node1 type, node2 type) distribution:\n")
        out.write(fmt_counter(total_pair) + "\n")

    print(f"Wrote {out_file}", file=sys.stderr)
    print("Done.", file=sys.stderr)


if __name__ == "__main__":
    main()
