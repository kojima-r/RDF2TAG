#!/usr/bin/env python3
"""Summarize the data03/*.tag.tsv files (output of 04to_tag3.py).

Each row has 8 tab-separated columns:
    t1, t2, t3, v1, v2, v3, doc1, doc2
where doc1/doc2 are the (possibly empty, if the LEFT JOIN found no match)
combined literal-property documents for v1/v3.

For each file, streams line-by-line (never holding the whole file in memory)
and tallies:
    - number of rows / malformed rows
    - how many rows got a non-empty doc1 / doc2 (join hit rate)
    - average length of non-empty doc1 / doc2 strings

Writes a human-readable report to summaries/<dataset>/summary04.txt (per-file stats +
totals).
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

STAGE_DIR = "data03"
SUMMARY_DIR = "summaries"


def process_file(in_path):
    n_lines = 0
    n_malformed = 0
    n_doc1_nonempty = 0
    n_doc2_nonempty = 0
    n_both_nonempty = 0
    n_neither = 0
    doc1_len_total = 0
    doc2_len_total = 0

    with open(in_path, 'r', encoding='utf-8', newline='') as fin:
        for line in fin:
            fields = line.rstrip('\n').split('\t')
            if len(fields) != 8:
                n_malformed += 1
                continue
            n_lines += 1
            doc1, doc2 = fields[6], fields[7]
            has1 = bool(doc1)
            has2 = bool(doc2)
            if has1:
                n_doc1_nonempty += 1
                doc1_len_total += len(doc1)
            if has2:
                n_doc2_nonempty += 1
                doc2_len_total += len(doc2)
            if has1 and has2:
                n_both_nonempty += 1
            if not has1 and not has2:
                n_neither += 1

    size_bytes = os.path.getsize(in_path)
    return {
        'file': os.path.basename(in_path),
        'size_bytes': size_bytes,
        'n_lines': n_lines,
        'n_malformed': n_malformed,
        'n_doc1_nonempty': n_doc1_nonempty,
        'n_doc2_nonempty': n_doc2_nonempty,
        'n_both_nonempty': n_both_nonempty,
        'n_neither': n_neither,
        'doc1_len_total': doc1_len_total,
        'doc2_len_total': doc2_len_total,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True, help="dataset name, e.g. 'chembl'")
    args = parser.parse_args()

    in_dir = os.path.join(STAGE_DIR, args.dataset)
    out_dir = os.path.join(SUMMARY_DIR, args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "summary04.txt")

    in_files = sorted(f for f in os.listdir(in_dir) if f.endswith('.tag.tsv'))
    if not in_files:
        print(f"No .tag.tsv files found in {in_dir}/", file=sys.stderr)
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
                print(f"OK   {in_path}: {res['n_lines']} rows, {res['n_malformed']} malformed",
                      file=sys.stderr)
            except Exception as e:
                print(f"FAIL {in_path}: {e}", file=sys.stderr)

    results.sort(key=lambda r: r['file'])

    total_size = sum(r['size_bytes'] for r in results)
    total_lines = sum(r['n_lines'] for r in results)
    total_malformed = sum(r['n_malformed'] for r in results)
    total_doc1 = sum(r['n_doc1_nonempty'] for r in results)
    total_doc2 = sum(r['n_doc2_nonempty'] for r in results)
    total_both = sum(r['n_both_nonempty'] for r in results)
    total_neither = sum(r['n_neither'] for r in results)
    total_doc1_len = sum(r['doc1_len_total'] for r in results)
    total_doc2_len = sum(r['doc2_len_total'] for r in results)

    def pct(n, d):
        return (100.0 * n / d) if d else 0.0

    def avg(total, count):
        return (total / count) if count else 0.0

    with open(out_file, 'w', encoding='utf-8') as out:
        out.write(f"Summary of {in_dir}/ ({len(results)} files)\n")
        out.write("=" * 60 + "\n\n")

        for r in results:
            out.write(f"[{r['file']}]\n")
            out.write(f"  size: {r['size_bytes']} bytes\n")
            out.write(f"  rows: {r['n_lines']} (malformed: {r['n_malformed']})\n")
            out.write(f"  doc1 non-empty: {r['n_doc1_nonempty']} "
                      f"({pct(r['n_doc1_nonempty'], r['n_lines']):.1f}%), "
                      f"avg len={avg(r['doc1_len_total'], r['n_doc1_nonempty']):.1f}\n")
            out.write(f"  doc2 non-empty: {r['n_doc2_nonempty']} "
                      f"({pct(r['n_doc2_nonempty'], r['n_lines']):.1f}%), "
                      f"avg len={avg(r['doc2_len_total'], r['n_doc2_nonempty']):.1f}\n")
            out.write(f"  both non-empty: {r['n_both_nonempty']} "
                      f"({pct(r['n_both_nonempty'], r['n_lines']):.1f}%)\n")
            out.write(f"  neither: {r['n_neither']} ({pct(r['n_neither'], r['n_lines']):.1f}%)\n")
            out.write("\n")

        out.write("-" * 60 + "\n")
        out.write("TOTAL\n")
        out.write(f"  files: {len(results)}\n")
        out.write(f"  size: {total_size} bytes\n")
        out.write(f"  rows: {total_lines} (malformed: {total_malformed})\n")
        out.write(f"  doc1 non-empty: {total_doc1} ({pct(total_doc1, total_lines):.1f}%), "
                  f"avg len={avg(total_doc1_len, total_doc1):.1f}\n")
        out.write(f"  doc2 non-empty: {total_doc2} ({pct(total_doc2, total_lines):.1f}%), "
                  f"avg len={avg(total_doc2_len, total_doc2):.1f}\n")
        out.write(f"  both non-empty: {total_both} ({pct(total_both, total_lines):.1f}%)\n")
        out.write(f"  neither: {total_neither} ({pct(total_neither, total_lines):.1f}%)\n")

    print(f"Wrote {out_file}", file=sys.stderr)
    print("Done.", file=sys.stderr)


if __name__ == "__main__":
    main()
