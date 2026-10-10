#!/usr/bin/env python3
"""Summarize the data02/*.doc.tsv files (output of 03to_tag2.py).

Each row is "<key>\t<doc>" where <doc> is either (PRE_URI=False):
    "relation(1)<sep1>value(1)<sep2>relation(2)<sep1>value(2)<sep2>..."
or, with the key text prepended as its own <sep2>-delimited segment (PRE_URI=True):
    "<key><sep2>relation(1)<sep1>value(1)<sep2>relation(2)<sep1>value(2)<sep2>..."

For each file, streams line-by-line (never holding the whole file in memory)
and tallies, per doc row:
    - number of (relation, value) pairs folded into the doc (i.e. the number
      of <sep2>-delimited segments, minus 1 if PRE_URI added a leading key segment)
    - length (in characters) of the combined doc string

Only running sums / min / max are kept, not the individual values, so memory
use stays constant regardless of file size.

Writes a human-readable report to summary03.txt (per-file stats + totals).
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

STAGE_DIR = "data02"
SUMMARY_DIR = "summaries"
DEFAULT_SEP2 = "###"
PRE_URI = True


def process_file(in_path, sep2, pre_uri):
    n_keys = 0
    n_malformed = 0
    n_pairs_total = 0
    n_pairs_min = None
    n_pairs_max = None
    doc_len_total = 0
    doc_len_min = None
    doc_len_max = None

    with open(in_path, 'r', encoding='utf-8', newline='') as fin:
        for line in fin:
            row = line.rstrip('\n')
            fields = row.split('\t', 1)
            if len(fields) != 2:
                n_malformed += 1
                continue
            _, doc = fields
            n_keys += 1

            n_pairs = (doc.count(sep2) + 1 - (1 if pre_uri else 0)) if doc else 0
            n_pairs_total += n_pairs
            n_pairs_min = n_pairs if n_pairs_min is None else min(n_pairs_min, n_pairs)
            n_pairs_max = n_pairs if n_pairs_max is None else max(n_pairs_max, n_pairs)

            doc_len = len(doc)
            doc_len_total += doc_len
            doc_len_min = doc_len if doc_len_min is None else min(doc_len_min, doc_len)
            doc_len_max = doc_len if doc_len_max is None else max(doc_len_max, doc_len)

    size_bytes = os.path.getsize(in_path)
    return {
        'file': os.path.basename(in_path),
        'size_bytes': size_bytes,
        'n_keys': n_keys,
        'n_malformed': n_malformed,
        'n_pairs_total': n_pairs_total,
        'n_pairs_min': n_pairs_min,
        'n_pairs_max': n_pairs_max,
        'doc_len_total': doc_len_total,
        'doc_len_min': doc_len_min,
        'doc_len_max': doc_len_max,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True, help="dataset name, e.g. 'chembl'")
    parser.add_argument('--sep2', default=DEFAULT_SEP2,
                         help=f"separator used by 03to_tag2.py to join pairs (and the optional "
                              f"leading key segment) together (default: {DEFAULT_SEP2!r})")
    pre_uri_group = parser.add_mutually_exclusive_group()
    pre_uri_group.add_argument('--pre-uri', dest='pre_uri', action='store_true', default=PRE_URI,
                                help=f"03to_tag2.py prepended key text to the doc string "
                                     f"(default: {PRE_URI})")
    pre_uri_group.add_argument('--no-pre-uri', dest='pre_uri', action='store_false',
                                help="03to_tag2.py did not prepend key text to the doc string")
    args = parser.parse_args()

    in_dir = os.path.join(STAGE_DIR, args.dataset)
    out_dir = os.path.join(SUMMARY_DIR, args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "summary03.txt")

    in_files = sorted(f for f in os.listdir(in_dir) if f.endswith('.doc.tsv'))
    if not in_files:
        print(f"No .doc.tsv files found in {in_dir}/", file=sys.stderr)
        sys.exit(1)

    in_paths = [os.path.join(in_dir, name) for name in in_files]
    max_workers = min(len(in_paths), os.cpu_count() or 1)
    print(f"Summarizing {len(in_paths)} files in {in_dir}/ with {max_workers} workers "
          f"(sep2={args.sep2!r}, pre_uri={args.pre_uri})...", file=sys.stderr)

    results = []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(process_file, p, args.sep2, args.pre_uri): p for p in in_paths}
        for fut in as_completed(futures):
            in_path = futures[fut]
            try:
                res = fut.result()
                results.append(res)
                print(f"OK   {in_path}: {res['n_keys']} doc rows, {res['n_malformed']} malformed",
                      file=sys.stderr)
            except Exception as e:
                print(f"FAIL {in_path}: {e}", file=sys.stderr)

    results.sort(key=lambda r: r['file'])

    total_size = sum(r['size_bytes'] for r in results)
    total_keys = sum(r['n_keys'] for r in results)
    total_malformed = sum(r['n_malformed'] for r in results)
    total_pairs = sum(r['n_pairs_total'] for r in results)
    total_doc_len = sum(r['doc_len_total'] for r in results)
    pairs_mins = [r['n_pairs_min'] for r in results if r['n_pairs_min'] is not None]
    pairs_maxs = [r['n_pairs_max'] for r in results if r['n_pairs_max'] is not None]
    doc_len_mins = [r['doc_len_min'] for r in results if r['doc_len_min'] is not None]
    doc_len_maxs = [r['doc_len_max'] for r in results if r['doc_len_max'] is not None]

    def avg(total, count):
        return (total / count) if count else 0.0

    with open(out_file, 'w', encoding='utf-8') as out:
        out.write(f"Summary of {in_dir}/*.doc.tsv ({len(results)} files)\n")
        out.write("=" * 60 + "\n\n")

        for r in results:
            out.write(f"[{r['file']}]\n")
            out.write(f"  size: {r['size_bytes']} bytes\n")
            out.write(f"  doc rows (keys): {r['n_keys']} (malformed: {r['n_malformed']})\n")
            out.write(f"  pairs per doc: total={r['n_pairs_total']}, "
                      f"avg={avg(r['n_pairs_total'], r['n_keys']):.2f}, "
                      f"min={r['n_pairs_min']}, max={r['n_pairs_max']}\n")
            out.write(f"  doc length (chars): avg={avg(r['doc_len_total'], r['n_keys']):.1f}, "
                      f"min={r['doc_len_min']}, max={r['doc_len_max']}\n")
            out.write("\n")

        out.write("-" * 60 + "\n")
        out.write("TOTAL\n")
        out.write(f"  files: {len(results)}\n")
        out.write(f"  size: {total_size} bytes\n")
        out.write(f"  doc rows (keys): {total_keys} (malformed: {total_malformed})\n")
        out.write(f"  pairs per doc: total={total_pairs}, avg={avg(total_pairs, total_keys):.2f}, "
                  f"min={min(pairs_mins) if pairs_mins else None}, "
                  f"max={max(pairs_maxs) if pairs_maxs else None}\n")
        out.write(f"  doc length (chars): avg={avg(total_doc_len, total_keys):.1f}, "
                  f"min={min(doc_len_mins) if doc_len_mins else None}, "
                  f"max={max(doc_len_maxs) if doc_len_maxs else None}\n")

    print(f"Wrote {out_file}", file=sys.stderr)
    print("Done.", file=sys.stderr)


if __name__ == "__main__":
    main()
