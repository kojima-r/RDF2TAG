#!/usr/bin/env python3
"""Summarize the data02/*.graph.tsv and data02/*.literal.tsv files
(output of 02to_tag1.py).

For each file, streams line-by-line (never holding the whole file in memory)
and tallies:
    - number of rows / malformed rows
    - number of distinct relation (predicate) values

The set of distinct relations per file is small compared to the number of
rows (RDF predicate vocabularies are bounded), so keeping it in memory is
safe even for multi-GB inputs.

Writes a human-readable report to summaries/<dataset>/summary02.txt (per-file stats +
totals, and totals broken down by graph vs. literal).
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

STAGE_DIR = "data02"
SUMMARY_DIR = "summaries"


def base_name_for(name):
    for suffix in ('.graph.tsv', '.literal.tsv'):
        if name.endswith(suffix):
            return name[:-len(suffix)], suffix.strip('.').split('.')[0]
    return name, 'unknown'


def process_file(in_path, kind):
    n_lines = 0
    n_malformed = 0
    relations = set()

    with open(in_path, 'r', encoding='utf-8', newline='') as fin:
        for line in fin:
            fields = line.rstrip('\n').split('\t')
            if len(fields) != 6:
                n_malformed += 1
                continue
            n_lines += 1
            relations.add(fields[4])

    size_bytes = os.path.getsize(in_path)
    return {
        'file': os.path.basename(in_path),
        'kind': kind,
        'size_bytes': size_bytes,
        'n_lines': n_lines,
        'n_malformed': n_malformed,
        'relations': relations,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True, help="dataset name, e.g. 'chembl'")
    args = parser.parse_args()

    in_dir = os.path.join(STAGE_DIR, args.dataset)
    out_dir = os.path.join(SUMMARY_DIR, args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "summary02.txt")

    all_files = sorted(os.listdir(in_dir))
    jobs = []
    for name in all_files:
        if name.endswith('.graph.tsv'):
            jobs.append((os.path.join(in_dir, name), 'graph'))
        elif name.endswith('.literal.tsv'):
            jobs.append((os.path.join(in_dir, name), 'literal'))

    if not jobs:
        print(f"No .graph.tsv/.literal.tsv files found in {in_dir}/", file=sys.stderr)
        sys.exit(1)

    max_workers = min(len(jobs), os.cpu_count() or 1)
    print(f"Summarizing {len(jobs)} files in {in_dir}/ with {max_workers} workers...", file=sys.stderr)

    results = []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(process_file, path, kind): path for path, kind in jobs}
        for fut in as_completed(futures):
            in_path = futures[fut]
            try:
                res = fut.result()
                results.append(res)
                print(f"OK   {in_path}: {res['n_lines']} rows, "
                      f"{len(res['relations'])} distinct relations, "
                      f"{res['n_malformed']} malformed", file=sys.stderr)
            except Exception as e:
                print(f"FAIL {in_path}: {e}", file=sys.stderr)

    results.sort(key=lambda r: (r['file'], r['kind']))

    graph_results = [r for r in results if r['kind'] == 'graph']
    literal_results = [r for r in results if r['kind'] == 'literal']

    def totals(rs):
        return {
            'n_files': len(rs),
            'size_bytes': sum(r['size_bytes'] for r in rs),
            'n_lines': sum(r['n_lines'] for r in rs),
            'n_malformed': sum(r['n_malformed'] for r in rs),
            'relations': set().union(*(r['relations'] for r in rs)) if rs else set(),
        }

    graph_totals = totals(graph_results)
    literal_totals = totals(literal_results)
    all_relations = graph_totals['relations'] | literal_totals['relations']

    with open(out_file, 'w', encoding='utf-8') as out:
        out.write(f"Summary of {in_dir}/ ({len(results)} files)\n")
        out.write("=" * 60 + "\n\n")

        for r in results:
            out.write(f"[{r['file']}] ({r['kind']})\n")
            out.write(f"  size: {r['size_bytes']} bytes\n")
            out.write(f"  rows: {r['n_lines']} (malformed: {r['n_malformed']})\n")
            out.write(f"  distinct relations: {len(r['relations'])}\n")
            out.write("\n")

        out.write("-" * 60 + "\n")
        out.write("TOTAL (graph.tsv)\n")
        out.write(f"  files: {graph_totals['n_files']}\n")
        out.write(f"  size: {graph_totals['size_bytes']} bytes\n")
        out.write(f"  rows: {graph_totals['n_lines']} (malformed: {graph_totals['n_malformed']})\n")
        out.write(f"  distinct relations: {len(graph_totals['relations'])}\n\n")

        out.write("TOTAL (literal.tsv)\n")
        out.write(f"  files: {literal_totals['n_files']}\n")
        out.write(f"  size: {literal_totals['size_bytes']} bytes\n")
        out.write(f"  rows: {literal_totals['n_lines']} (malformed: {literal_totals['n_malformed']})\n")
        out.write(f"  distinct relations: {len(literal_totals['relations'])}\n\n")

        out.write("TOTAL (graph.tsv + literal.tsv combined)\n")
        out.write(f"  files: {graph_totals['n_files'] + literal_totals['n_files']}\n")
        out.write(f"  size: {graph_totals['size_bytes'] + literal_totals['size_bytes']} bytes\n")
        out.write(f"  rows: {graph_totals['n_lines'] + literal_totals['n_lines']} "
                  f"(malformed: {graph_totals['n_malformed'] + literal_totals['n_malformed']})\n")
        out.write(f"  distinct relations (union): {len(all_relations)}\n")

    print(f"Wrote {out_file}", file=sys.stderr)
    print("Done.", file=sys.stderr)


if __name__ == "__main__":
    main()
