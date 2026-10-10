#!/usr/bin/env python3
"""Compute relation (edge type) usage frequency in data03/*.tag.tsv (output of
04to_tag3.py) and plot a histogram of the most frequent ones.

Each file is streamed line-by-line (never holding the whole file in memory)
and tallies a Counter keyed by relation text (column 5 / index 4). RDF
predicate vocabularies are bounded (tens to low hundreds of distinct values,
see summary02.txt), so this Counter stays tiny regardless of file size --
memory use is independent of the number of rows.

Writes:
    - summary04_edge.txt: every relation, ranked by frequency (most-used
      first), with count and percentage of all edges.
    - summary04_edge.png: a horizontal bar chart of the top --top-n relations
      (default 20) by frequency.
"""
import argparse
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STAGE_DIR = "data03"
SUMMARY_DIR = "summaries"
DEFAULT_TOP_N = 20


def process_file(in_path):
    n_lines = 0
    n_malformed = 0
    relation_counts = Counter()

    with open(in_path, 'r', encoding='utf-8', newline='') as fin:
        for line in fin:
            fields = line.rstrip('\n').split('\t')
            if len(fields) != 8:
                n_malformed += 1
                continue
            n_lines += 1
            relation_counts[fields[4]] += 1

    return {
        'file': os.path.basename(in_path),
        'n_lines': n_lines,
        'n_malformed': n_malformed,
        'relation_counts': relation_counts,
    }


def shorten(relation, max_len=70):
    if len(relation) <= max_len:
        return relation
    return '…' + relation[-(max_len - 1):]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True, help="dataset name, e.g. 'chembl'")
    parser.add_argument('--top-n', type=int, default=DEFAULT_TOP_N,
                         help=f"number of most-frequent relations to plot (default: {DEFAULT_TOP_N})")
    parser.add_argument('--out-txt', default=None,
                         help="output text report path (default: summaries/<dataset>/summary04_edge.txt)")
    parser.add_argument('--out-png', default=None,
                         help="output histogram image path (default: summaries/<dataset>/summary04_edge.png)")
    args = parser.parse_args()

    in_dir = os.path.join(STAGE_DIR, args.dataset)
    out_dir = os.path.join(SUMMARY_DIR, args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    out_txt = args.out_txt or os.path.join(out_dir, "summary04_edge.txt")
    out_png = args.out_png or os.path.join(out_dir, "summary04_edge.png")

    in_paths = sorted(
        os.path.join(in_dir, f) for f in os.listdir(in_dir) if f.endswith('.tag.tsv')
    )
    if not in_paths:
        print(f"No .tag.tsv files found in {in_dir}/", file=sys.stderr)
        sys.exit(1)

    max_workers = min(len(in_paths), os.cpu_count() or 1)
    print(f"Counting relation frequency in {len(in_paths)} files in {in_dir}/ "
          f"with {max_workers} workers...", file=sys.stderr)

    total_lines = 0
    total_malformed = 0
    total_relation_counts = Counter()

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(process_file, p): p for p in in_paths}
        for fut in as_completed(futures):
            in_path = futures[fut]
            try:
                res = fut.result()
                total_lines += res['n_lines']
                total_malformed += res['n_malformed']
                total_relation_counts += res['relation_counts']
                print(f"OK   {in_path}: {res['n_lines']} rows, {res['n_malformed']} malformed, "
                      f"{len(res['relation_counts'])} distinct relations", file=sys.stderr)
            except Exception as e:
                print(f"FAIL {in_path}: {e}", file=sys.stderr)

    ranked = total_relation_counts.most_common()

    with open(out_txt, 'w', encoding='utf-8') as out:
        out.write(f"Relation (edge type) usage frequency for {in_dir}/*.tag.tsv ({len(in_paths)} files)\n")
        out.write(f"total rows: {total_lines} (malformed: {total_malformed})\n")
        out.write(f"distinct relations: {len(ranked)}\n")
        out.write("=" * 90 + "\n\n")
        out.write(f"{'rank':>4}  {'count':>12}  {'%':>6}  relation\n")
        for rank, (relation, count) in enumerate(ranked, 1):
            pct = 100.0 * count / total_lines if total_lines else 0.0
            out.write(f"{rank:>4}  {count:>12}  {pct:5.1f}%  {relation}\n")

    print(f"Wrote {out_txt}", file=sys.stderr)

    top = ranked[:args.top_n]
    labels = [shorten(r) for r, _ in top]
    counts = [c for _, c in top]

    fig_height = max(3, 0.4 * len(top) + 1.5)
    fig, ax = plt.subplots(figsize=(12, fig_height))
    y_pos = range(len(top))
    ax.barh(y_pos, counts, color="tab:blue")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("edge count")
    ax.set_title(f"Top {len(top)} relations by frequency -- {in_dir}/*.tag.tsv "
                 f"({total_lines} edges total, {len(ranked)} distinct relations)")
    for i, c in enumerate(counts):
        ax.text(c, i, f" {c:,}", va="center", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

    print(f"Wrote {out_png}", file=sys.stderr)
    print("Done.", file=sys.stderr)


if __name__ == "__main__":
    main()
